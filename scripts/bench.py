"""Step 2 - replay the conversation under each history policy and measure,
per turn - time to first token (TTFT), tokens reused from the KV cache,
tokens re-prefilled, and KV cache memory.

Runtime - MLX (mlx_lm) on Apple silicon, one KV cache per conversation.
Reuse works like a server prompt cache - the new prompt is compared token by
token with what is in the cache, the cache is trimmed back to the longest
common prefix, and only the rest is prefilled.

strip_with_rollback - before the reasoning starts, the cache offset is
remembered (the "snapshot"). After the reply, the cache is trimmed back to
that offset and only the final answer is appended, off the critical path.
The next turn then finds the stripped history already in the cache.
"""
import argparse
import json
import os
import platform
import random
import subprocess
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from common import (CONDITIONS, MODEL, ROOT, answer_only_text, load_system,
                    render_prompt, reply_text)

CHUNK = 512  # prefill chunk size


def prefill(model, cache, ids):
    logits = None
    for i in range(0, len(ids), CHUNK):
        logits = model(mx.array(ids[i:i + CHUNK])[None], cache=cache)
        mx.eval([c.keys for c in cache] + [logits])
    return logits[:, -1, :]


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def kv_bytes(cache):
    logical = 0
    allocated = 0
    for c in cache:
        if c.keys is None:
            continue
        per_tok = (c.keys.nbytes + c.values.nbytes) // c.keys.shape[2]
        logical += per_tok * c.offset
        allocated += c.nbytes
    return logical, allocated


def run_condition(model, tok, system, turns, name, rep):
    policy, reuse, rollback = CONDITIONS[name]
    cache = make_prompt_cache(model)
    cached = []
    rows = []
    mx.reset_peak_memory()
    for t in range(1, len(turns) + 1):
        prompt = tok.encode(render_prompt(system, turns, t, policy), add_special_tokens=False)
        if reuse:
            lcp = common_prefix(cached, prompt)
            if lcp == len(prompt):
                lcp -= 1
            if len(cached) > lcp:
                trim_prompt_cache(cache, len(cached) - lcp)
        else:
            cache = make_prompt_cache(model)
            lcp = 0
        t0 = time.perf_counter()
        logits = prefill(model, cache, prompt[lcp:])
        first = mx.argmax(logits, axis=-1)
        mx.eval(first)
        ttft = time.perf_counter() - t0
        kv_logical_at_ttft, kv_alloc_at_ttft = kv_bytes(cache)

        tr = turns[t - 1]
        reply = tok.encode(reply_text(tr["reasoning"], tr["answer"]), add_special_tokens=False)
        prefill(model, cache, reply)  # replay the scripted reply into the cache
        cached = prompt + reply
        rollback_s = None
        if rollback:
            t1 = time.perf_counter()
            trim_prompt_cache(cache, len(reply))
            ans = tok.encode(answer_only_text(tr["answer"]), add_special_tokens=False)
            prefill(model, cache, ans)
            rollback_s = time.perf_counter() - t1
            cached = prompt + ans
        kv_logical_end, kv_alloc_end = kv_bytes(cache)
        rows.append({
            "condition": name, "rep": rep, "turn": t,
            "prompt_tokens": len(prompt), "reused_tokens": lcp,
            "reprefilled_tokens": len(prompt) - lcp, "ttft_s": ttft,
            "first_token": int(first.item()),
            "kv_mb_at_ttft": kv_logical_at_ttft / 2**20,
            "kv_mb_end_of_turn": kv_logical_end / 2**20,
            "kv_alloc_mb_end_of_turn": kv_alloc_end / 2**20,
            "reply_tokens": len(reply),
            "rollback_append_s": rollback_s,
        })
        print(f"{name:22s} rep{rep} t{t:2d} prompt {len(prompt):5d} reused {lcp:5d} "
              f"reprefill {len(prompt) - lcp:5d} ttft {ttft:6.3f}s kv {kv_logical_at_ttft / 2**20:6.1f}MB",
              flush=True)
    peak = mx.get_peak_memory() / 2**30
    for r in rows:
        r["peak_gb_condition"] = peak
    del cache
    mx.clear_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--turns", type=int, default=0, help="0 = all")
    ap.add_argument("--only", default="", help="comma list of conditions")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "per_turn_raw.jsonl"))
    args = ap.parse_args()
    mx.set_cache_limit(512 * 1024 * 1024)
    model, tok = load(MODEL)
    system = load_system()
    with open(os.path.join(ROOT, "data", "conversation.json")) as f:
        turns = json.load(f)["turns"]
    if args.turns:
        turns = turns[:args.turns]
    names = [n for n in CONDITIONS if not args.only or n in args.only.split(",")]
    # warm up the kernels
    c = make_prompt_cache(model)
    prefill(model, c, tok.encode(system, add_special_tokens=False)[:1024])
    del c
    rng = random.Random(0)
    all_rows = []
    for rep in range(args.reps):
        order = names[:]
        rng.shuffle(order)
        for n in order:
            all_rows += run_condition(model, tok, system, turns, n, rep)
    with open(args.out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    env = {
        "model": MODEL, "runtime": "mlx_lm", "prefill_chunk": CHUNK,
        "mlx_lm_version": __import__("mlx_lm").__version__,
        "mlx_version": mx.__version__,
        "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "memory_gb": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30,
        "macos": platform.mac_ver()[0], "python": platform.python_version(),
        "reps": args.reps, "conditions": names,
    }
    with open(os.path.join(os.path.dirname(args.out), "env.json"), "w") as f:
        json.dump(env, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
