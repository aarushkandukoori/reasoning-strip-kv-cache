"""Step 1 - generate the 10-turn conversation once (reasoning on).

The replies are then replayed token for token in every condition, so every
condition sees the same tokens and only the history policy changes.
Reasoning is capped at REASONING_CAP tokens; a capped block is closed with
</think> and the answer is generated after it.
"""
import json
import os
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from common import MODEL, ROOT, load_questions, load_system, render_prompt, strip_all

REASONING_CAP = 500
ANSWER_CAP = 250


def gen(model, tok, prompt, max_tokens, sampler):
    ids = tok.encode(prompt, add_special_tokens=False)
    out, n = "", 0
    for r in stream_generate(model, tok, ids, max_tokens=max_tokens, sampler=sampler):
        out += r.text
        n += 1
    return out, n


def main():
    mx.set_cache_limit(512 * 1024 * 1024)
    mx.random.seed(0)
    model, tok = load(MODEL)
    sampler = make_sampler(temp=0.6, top_p=0.95)
    system = load_system()
    questions = load_questions()
    turns = []
    for t, q in enumerate(questions, start=1):
        turns.append({"user": q, "reasoning": "", "answer": ""})
        prompt = render_prompt(system, turns, t, strip_all)
        t0 = time.time()
        text, n = gen(model, tok, prompt, REASONING_CAP + ANSWER_CAP, sampler)
        capped = False
        if "</think>" in text:
            head, ans = text.split("</think>", 1)
            reasoning = head.split("<think>", 1)[-1].strip("\n")
            # if the reasoning alone ran past the cap, trim it at the cap
            r_ids = tok.encode(reasoning, add_special_tokens=False)
            if len(r_ids) > REASONING_CAP:
                reasoning = tok.decode(r_ids[:REASONING_CAP]).strip("\n")
                capped = True
                ans = None
        else:
            r_ids = tok.encode(text.split("<think>", 1)[-1], add_special_tokens=False)
            reasoning = tok.decode(r_ids[:REASONING_CAP]).strip("\n")
            capped = True
            ans = None
        if ans is None:
            cont = prompt + f"<think>\n{reasoning}\n</think>\n\n"
            ans, _ = gen(model, tok, cont, ANSWER_CAP, sampler)
        answer = ans.replace("<|im_end|>", "").strip("\n").strip()
        turns[-1]["reasoning"] = reasoning
        turns[-1]["answer"] = answer
        turns[-1]["reasoning_capped"] = capped
        turns[-1]["reasoning_tokens"] = len(tok.encode(reasoning, add_special_tokens=False))
        turns[-1]["answer_tokens"] = len(tok.encode(answer, add_special_tokens=False))
        print(f"turn {t}: reasoning {turns[-1]['reasoning_tokens']} tok (capped={capped}), "
              f"answer {turns[-1]['answer_tokens']} tok, {time.time() - t0:.1f}s, "
              f"peak {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)
    out = os.path.join(ROOT, "data", "conversation.json")
    with open(out, "w") as f:
        json.dump({"model": MODEL, "reasoning_cap": REASONING_CAP, "turns": turns}, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
