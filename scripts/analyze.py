"""Step 3 - per-turn table (median TTFT over repeats) and figures."""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import CONDITIONS, ROOT

LABELS = {
    "no_reuse": "No cache reuse (reference)",
    "keep_reasoning": "Keep reasoning",
    "strip_immediately": "Strip immediately",
    "batch_compaction_4": "Batch compaction (every 4 turns)",
    "keep_last_2": "Keep last W=2",
    "strip_with_rollback": "Strip + rollback before reasoning",
}
# Okabe-Ito colorblind-safe palette
COLORS = {
    "no_reuse": "#999999", "keep_reasoning": "#0072B2", "strip_immediately": "#E69F00",
    "batch_compaction_4": "#009E73", "keep_last_2": "#D55E00", "strip_with_rollback": "#CC79A7",
}
MARKERS = {"no_reuse": "x", "keep_reasoning": "o", "strip_immediately": "s",
           "batch_compaction_4": "^", "keep_last_2": "D", "strip_with_rollback": "v"}


def main():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "per_turn_raw.jsonl"))]
    g = defaultdict(list)
    for r in rows:
        g[(r["condition"], r["turn"])].append(r)
    conds = [c for c in CONDITIONS if any(k[0] == c for k in g)]
    turns = sorted({k[1] for k in g})
    table = []
    for c in conds:
        for t in turns:
            rs = g[(c, t)]
            # token counts are deterministic; check that across repeats
            assert len({r["reprefilled_tokens"] for r in rs}) == 1
            table.append({
                "condition": c, "turn": t,
                "prompt_tokens": rs[0]["prompt_tokens"],
                "reused_tokens": rs[0]["reused_tokens"],
                "reprefilled_tokens": rs[0]["reprefilled_tokens"],
                "ttft_ms_median": round(1000 * st.median(r["ttft_s"] for r in rs), 1),
                "ttft_ms_min": round(1000 * min(r["ttft_s"] for r in rs), 1),
                "ttft_ms_max": round(1000 * max(r["ttft_s"] for r in rs), 1),
                "kv_mb_at_ttft": round(rs[0]["kv_mb_at_ttft"], 1),
                "kv_mb_end_of_turn": round(rs[0]["kv_mb_end_of_turn"], 1),
                "rollback_append_ms_median": (round(1000 * st.median(r["rollback_append_s"] for r in rs), 1)
                                              if rs[0]["rollback_append_s"] is not None else ""),
                "first_token": rs[0]["first_token"],
                "reps": len(rs),
            })
    out = os.path.join(ROOT, "results", "per_turn.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    # totals over turns 2..T (turn 1 is the same cold prefill everywhere)
    summary = {}
    for c in conds:
        tr = [r for r in table if r["condition"] == c and r["turn"] >= 2]
        summary[c] = {
            "reprefilled_tokens_turns_2_to_T": sum(r["reprefilled_tokens"] for r in tr),
            "ttft_ms_sum_turns_2_to_T": round(sum(r["ttft_ms_median"] for r in tr), 1),
            "ttft_ms_mean_turns_2_to_T": round(st.mean(r["ttft_ms_median"] for r in tr), 1),
            "ttft_ms_max_turns_2_to_T": max(r["ttft_ms_median"] for r in tr),
            "kv_mb_at_last_turn": [r for r in table if r["condition"] == c][-1]["kv_mb_at_ttft"],
            "prompt_tokens_last_turn": [r for r in table if r["condition"] == c][-1]["prompt_tokens"],
            "peak_gb": round(max(r["peak_gb_condition"] for r in rows if r["condition"] == c), 2),
        }
    # first-token agreement between conditions that see the same prompt
    same_prompt = ["no_reuse", "strip_immediately", "strip_with_rollback"]
    agree = all(len({next(r["first_token"] for r in table if r["condition"] == c and r["turn"] == t)
                     for c in same_prompt if c in conds}) == 1 for t in turns)
    summary["_first_token_agrees_across_same_prompt_conditions"] = agree
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    plt.rcParams.update({"font.size": 10})
    for key, ylabel, fname, logy in [
        ("reprefilled_tokens", "Tokens re-prefilled before first token", "reprefill_per_turn", False),
        ("ttft_ms_median", "Time to first token (ms, median of 3, log)", "ttft_per_turn", True),
        ("kv_mb_at_ttft", "KV cache at first token (MB)", "kv_per_turn", False),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        for c in conds:
            ys = [r[key] for r in table if r["condition"] == c]
            ax.plot(turns, ys, marker=MARKERS[c], color=COLORS[c], label=LABELS[c], lw=1.6, ms=4,
                    ls="--" if c == "no_reuse" else "-")
        ax.set_xlabel("Turn")
        ax.set_ylabel(ylabel)
        ax.set_xticks(turns)
        ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "figures", fname + ".png"), dpi=200)
        fig.savefig(os.path.join(ROOT, "figures", fname + ".pdf"))
        plt.close(fig)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
