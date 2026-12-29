"""Keep-last-W=2 vs batch-trimming everything older than W=2 every k turns.

Reads results/batch_trim/per_turn_raw.jsonl (written by
`python3 bench.py --reps 3 --only no_reuse,keep_reasoning,keep_last_2,batch_trim_w2_k2,batch_trim_w2_k3,batch_trim_w2_k4 --out ../results/batch_trim/per_turn_raw.jsonl`)
and writes a per-turn table, totals and one per-turn figure.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT

D = os.path.join(ROOT, "results", "batch_trim")
ORDER = ["no_reuse", "keep_reasoning", "keep_last_2", "batch_trim_w2_k2", "batch_trim_w2_k3", "batch_trim_w2_k4"]
LABELS = {
    "no_reuse": "No cache reuse (reference)",
    "keep_reasoning": "Keep all reasoning (reference)",
    "keep_last_2": "Keep last W=2, trim every turn",
    "batch_trim_w2_k2": "Batch trim older than W=2, every 2 turns",
    "batch_trim_w2_k3": "Batch trim older than W=2, every 3 turns",
    "batch_trim_w2_k4": "Batch trim older than W=2, every 4 turns",
}
# Okabe-Ito colorblind-safe palette
COLORS = {"no_reuse": "#999999", "keep_reasoning": "#0072B2", "keep_last_2": "#D55E00",
          "batch_trim_w2_k2": "#009E73", "batch_trim_w2_k3": "#CC79A7", "batch_trim_w2_k4": "#E69F00"}
MARKERS = {"no_reuse": "x", "keep_reasoning": "o", "keep_last_2": "D",
           "batch_trim_w2_k2": "^", "batch_trim_w2_k3": "s", "batch_trim_w2_k4": "v"}


def main():
    rows = [json.loads(l) for l in open(os.path.join(D, "per_turn_raw.jsonl"))]
    g = defaultdict(list)
    for r in rows:
        g[(r["condition"], r["turn"])].append(r)
    conds = [c for c in ORDER if any(k[0] == c for k in g)]
    turns = sorted({k[1] for k in g})
    table = []
    for c in conds:
        for t in turns:
            rs = g[(c, t)]
            assert len({r["reprefilled_tokens"] for r in rs}) == 1  # deterministic across repeats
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
                "reps": len(rs),
            })
    with open(os.path.join(D, "per_turn.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    summary = {}
    for c in conds:
        tc = [r for r in table if r["condition"] == c]
        tr = [r for r in tc if r["turn"] >= 2]  # turn 1 is the same cold prefill everywhere
        spikes = [r["turn"] for r in tr if r["reprefilled_tokens"] > 300]
        summary[c] = {
            "reprefilled_tokens_turns_2_to_T": sum(r["reprefilled_tokens"] for r in tr),
            "ttft_ms_sum_turns_2_to_T": round(sum(r["ttft_ms_median"] for r in tr), 1),
            "ttft_ms_mean_turns_2_to_T": round(st.mean(r["ttft_ms_median"] for r in tr), 1),
            "ttft_ms_max_turns_2_to_T": max(r["ttft_ms_median"] for r in tr),
            "turns_over_300_reprefilled": spikes,
            "ttft_ms_median_on_other_turns_2_to_T": (round(st.median(r["ttft_ms_median"] for r in tr
                                                                     if r["turn"] not in spikes), 1)
                                                    if len(spikes) < len(tr) else None),
            "kv_mb_peak_at_ttft": max(r["kv_mb_at_ttft"] for r in tc),
            "kv_mb_peak_end_of_turn": max(r["kv_mb_end_of_turn"] for r in tc),
            "kv_mb_at_last_turn": tc[-1]["kv_mb_at_ttft"],
            "prompt_tokens_last_turn": tc[-1]["prompt_tokens"],
            "peak_gb_process": round(max(r["peak_gb_condition"] for r in rows if r["condition"] == c), 2),
        }
    with open(os.path.join(D, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5))
    for ax, (key, ylabel, logy) in zip(axes, [
        ("reprefilled_tokens", "Tokens re-prefilled", False),
        ("ttft_ms_median", "Time to first token (ms, log)", True),
        ("kv_mb_at_ttft", "KV cache at first token (MB)", False),
    ]):
        for c in conds:
            ys = [r[key] for r in table if r["condition"] == c]
            ax.plot(turns, ys, marker=MARKERS[c], color=COLORS[c], label=LABELS[c], lw=1.5, ms=4,
                    ls="--" if c in ("no_reuse", "keep_reasoning") else "-")
        ax.set_xlabel("Turn")
        ax.set_ylabel(ylabel)
        ax.set_xticks(turns)
        ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "batch_trim_per_turn." + ext), dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
