# What stripping reasoning costs a prefix cache

Per-turn time to first token (TTFT), re-prefilled tokens and KV cache size for five ways of handling reasoning
blocks in multi-turn chat history, measured on an open runtime (MLX on an Apple M4 Mac).

Based on Joseph Axisa's paper "Architecting Conversational Data Systems for Stateless LLM APIs: The Hydration
Proxy Pattern" (arXiv 2609.01834), which discusses compacting history or stripping reasoning steps and notes that
compaction causes a transient cache miss. This repo measures what each choice costs per turn.

Short write-up - [note.pdf](note.pdf)

## Setup

- Model - Qwen3-1.7B 4-bit (`mlx-community/Qwen3-1.7B-4bit`), `mlx_lm` 0.32.0, MLX 0.32.3, Apple M4, 24 GB.
- Conversation - 10 user turns about a fictional shop handbook in the system prompt (`data/handbook.md`,
  `data/questions.json`). Replies were generated once with reasoning on (reasoning capped at 500 tokens) and are
  replayed token for token in every condition (`data/conversation.json`), so only the history policy changes.
- Cache reuse - each turn the prompt is compared token by token with the cache, the cache is trimmed to the
  longest common prefix and only the rest is prefilled.

## Conditions

| Name | History policy |
|---|---|
| `no_reuse` | reference, full prefill every turn |
| `keep_reasoning` | every reasoning block stays |
| `strip_immediately` | every earlier reasoning block removed (the Qwen3 template default) |
| `batch_compaction_4` | reasoning kept, all of it stripped at once every 4 turns |
| `keep_last_2` | reasoning kept for the last 2 assistant turns only |
| `strip_with_rollback` | as `strip_immediately`, plus the cache is rolled back to just before the reasoning block after each reply and only the answer is appended |

## Results (turns 2 to 10)

| Condition | Re-prefilled tokens per turn | TTFT per turn (ms, median of 3) | KV cache at turn 10 |
|---|---|---|---|
| No reuse | 1,373 to 2,262 | 1,648 to 2,813 | 247 MB |
| Keep reasoning | 33 to 60 | 91 to 125 | 743 MB |
| Strip immediately | 60 to 181 | 90 to 247 | 247 MB |
| Batch compaction every 4 | 41 to 434 (spikes at turns 5 and 9) | 90 to 579 | 302.5 MB |
| Keep last W=2 | 1,304 to 1,382 from turn 4 | 1,704 to 1,817 from turn 4 | 358 MB |
| Strip + rollback | 33 to 60 | 87 to 93 | 247 MB |

MB here means 2^20 bytes. Every turn for every condition is in `results/per_turn.csv`; every run is in `results/per_turn_raw.jsonl`.

![TTFT per turn](figures/ttft_per_turn.png)

## Batch trim vs keep last W (second run)

An app that keeps only the last W turns of reasoning can apply that in two ways. It can trim every turn, which
breaks the cached prefix every turn. Or it can keep the last W turns but trim everything older than W only once
every k turns. This run compares the two with W=2, using the same model, chat and replayed replies as above.

| Name | History policy |
|---|---|
| `keep_last_2` | reasoning kept for the last 2 assistant turns, trim every turn |
| `batch_trim_w2_k2` | trim the reasoning of every turn older than the last 2, once every 2 turns (takes effect at turns 5, 7, 9; at turn 3 nothing is old enough) |
| `batch_trim_w2_k3` | same, once every 3 turns (before turns 4, 7, 10) |
| `batch_trim_w2_k4` | same, once every 4 turns (before turns 5, 9) |

With k=1 the batch trim is the same as `keep_last_2` (checked in code). `no_reuse` and `keep_reasoning` were run
again in the same session as references. Totals are over turns 2 to 10 (turn 1 is the same cold prefill everywhere).
TTFT is the median of 3 runs; no single run was more than 3.4% from its median.

| Policy | Re-prefilled tokens | Summed TTFT | Slow turns (over 300 tokens re-prefilled) | Slowest turn | Peak KV at first token |
|---|---|---|---|---|---|
| Keep last W=2, trim every turn | 9,394 | 12.4 s | 7 (turns 4 to 10) | 1,791 ms | 357.7 MB |
| Batch trim, every 2 turns | 4,585 | 6.2 s | 3 (turns 5, 7, 9) | 1,881 ms | 412.8 MB |
| Batch trim, every 3 turns | 4,715 | 6.3 s | 3 (turns 4, 7, 10) | 2,044 ms | 457.8 MB |
| Batch trim, every 4 turns | 3,412 | 4.7 s | 2 (turns 5, 9) | 2,122 ms | 499.5 MB |
| Keep all reasoning (reference) | 433 | 0.9 s | 0 | 122 ms | 743.4 MB |
| No cache reuse (reference) | 16,604 | 20.0 s | 9 | 2,761 ms | 247.4 MB |

What it shows

- Batch trimming every 2 turns re-prefills about half as many tokens as trimming every turn (4,585 vs 9,394), and
  the summed time to first token halves too (6.2 s vs 12.4 s). Every 4 turns cuts it to 3,412 tokens and 4.7 s.
- The cost moves into fewer, slightly bigger spikes. A batch trim re-prefills 1,317 to 1,625 tokens (1.7 to 2.1 s).
  Trimming every turn re-prefills 1,304 to 1,382 tokens (1.7 to 1.8 s) on every turn from turn 4. Between trims,
  turns take 88 to 105 ms.
- The price is memory. Peak KV grows with k, from 357.7 MB (trim every turn) to 412.8, 457.8 and 499.5 MB for
  k = 2, 3, 4. Keeping all reasoning reaches 743.4 MB.
- With only 10 turns, every 3 turns also gets three trims (turns 4, 7, 10), so it does not beat every 2 turns here.

So trimming every turn wins only on peak memory and on the single worst turn. When total prefill work or the
number of slow turns matters more, batch trimming wins, and a larger k gives fewer slow turns for a bit more peak
memory and a bigger worst turn.

![Batch trim per turn](figures/batch_trim_per_turn.png)

Short write-up - [addendum_batch_trim.pdf](addendum_batch_trim.pdf). Per-turn numbers -
`results/batch_trim/per_turn.csv`; every run - `results/batch_trim/per_turn_raw.jsonl`; totals -
`results/batch_trim/summary.json`.

## Run it

```
pip install mlx-lm matplotlib
cd scripts
python3 gen_conversation.py   # optional, data/conversation.json is included
python3 bench.py --reps 3
python3 analyze.py
# second run - batch trim vs keep last W
python3 bench.py --reps 3 --only no_reuse,keep_reasoning,keep_last_2,batch_trim_w2_k2,batch_trim_w2_k3,batch_trim_w2_k4 --out ../results/batch_trim/per_turn_raw.jsonl
python3 analyze_batch_trim.py
```

Needs an Apple silicon Mac. Peak memory in these runs was 2.3 GiB.

## Limits

One model, one conversation, one machine. Reasoning capped at 500 tokens. Replies are replayed, so answer quality
is not measured. TTFT is prefill only, with no network or queue time. The chat has no large tool outputs yet, so the case where
recent turns carry big tool results is not measured.

Made by Aarush Kandukoori
