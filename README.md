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

## Run it

```
pip install mlx-lm matplotlib
cd scripts
python3 gen_conversation.py   # optional, data/conversation.json is included
python3 bench.py --reps 3
python3 analyze.py
```

Needs an Apple silicon Mac. Peak memory in these runs was 2.3 GiB.

## Limits

One model, one conversation, one machine. Reasoning capped at 500 tokens. Replies are replayed, so answer quality
is not measured. TTFT is prefill only, with no network or queue time.

Made by Aarush Kandukoori
