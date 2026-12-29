"""Shared helpers: chat rendering in the Qwen3 format and history policies.

Each assistant turn has a reasoning block and a final answer. A history policy
decides, for every earlier turn, whether its reasoning stays in the prompt.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "mlx-community/Qwen3-1.7B-4bit"

SYSTEM_INTRO = (
    "You are a staff assistant at Riverbend Bike Co-op. Answer using only the "
    "handbook below. Give the final numbers clearly and keep the final answer short.\n\n"
)


def load_system():
    with open(os.path.join(ROOT, "data", "handbook.md")) as f:
        return SYSTEM_INTRO + f.read().strip()


def load_questions():
    with open(os.path.join(ROOT, "data", "questions.json")) as f:
        return json.load(f)


def render_assistant_history(reasoning, answer, keep_reasoning):
    if keep_reasoning:
        return f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>\n"
    return f"<|im_start|>assistant\n{answer}<|im_end|>\n"


def reply_text(reasoning, answer):
    """What the model emits after '<|im_start|>assistant\\n' (the generated tokens)."""
    return f"<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>"


def answer_only_text(answer):
    return f"{answer}<|im_end|>"


def render_prompt(system, turns, t, keep_fn):
    """Prompt for turn t (1-indexed). turns[i] = dict(user, reasoning, answer).
    keep_fn(i, t) -> bool says whether turn i's reasoning stays in history."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n"
    for i in range(1, t):
        tr = turns[i - 1]
        s += f"<|im_start|>user\n{tr['user']}<|im_end|>\n"
        s += render_assistant_history(tr["reasoning"], tr["answer"], keep_fn(i, t))
    s += f"<|im_start|>user\n{turns[t - 1]['user']}<|im_end|>\n<|im_start|>assistant\n"
    return s


# ---- history policies -------------------------------------------------------
BATCH_EVERY = 4   # batch compaction: strip all reasoning at once every 4 turns
WINDOW = 2        # keep-last-W: keep reasoning of the last 2 assistant turns


def keep_all(i, t):
    return True


def strip_all(i, t):
    return False


def batch_compaction(i, t):
    last_compaction = BATCH_EVERY * ((t - 1) // BATCH_EVERY)
    return i > last_compaction


def keep_last_w(i, t):
    return i >= t - WINDOW


def batch_trim(k, w=WINDOW):
    """Keep-last-W, but the trim only runs every k turns.

    The trim runs before turns 1, k+1, 2k+1, ... and strips the reasoning of every
    turn older than the last w at that moment. Between trims nothing is stripped,
    so the cached prefix stays valid. k=1 is the same as keep_last_w.
    """
    def policy(i, t):
        last_trim = k * ((t - 1) // k) + 1
        return i >= last_trim - w
    return policy


CONDITIONS = {
    # name: (history policy, reuse cache?, roll back before reasoning?)
    "no_reuse": (strip_all, False, False),
    "keep_reasoning": (keep_all, True, False),
    "strip_immediately": (strip_all, True, False),
    "batch_compaction_4": (batch_compaction, True, False),
    "keep_last_2": (keep_last_w, True, False),
    "strip_with_rollback": (strip_all, True, True),
    # batch-trim the reasoning of everything older than W=2, once every k turns
    "batch_trim_w2_k2": (batch_trim(2), True, False),
    "batch_trim_w2_k3": (batch_trim(3), True, False),
    "batch_trim_w2_k4": (batch_trim(4), True, False),
}
