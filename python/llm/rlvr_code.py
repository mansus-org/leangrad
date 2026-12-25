"""Chapter 27 (docs/27-reinforcement-learning.md): reinforcement learning on Python code.

The chat model of rlvr.py (Qwen2.5-0.5B-Instruct) writes Python functions for
MBPP's problems (Austin et al., 2021): short tasks for beginners, three unit
tests each. The prompt shows one test, which gives the function's name and how
it is called; judge.py runs all three in a sandbox, and the reward is 1 only if
all three pass, so an answer that copies the shown result earns nothing.
The loop is rlvr.py's, with two refinements from DAPO (Yu et al., 2025):

  dynamic sampling   keep drawing problems until --problems of them have a group
                     with something to teach (some attempts pass, some don't)
  reuse, clipped     each batch serves --epochs optimizer steps. After the first
                     the model has moved, so every token's p_new / p_old is
                     clipped to [1 - 0.2, 1 + 0.28]: PPO's clip, with DAPO's
                     higher ceiling, which lets rare good tokens grow faster

Scored before, every 50 steps and after, on test problems: greedy answers that
pass all tests (the reward), that pass only the shown test (copying), that
contain a code block at all; pass@k from sampled answers, and chapter 27's GSM8K
score, before and after only, to see what training on code did to maths.

    uv run --group llm llm/rlvr_code.py [--steps 200] [--epochs 2] [--passk 16]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

import rlvr
from common import SMALL_CHAT, WORK
from judge import extract, judge_all
from rlvr import attempts, parts, rows
from scoring import advantages, pass_at_k

ASK = "{text}\nYour code should pass this test:\n{test}\n\nWrite the function in Python, in one ```python block."


def mbpp(split: str) -> list[dict]:
    """MBPP's problems: text, code, test_list (three asserts), test_setup_code. Line ends as in Python."""
    path = hf_hub_download("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet", repo_type="dataset")
    return [{**r, "code": r["code"].replace("\r\n", "\n"), "test_setup_code": r["test_setup_code"].replace("\r\n", "\n")}
            for r in pq.read_table(path).to_pylist()]


def prompt_ids(tok, problem: dict, shots: list[dict] = ()) -> list[int]:
    """The problem as a chat, after `shots` solved examples (chapter 28's teacher), if any."""
    ask = lambda p: {"role": "user", "content": ASK.format(text=p["text"], test=p["test_list"][0])}  # noqa: E731
    turns = [m for s in shots for m in (ask(s), {"role": "assistant", "content": f"```python\n{s['code']}\n```"})]
    text = tok.apply_chat_template([*turns, ask(problem)], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


def check(tok, problems: list[dict], answers: list[list[int]]) -> list[list[bool]]:
    """One bool per test, for each answer to each problem."""
    texts = [tok.decode(a, skip_special_tokens=True) for a in answers]
    return judge_all([(t, p["test_list"], p["test_setup_code"]) for t, p in zip(texts, problems)])


def score(model, tok, test: list[dict], max_new: int, batch: int = 100) -> dict:
    """Greedy answers to the test problems, judged."""
    passed, shown, code, lengths, copied = [], [], [], [], []
    for s in range(0, len(test), batch):
        part = test[s:s + batch]
        answers = attempts(model, tok, [prompt_ids(tok, p) for p in part], max_new, sample=False)
        for p, a, r in zip(part, answers, check(tok, part, answers)):
            text = tok.decode(a, skip_special_tokens=True)
            passed.append(all(r))
            shown.append(r[0] and not all(r))
            code.append(extract(text) is not None)
            lengths.append(len(a))
            if shown[-1] and len(copied) < 2:
                copied.append(f"{p['text']}\n{text}")
    return {"all": np.mean(passed), "shown only": np.mean(shown), "code": np.mean(code),
            "tokens": np.mean(lengths), "examples": copied}


def passk(model, tok, test: list[dict], n: int, max_new: int, ks=(1, 4, 16), batch: int = 16) -> dict[int, float]:
    """pass@k for each k <= n, from n answers sampled at temperature 1 for each problem."""
    right = []
    for s in range(0, len(test), batch):
        part = test[s:s + batch]
        answers = attempts(model, tok, [p for q in part for p in [prompt_ids(tok, q)] * n], max_new, sample=True)
        r = check(tok, [q for q in part for _ in range(n)], answers)
        right += [sum(all(x) for x in r[j * n:(j + 1) * n]) for j in range(len(part))]
    return {k: float(np.mean([pass_at_k(n, c, k) for c in right])) for k in ks if k <= n}


def report(when: str, model, tok, test, max_new: int, full: bool, opts, gsm8k) -> None:
    s = score(model, tok, test, max_new)
    print(f"{when}: all tests pass {s['all']:.1%}, only the shown test {s['shown only']:.1%}, "
          f"code block {s['code']:.1%}, {s['tokens']:.0f} tokens per answer ({len(test)} test problems)", flush=True)
    for e in s["examples"] if full else []:
        print(f"  passes the shown test only:\n{e}\n", flush=True)
    if full and opts.passk:
        k = passk(model, tok, test[:opts.passk_problems], opts.passk, max_new)
        print(f"{when}: " + ", ".join(f"pass@{j} {v:.1%}" for j, v in k.items())
              + f" ({opts.passk} samples for each of {min(len(test), opts.passk_problems)} problems)", flush=True)
    if full and gsm8k:
        g = rlvr.score(model, tok, gsm8k, 320)
        print(f"{when}: GSM8K right and stated {g['stated']:.1%}, right anywhere {g['anywhere']:.1%} "
              f"({len(gsm8k)} problems)", flush=True)


def logp(h: torch.Tensor, head: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -torch.nn.functional.cross_entropy((h @ head.T).float(), target, reduction="none")


def clipped_loss(h, head, target, weight, old, low: float, high: float) -> torch.Tensor:
    """PPO's clipped objective as a loss: -sum min(ratio * A, clip(ratio) * A), ratio = p / p_old.
    At ratio 1 its gradient is rlvr.policy_loss's."""
    ratio = (logp(h, head, target) - old).exp()
    return -torch.minimum(ratio * weight, ratio.clamp(1 - low, 1 + high) * weight).sum()


def clipped_update(model, optimizer, prompts, answers, weights: np.ndarray, opts, micro: int = 16) -> None:
    """--epochs optimizer steps on one batch of attempts, each token's ratio to the
    sampling model clipped."""
    batches = parts(prompts, answers, weights, micro)
    tokens = sum(len(answers[i]) for part in batches for i in part)
    head = model.lm_head.weight
    old = []  # log p of every token under the model that wrote it, before any step
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for part in batches:
            h, target = rows(model, prompts, answers, part)
            old.append(logp(h, head, target))
    for _ in range(opts.epochs):
        for part, before in zip(batches, old):
            weight = torch.tensor(np.repeat(weights[part], [len(answers[i]) for i in part]),
                                  device="cuda", dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, target = rows(model, prompts, answers, part)
                loss = checkpoint(clipped_loss, h, head, target, weight, before, opts.clip_low, opts.clip_high,
                                  use_reentrant=False)
            (loss / tokens).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--steps", type=int, default=200)
    args.add_argument("--problems", type=int, default=8, help="problems per step, each with a useful group")
    args.add_argument("--group", type=int, default=8, help="attempts at each problem")
    args.add_argument("--epochs", type=int, default=2, help="optimizer steps on each batch")
    args.add_argument("--lr", type=float, default=2e-6)
    args.add_argument("--clip-low", type=float, default=0.2)
    args.add_argument("--clip-high", type=float, default=0.28)
    args.add_argument("--max-new", type=int, default=400, help="longest attempt, in tokens")
    args.add_argument("--test", type=int, default=500, help="MBPP test problems to score")
    args.add_argument("--passk", type=int, default=16, help="samples per problem for pass@k; 0 skips it")
    args.add_argument("--passk-problems", type=int, default=200)
    args.add_argument("--gsm8k", type=int, default=500, help="GSM8K test problems to score; 0 skips it")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--out", default="rlvr_code")
    opts = args.parse_args()

    torch.manual_seed(opts.seed)
    rng = np.random.default_rng(opts.seed)
    tok = AutoTokenizer.from_pretrained(SMALL_CHAT)
    model = AutoModelForCausalLM.from_pretrained(SMALL_CHAT, dtype=torch.float32).to("cuda")
    # The prompt split (10 problems) is kept for chapter 28's examples.
    train, test = mbpp("train") + mbpp("validation"), mbpp("test")[:opts.test]
    gsm8k = rlvr.problems("test")[:opts.gsm8k] if opts.gsm8k else []
    order = rng.permutation(len(train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.lr, betas=(0.9, 0.95), weight_decay=0.0)
    print(f"{len(train)} training problems, {len(test)} test problems")

    report("before", model, tok, test, opts.max_new, True, opts, gsm8k)
    start, drawn, recent = time.perf_counter(), 0, []
    for step in range(1, opts.steps + 1):
        # Sample and check; keep only groups with something to teach (dynamic sampling).
        prompts, answers, kept, rewards, tried = [], [], [], [], 0
        while len(kept) < opts.problems and tried < 4 * opts.problems:
            chosen = [train[order[(drawn + j) % len(train)]] for j in range(opts.problems)]
            drawn, tried = drawn + opts.problems, tried + opts.problems
            asked = [p for c in chosen for p in [prompt_ids(tok, c)] * opts.group]
            written = attempts(model, tok, asked, opts.max_new, sample=True)
            r = np.array([all(x) for x in check(tok, [c for c in chosen for _ in range(opts.group)], written)],
                         dtype=float).reshape(opts.problems, opts.group)
            rewards.append(r.mean())
            for j in np.flatnonzero((r.sum(axis=1) > 0) & (r.sum(axis=1) < opts.group))[:opts.problems - len(kept)]:
                prompts += asked[j * opts.group:(j + 1) * opts.group]
                answers += written[j * opts.group:(j + 1) * opts.group]
                kept.append(r[j])
        recent.append((np.mean(rewards), tried, len(kept)))
        if kept:
            for group in optimizer.param_groups:
                group["lr"] = opts.lr * min(1.0, step / 10)  # a short warmup, then constant
            clipped_update(model, optimizer, prompts, answers, advantages(np.array(kept)).reshape(-1), opts)
        if step % 10 == 0:
            got, tries, useful = np.mean(recent[-10:], axis=0)
            print(f"step {step}/{opts.steps}: reward {got:.3f} over the last 10 steps, "
                  f"{tries:.1f} problems drawn for {useful:.1f} useful groups per step, "
                  f"{(time.perf_counter() - start) / step:.1f} s/step", flush=True)
        if step % 50 == 0 and step < opts.steps:
            report(f"after {step} steps", model, tok, test, opts.max_new, False, opts, gsm8k)
    report("after", model, tok, test, opts.max_new, True, opts, gsm8k)
    out = WORK / opts.out
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
