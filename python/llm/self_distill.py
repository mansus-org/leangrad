"""Chapter 28 (docs/28-self-distillation.md): a generalist model distils itself into one skill.

Qwen2.5-0.5B-Instruct, the chat model of chapters 27 and 29, writes a little of
everything. Here it trains on nothing but Python functions that it wrote itself
(MBPP's problems, as in rlvr_code.py). Each round:

  1. teach    the model writes --group attempts at every training problem. With
              --shots N it first sees N solved problems in its prompt (MBPP's
              tasks 2, 3 and 4 for N = 3): the model plus examples is the teacher
  2. filter   judge.py runs each attempt's three tests; keep the ones that pass,
              at most --keep distinct ones per problem
  3. learn    fine-tune on what was kept, with the examples taken out of the
              prompt (chapter 26's loss, on the answer tokens only)

So the model learns to do every time what it did some of the time (rejection
sampling, as in STaR and ReST-EM), and to do without the examples what it did
with them (context distillation). No other model is involved, and no human
solution is read but the --shots examples.

Scored before and after each round: the skill (MBPP test problems, judged) and
one it wasn't trained on (chapter 27's GSM8K), to see what specializing costs.

    uv run --group llm llm/self_distill.py [--rounds 2] [--shots 3] [--out self_distill]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rlvr
from common import SMALL_CHAT, WORK
from rlvr import attempts, update
from rlvr_code import check, mbpp, prompt_ids, report


def harvest(model, tok, train: list[dict], shots: list[dict], opts, rng) -> list[tuple[list[int], list[int]]]:
    """(prompt without examples, answer) for every distinct attempt that passed all tests."""
    kept, solved, written = [], 0, 0
    for s in range(0, len(train), opts.batch):
        part = train[s:s + opts.batch]
        answers = attempts(model, tok, [p for q in part for p in [prompt_ids(tok, q, shots)] * opts.group],
                           opts.max_new, sample=True)
        results = check(tok, [q for q in part for _ in range(opts.group)], answers)
        written += len(answers)
        for j, problem in enumerate(part):
            good = sorted({tuple(a) for a, r in zip(answers[j * opts.group:(j + 1) * opts.group],
                                                    results[j * opts.group:(j + 1) * opts.group]) if all(r)})
            solved += bool(good)
            student = prompt_ids(tok, problem)
            kept += [(student, list(good[i])) for i in rng.permutation(len(good))[:opts.keep]]
    print(f"  kept {len(kept)} of {written} attempts; {solved} of {len(train)} problems solved at least once", flush=True)
    return kept


def learn(model, data: list[tuple[list[int], list[int]]], opts, rng) -> None:
    """Plain fine-tuning on the kept attempts: weight 1 on every answer token."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.lr, betas=(0.9, 0.95), weight_decay=0.0)
    order = np.concatenate([rng.permutation(len(data)) for _ in range(opts.epochs)])
    steps = len(order) // opts.step_size
    for step in range(steps):
        batch = [data[i] for i in order[step * opts.step_size:(step + 1) * opts.step_size]]
        for group in optimizer.param_groups:
            group["lr"] = opts.lr * min(1.0, (step + 1) / max(1, steps // 20))  # 5% warmup, then constant
        update(model, [p for p, _ in batch], [a for _, a in batch], np.ones(len(batch)))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    print(f"  {steps} steps of {opts.step_size} answers", flush=True)


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--rounds", type=int, default=2)
    args.add_argument("--shots", type=int, default=3, help="solved examples in the teacher's prompt; 0 for none")
    args.add_argument("--group", type=int, default=8, help="attempts at each training problem")
    args.add_argument("--keep", type=int, default=4, help="most distinct passing attempts kept per problem")
    args.add_argument("--epochs", type=int, default=2, help="passes over the kept attempts, per round")
    args.add_argument("--step-size", type=int, default=16, help="answers per optimizer step")
    args.add_argument("--lr", type=float, default=1e-5)
    args.add_argument("--batch", type=int, default=16, help="problems per generate call")
    args.add_argument("--max-new", type=int, default=400)
    args.add_argument("--limit", type=int, default=0, help="train on the first N problems only")
    args.add_argument("--test", type=int, default=500)
    args.add_argument("--passk", type=int, default=16, help="samples per problem for pass@k; 0 skips it")
    args.add_argument("--passk-problems", type=int, default=200)
    args.add_argument("--gsm8k", type=int, default=500, help="GSM8K test problems to score; 0 skips it")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--out", default="self_distill")
    opts = args.parse_args()

    torch.manual_seed(opts.seed)
    rng = np.random.default_rng(opts.seed)
    tok = AutoTokenizer.from_pretrained(SMALL_CHAT)
    model = AutoModelForCausalLM.from_pretrained(SMALL_CHAT, dtype=torch.float32).to("cuda")
    train, test = mbpp("train") + mbpp("validation"), mbpp("test")[:opts.test]
    train = train[:opts.limit] if opts.limit else train
    shots = mbpp("prompt")[1:1 + opts.shots]  # tasks 2, 3, 4: task 1 leans on two global variables
    gsm8k = rlvr.problems("test")[:opts.gsm8k] if opts.gsm8k else []
    print(f"{len(train)} training problems, {len(test)} test problems, {len(shots)} examples in the teacher's prompt")

    report("before", model, tok, test, opts.max_new, True, opts, gsm8k)
    start = time.perf_counter()
    for round_ in range(1, opts.rounds + 1):
        print(f"round {round_}:", flush=True)
        learn(model, harvest(model, tok, train, shots, opts, rng), opts, rng)
        report(f"after round {round_}", model, tok, test, opts.max_new, round_ == opts.rounds, opts, gsm8k)
        print(f"  {(time.perf_counter() - start) / 60:.0f} min so far", flush=True)
    out = WORK / opts.out
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
