"""Chapter 27 (docs/27-reinforcement-learning.md): reinforcement learning with verifiable rewards.

An ordinary small chat model (Qwen2.5-0.5B-Instruct) practises grade-school
maths (GSM8K). Nobody shows it a worked solution. It writes several attempts at
each problem, a program checks the final number, and training makes the attempts
that got it right more likely. This is GRPO, as in examples/grpo.py, on a model
that can do something. Per step:

  1. sample    G attempts at each of P problems, from the current model
  2. check     reward 1 if the last line says "Answer: <the right number>", else 0
  3. compare   advantage = how much better than the group's average
  4. update    raise log p of the tokens of better attempts, lower the others

Only the answer key is used: the worked solutions in the data are never read.

    uv run --group llm llm/rlvr.py [--steps 200] [--lr 2e-6] [--test 500]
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

from common import SMALL_CHAT, WORK
from scoring import advantages, reward, to_number

ASK = ("{question}\n\nReason step by step, briefly. Then end with one last line of the form\n"
       "Answer: <number>")


def problems(split: str) -> list[tuple[str, float]]:
    """(question, final number). GSM8K's solutions end in "#### 72": keep only the 72."""
    path = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset")
    return [(r["question"], to_number(r["answer"].split("####")[1])) for r in pq.read_table(path).to_pylist()]


def prompt_ids(tok, question: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": ASK.format(question=question)}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


@torch.no_grad()
def attempts(model, tok, prompts: list[list[int]], max_new: int, sample: bool) -> list[list[int]]:
    """One answer per prompt, as tokens, up to and including the end-of-turn token.
    Prompts are padded on the LEFT, so that all of them end where writing starts."""
    width = max(map(len, prompts))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device="cuda")
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
    how = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0) if sample else dict(do_sample=False)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(ids, attention_mask=mask, max_new_tokens=max_new, repetition_penalty=1.0,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **how)
    model.train()
    answers = []
    for row in out[:, width:].tolist():
        end = row.index(tok.eos_token_id) + 1 if tok.eos_token_id in row else len(row)
        answers.append(row[:end])
    return answers


def score(model, tok, test: list[tuple[str, float]], max_new: int, batch: int = 100) -> dict[str, float]:
    """Greedy answers to the test problems. `stated`: right, on an "Answer:" line (the
    reward). `anywhere`: the last number in the text is right, whatever the format.
    If only the first one rises, the model learned to format, not to solve."""
    stated, anywhere, lengths = [], [], []
    for s in range(0, len(test), batch):
        part = test[s:s + batch]
        for ids, (_, truth) in zip(attempts(model, tok, [prompt_ids(tok, q) for q, _ in part], max_new, False), part):
            text = tok.decode(ids, skip_special_tokens=True)
            stated.append(reward(text, truth))
            anywhere.append(to_number(text) == truth)
            lengths.append(len(ids))
    return {"stated": np.mean(stated), "anywhere": np.mean(anywhere), "tokens": np.mean(lengths)}


def policy_loss(h: torch.Tensor, head: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Sum of weight * cross-entropy. Lowering it raises log p where weight > 0 and lowers it where < 0."""
    logits = (h @ head.T).float()
    return (weight * torch.nn.functional.cross_entropy(logits, target, reduction="none")).sum()


def parts(prompts, answers, weights: np.ndarray, micro: int) -> list[list[int]]:
    """The attempts that carry any weight, in micro-batches of similar lengths."""
    keep = sorted((i for i in range(len(answers)) if weights[i] != 0), key=lambda i: len(prompts[i]) + len(answers[i]))
    return [keep[s:s + micro] for s in range(0, len(keep), micro)]


def rows(model, prompts, answers, part: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """For attempts `part`: the hidden states at the positions that predict their
    answer tokens, and those tokens. Call it under autocast."""
    seqs = [prompts[i] + answers[i] for i in part]
    width = max(map(len, seqs))
    # Padded on the right this time: a causal model's real tokens never see it.
    ids = torch.tensor([q + [0] * (width - len(q)) for q in seqs], device="cuda")
    where = np.concatenate([b * width + np.arange(len(prompts[i]) - 1, len(q) - 1)  # position p predicts p + 1
                            for b, (i, q) in enumerate(zip(part, seqs))])
    target = torch.tensor([t for i in part for t in answers[i]], device="cuda")
    h = model.model(input_ids=ids).last_hidden_state.flatten(0, 1)[torch.as_tensor(where, device="cuda")]
    return h, target


def update(model, prompts, answers, weights: np.ndarray, micro: int = 16) -> None:
    """Add up the policy gradient over all attempts that carry any weight."""
    batches = parts(prompts, answers, weights, micro)
    tokens = sum(len(answers[i]) for part in batches for i in part)
    for part in batches:
        weight = torch.tensor(np.repeat(weights[part], [len(answers[i]) for i in part]),
                              device="cuda", dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, target = rows(model, prompts, answers, part)
            loss = checkpoint(policy_loss, h, model.lm_head.weight, target, weight, use_reentrant=False)
        (loss / tokens).backward()


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--steps", type=int, default=200)
    args.add_argument("--problems", type=int, default=8, help="problems per step")
    args.add_argument("--group", type=int, default=8, help="attempts at each problem")
    args.add_argument("--lr", type=float, default=2e-6)
    args.add_argument("--max-new", type=int, default=320, help="longest attempt, in tokens")
    args.add_argument("--test", type=int, default=500, help="held-out problems to score")
    args.add_argument("--seed", type=int, default=0)
    opts = args.parse_args()

    torch.manual_seed(opts.seed)
    rng = np.random.default_rng(opts.seed)
    tok = AutoTokenizer.from_pretrained(SMALL_CHAT)
    model = AutoModelForCausalLM.from_pretrained(SMALL_CHAT, dtype=torch.float32).to("cuda")
    train, test = problems("train"), problems("test")[:opts.test]
    order = rng.permutation(len(train))
    # No weight decay: we want to move the model only where a reward says so.
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def report(when: str) -> None:
        s = score(model, tok, test, opts.max_new)
        print(f"{when}: right and stated {s['stated']:.1%}, right anywhere {s['anywhere']:.1%}, "
              f"{s['tokens']:.0f} tokens per answer ({len(test)} test problems)", flush=True)

    report("before")
    start, recent = time.perf_counter(), []
    for step in range(1, opts.steps + 1):
        chosen = [train[order[(step * opts.problems + j) % len(train)]] for j in range(opts.problems)]
        prompts = [p for q, _ in chosen for p in [prompt_ids(tok, q)] * opts.group]
        answers = attempts(model, tok, prompts, opts.max_new, sample=True)
        r = np.array([reward(tok.decode(a, skip_special_tokens=True), chosen[i // opts.group][1])
                      for i, a in enumerate(answers)]).reshape(opts.problems, opts.group)
        weights = advantages(r)
        recent.append((r.mean(), (weights != 0).any(axis=1).mean()))
        if weights.any():
            for group in optimizer.param_groups:
                group["lr"] = opts.lr * min(1.0, step / 10)  # a short warmup, then constant
            update(model, prompts, answers, weights.reshape(-1))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 10 == 0:
            got, useful = np.mean(recent[-10:], axis=0)
            print(f"step {step}/{opts.steps}: reward {got:.3f} over the last 10 steps, "
                  f"{useful:.0%} of groups had something to teach, "
                  f"{(time.perf_counter() - start) / step:.1f} s/step", flush=True)
        if step % 50 == 0 and step < opts.steps:
            report(f"after {step} steps")
    report("after")
    out = WORK / "rlvr"
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
