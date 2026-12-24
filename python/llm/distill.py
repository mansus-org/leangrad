"""Chapter 27 (docs/27-distilling-a-real-model.md), step 3: fine-tune the student until its next-token distributions match the teacher's.

The student (common.STUDENT) is loaded with transformers and trained in plain
PyTorch. Every step is written out instead of hidden in a Trainer, because
each one is a technique worth knowing:

  loss        KL(teacher || student) per answer token, over the teacher's top k
              tokens plus one "tail" bin for the rest; optionally mixed with
              cross-entropy on the actual answer tokens (--ce)
  precision   bf16 autocast for the matmuls; weights, gradients and AdamW
              state stay in fp32
  optimizer   AdamW (decoupled weight decay, none on norms), linear warmup
              then cosine decay of the learning rate
  batches     sequences grouped by length, padded on the right up to a token
              budget per micro-batch; gradients accumulate over micro-batches
              until a step has seen --step-tokens answer tokens, and every
              answer token weighs the same in its step
  stability   gradients clipped to a global norm of 1
  memory      activation checkpointing in the transformer; the LM head and the
              loss run over chunks of positions and are recomputed in the
              backward pass, so the [positions x 248,320] logits never exist
              all at once. Same idea as leangrad's fused kernel: don't store
              what is cheap to recompute.
  evaluation  KL and cross-entropy on held-out data, before and after

    uv run --group llm llm/distill.py [--epochs 1] [--lr 3e-5] [--ce 0] [--limit N]

Plain supervised fine-tuning is the same loop with the teacher's term off: the
loss is then only the cross-entropy on the answer tokens. (The KL is still
printed, to compare with the distilled student, so the teacher files are needed.)

    uv run --group llm llm/distill.py --kl 0 --ce 1 --out sft
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import STUDENT, WORK, Sequences, TopK

CHUNK = 1024  # positions per LM-head chunk: 1024 x 248,320 fp32 logits = 1 GB


def token_losses(h: torch.Tensor, head: torch.Tensor, ids: torch.Tensor, lq: torch.Tensor,
                 target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position KL(teacher || student) and student cross-entropy for hidden
    states h [c, d]. The teacher gives its top-k ids [c, k] and log-probs lq."""
    logits = (h @ head.T).float()  # [c, V]: bf16 matmul, fp32 softmax
    ls = logits.log_softmax(-1)
    lp = ls.gather(1, ids)  # the student's log-probs of the teacher's top k
    q = lq.exp()
    # The tail: all tokens outside the teacher's top k, as one bin on each side.
    # log(1 - sum of the top k) computed stably from their log-sum-exp.
    q_tail = (1 - q.sum(1)).clamp_min(1e-9)
    p_top = torch.logsumexp(lp, 1).clamp_max(-1e-6)
    lp_tail = torch.log(-torch.expm1(p_top))
    kl = (q * (lq - lp)).sum(1) + q_tail * (q_tail.log() - lp_tail)
    ce = -ls.gather(1, target[:, None])[:, 0]
    return kl, ce


def chunked_losses(h: torch.Tensor, head: torch.Tensor, ids, lq, target, train: bool):
    """Sums of KL and CE over all positions, one chunk of logits at a time. In
    training, each chunk is recomputed in the backward pass (checkpoint)."""
    kl_sum = ce_sum = h.new_zeros((), dtype=torch.float32)
    for s in range(0, len(h), CHUNK):
        part = (h[s:s + CHUNK], head, ids[s:s + CHUNK], lq[s:s + CHUNK], target[s:s + CHUNK])
        kl, ce = checkpoint(token_losses, *part, use_reentrant=False) if train else token_losses(*part)
        kl_sum, ce_sum = kl_sum + kl.sum(), ce_sum + ce.sum()
    return kl_sum, ce_sum


class Batches:
    """Micro-batches of sequences with similar lengths, and the optimizer steps they form."""

    def __init__(self, data: Sequences, topk: TopK, batch_tokens: int, step_tokens: int, seed: int) -> None:
        self.data, self.topk = data, topk
        lengths = np.diff(data.starts)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(data))
        # Sort within blocks of 64 random sequences: little padding, still shuffled.
        order = np.concatenate([b[np.argsort(lengths[b])] for b in np.array_split(order, max(1, len(order) // 64))])
        micro, current = [], []
        for i in order:
            if current and (len(current) + 1) * max(lengths[current + [i]]) > batch_tokens:
                micro.append(current)
                current = []
            current.append(int(i))
        micro.append(current)
        micro = [micro[j] for j in rng.permutation(len(micro))]
        answers = lambda mb: int(sum(lengths[i] - data.first[i] for i in mb))  # noqa: E731
        self.steps, step, tokens = [], [], 0
        for mb in micro:
            step.append(mb)
            tokens += answers(mb)
            if tokens >= step_tokens:
                self.steps.append((step, tokens))
                step, tokens = [], 0
        if step:
            self.steps.append((step, tokens))

    def tensors(self, mb: list[int], pad: int, device):
        """Right-padded tokens [b, T], the hidden-state rows that predict answer
        tokens (as flat indices into [b * T]), and the teacher rows for them."""
        seqs = [self.data[i] for i in mb]
        T = max(len(s) for s in seqs)
        tokens = np.full((len(seqs), T), pad, dtype=np.int64)
        rows, positions = [], []
        for b, (i, s) in enumerate(zip(mb, seqs)):
            tokens[b, :len(s)] = s
            f = int(self.data.first[i])
            positions.append(b * T + np.arange(f - 1, len(s) - 1))  # position p predicts token p + 1
            rows.append(np.arange(self.topk.rows[i], self.topk.rows[i + 1]))
        rows = np.concatenate(rows)
        targets = np.concatenate([s[int(self.data.first[i]):] for i, s in zip(mb, seqs)])
        t = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)  # noqa: E731
        return (t(tokens, torch.long), t(np.concatenate(positions), torch.long),
                t(self.topk.ids[rows], torch.long), t(self.topk.logprobs[rows], torch.float32),
                t(targets, torch.long))


def hidden(model, tokens: torch.Tensor) -> torch.Tensor:
    """Last hidden states [b, T, d]: the decoder without the LM head."""
    return model.model(input_ids=tokens).last_hidden_state


@torch.no_grad()
def evaluate(model, batches: Batches, pad: int, device) -> dict[str, float]:
    model.eval()
    kl = ce = 0.0
    n = 0
    for step, _ in batches.steps:
        for mb in step:
            tokens, positions, ids, lq, target = batches.tensors(mb, pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden(model, tokens).flatten(0, 1)[positions]
                k, c = chunked_losses(h, model.lm_head.weight, ids, lq, target, train=False)
            kl, ce, n = kl + k.item(), ce + c.item(), n + len(target)
    model.train()
    return {"kl": kl / n, "ce": ce / n, "teacher_ce": float(-batches.topk.target.mean())}


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--epochs", type=float, default=1.0)
    args.add_argument("--lr", type=float, default=3e-5)
    args.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    args.add_argument("--weight-decay", type=float, default=0.01)
    args.add_argument("--kl", type=float, default=1.0, help="weight of the KL to the teacher; 0 for plain fine-tuning")
    args.add_argument("--ce", type=float, default=0.0, help="weight of cross-entropy on the answer tokens")
    args.add_argument("--batch-tokens", type=int, default=8192, help="tokens per micro-batch, padding included")
    args.add_argument("--step-tokens", type=int, default=16384, help="answer tokens per optimizer step")
    args.add_argument("--limit", type=int, default=0, help="train on the first N sequences only")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--out", default="student", help="folder in work/ for the trained model")
    opts = args.parse_args()
    if opts.kl == 0 and opts.ce == 0:
        args.error("--kl 0 needs --ce 1: there is no loss left to train on")

    torch.manual_seed(opts.seed)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(STUDENT)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = sum(p.numel() for p in model.parameters())
    print(f"student: {STUDENT}, {params / 1e9:.2f}B parameters, on {torch.cuda.get_device_name(device)}")

    train, val = (Sequences.load(WORK / "data" / f"{s}.npz") for s in ("train", "val"))
    train_k, val_k = (TopK.load(WORK / "teacher" / f"{s}.npz") for s in ("train", "val"))
    if opts.limit:
        train.first = train.first[:opts.limit]
        train.starts = train.starts[:opts.limit + 1]
    batches = Batches(train, train_k, opts.batch_tokens, opts.step_tokens, opts.seed)
    val_batches = Batches(val, val_k, opts.batch_tokens, 10**9, 0)
    total_steps = max(1, round(len(batches.steps) * opts.epochs))
    print(f"train: {len(train)} sequences, {train.answer_tokens():,} answer tokens, "
          f"{len(batches.steps)} steps per epoch; training {total_steps} steps")

    before = evaluate(model, val_batches, pad, device)
    print(f"held-out before: KL {before['kl']:.4f}  CE {before['ce']:.4f}  "
          f"(teacher CE {before['teacher_ce']:.4f}) nats/token")

    # Weight decay on matrices only: decaying norm gains and biases toward 0 only hurts.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": opts.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=opts.lr, betas=(0.9, 0.95))
    warmup = max(1, int(opts.warmup * total_steps))

    def lr_at(step: int) -> float:  # linear warmup, then cosine down to 10%
        if step < warmup:
            return opts.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return opts.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    start, seen = time.perf_counter(), 0
    for step in range(total_steps):
        micro, answer_tokens = batches.steps[step % len(batches.steps)]
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        kl_total = ce_total = 0.0
        for mb in micro:
            tokens, positions, ids, lq, target = batches.tensors(mb, pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = hidden(model, tokens).flatten(0, 1)[positions]
                kl, ce = chunked_losses(h, model.lm_head.weight, ids, lq, target, train=True)
            # Every answer token of the step weighs the same, whatever its micro-batch.
            ((opts.kl * kl + opts.ce * ce) / answer_tokens).backward()
            kl_total, ce_total = kl_total + kl.item(), ce_total + ce.item()
            seen += tokens.numel()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == total_steps - 1:
            elapsed = time.perf_counter() - start
            print(f"step {step + 1}/{total_steps}: KL {kl_total / answer_tokens:.4f}  "
                  f"CE {ce_total / answer_tokens:.4f}  grad norm {norm:.2f}  lr {lr_at(step):.1e}  "
                  f"{seen / elapsed:,.0f} tokens/s", flush=True)

    after = evaluate(model, val_batches, pad, device)
    print(f"held-out after:  KL {after['kl']:.4f}  CE {after['ce']:.4f}  "
          f"(teacher CE {after['teacher_ce']:.4f}) nats/token")
    out = WORK / opts.out
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out} ({(time.perf_counter() - start) / 60:.1f} min of training)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
