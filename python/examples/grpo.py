"""Chapter 23 (docs/23-reinforcement-learning.md): reinforcement learning on our engine, with GRPO.

After pretraining (examples/transformer.py) a model imitates its data. RL
changes what it *wants*: it generates, a program scores what it generated, and
training makes high-scoring generations more likely. That is the step that
turns pretrained LLMs into assistants (RLHF: the score comes from a model of
human preferences) and into reasoners (the score checks a math answer or runs
code's tests: "verifiable rewards").

Here the reward is checkable by a one-line program: how many times does the
model's continuation of a prompt contain TARGET (default "the")? The tiny
character model writes it now and then; RL should make it write it more.
(A count gives a denser signal than yes/no: a rare yes/no reward leaves most
groups all-zero, and an all-equal group teaches nothing.)

GRPO (Group Relative Policy Optimization, DeepSeekMath 2024), per step:
  1. for each of P prompts, sample G continuations from the current model
  2. score them: reward r_i = number of TARGETs in continuation i
  3. advantage within each prompt's group: A_i = (r_i - mean r) / (std r + eps):
     better than its siblings -> positive, worse -> negative. No value network
     needed: the group is the baseline.
  4. update: raise log p of tokens in positively-scored continuations and
     lower it in negative ones, i.e. minimize  -sum_t w_t log p(token_t)  with
     w_t = A_i - beta * (log p(token_t) - log p_ref(token_t)).
     The second term is a KL penalty: it pulls the model back toward the
     pretrained one (p_ref), which keeps it from "reward hacking" its way into
     text that scores but is garbage (try --beta 0 to watch it happen).
     beta = 0.2 by default: at 0.05 the penalty is too weak and the model
     still collapses into "thethethe" (chapter 23's results).
Since the samples come from the current model and we take one step per batch,
this is plain policy gradient with a group baseline (PPO's ratio clipping
would only matter for several steps on one batch).

Inside nix-shell, from python/:  uv run examples/grpo.py [--steps 60] [--target the] [--beta 0.2]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from leangrad import Tape, grad
from leangrad import transformer as tf
from leangrad.gpu import vulkan
from leangrad.gpu.backend import Compiled
from leangrad.infer import Decoder, generate

from generate import load  # examples/generate.py
from transformer import Adam, corpus  # examples/transformer.py

T = 128  # the training tape's window: prompt + continuation, padded


def log_probs(logits: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """log p(tokens[t]) under the rows logits[t], computed stably."""
    z = logits - logits.max(axis=1, keepdims=True)
    return z[np.arange(len(tokens)), tokens] - np.log(np.exp(z).sum(axis=1))


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--steps", type=int, default=60)
    args.add_argument("--target", default="the")
    args.add_argument("--prompts", type=int, default=4, help="P prompts per step")
    args.add_argument("--group", type=int, default=8, help="G samples per prompt")
    args.add_argument("--prompt-len", type=int, default=24)
    args.add_argument("--gen-len", type=int, default=48)
    args.add_argument("--beta", type=float, default=0.2, help="KL penalty weight")
    args.add_argument("--lr", type=float, default=1e-3)
    opts = args.parse_args()

    cfg, chars, params = load()
    reference = {k: v.copy() for k, v in params.items()}  # the frozen pretrained model
    text = corpus()
    data = chars.encode(text)
    rng = np.random.default_rng(0)
    gpu = vulkan.Backend(opts.device)
    decoder = Decoder(gpu, cfg, max_len=T)
    # Forward-only tapes give per-token log-probs; the weighted tape trains.
    fwd = Tape()
    fwd_logits, _, _ = tf.build(fwd, cfg, T)
    forward = Compiled(gpu, fwd, [fwd_logits])
    t = Tape()
    _, loss, nodes = tf.build(t, cfg, T, weighted=True)
    names = list(nodes)
    train = Compiled(gpu, t, [loss, *grad(t, loss, [nodes[k] for k in names])])
    adam = Adam(params)

    def reward(continuation: str) -> float:
        return float(continuation.count(opts.target))

    def evaluate(n: int = 64) -> float:
        """Mean reward of continuations of fresh prompts."""
        decoder.load(params)
        hits = 0.0
        for _ in range(n):
            s = int(rng.integers(0, len(data) - opts.prompt_len))
            out = generate(decoder, list(data[s:s + opts.prompt_len]), opts.gen_len, 1.0, rng)
            hits += reward(chars.decode(out[opts.prompt_len:]))
        return hits / n

    print(f"reward: how many {opts.target!r} in a {opts.gen_len}-character continuation; "
          f"before RL: {evaluate():.2f} on average")
    start = time.perf_counter()
    for step in range(1, opts.steps + 1):
        decoder.load(params)
        batch = []  # (tokens, advantage) per sample
        rewards = []
        for _ in range(opts.prompts):
            s = int(rng.integers(0, len(data) - opts.prompt_len))
            prompt = list(data[s:s + opts.prompt_len])
            group = [generate(decoder, prompt, opts.gen_len, 1.0, rng) for _ in range(opts.group)]
            r = np.array([reward(chars.decode(g[opts.prompt_len:])) for g in group])
            rewards.append(r.mean())
            if r.std() == 0:
                continue  # all equal: no sample is better than another, nothing to learn
            for g, a in zip(group, (r - r.mean()) / (r.std() + 1e-6)):
                batch.append((np.array(g), a))
        if not batch:
            continue
        total = {k: np.zeros_like(p) for k, p in params.items()}
        forward_policy = {"targets": np.zeros(T)}
        for tokens, advantage in batch:
            ids = np.zeros(T)
            ids[:len(tokens) - 1] = tokens[:-1]  # position t predicts token t + 1
            targets = np.zeros(T)
            targets[:len(tokens) - 1] = tokens[1:]
            gen = slice(opts.prompt_len - 1, len(tokens) - 1)  # positions that predict generated tokens
            # log p and log p_ref of the generated tokens (for the KL term)
            forward.write({**params, **forward_policy, "ids": ids})
            lp = log_probs(forward.run()[0][gen], targets[gen].astype(int))
            forward.write({**reference, "ids": ids})
            lp_ref = log_probs(forward.run()[0][gen], targets[gen].astype(int))
            weights = np.zeros(T)
            weights[gen] = (advantage - opts.beta * (lp - lp_ref)) / (len(batch) * opts.gen_len)
            # minimize sum_t weights_t * cross_entropy_t = -sum_t weights_t * log p_t
            train.write({**params, "ids": ids, "targets": targets, "weights": weights})
            out = train.run()
            for k, g in zip(names, out[1:]):
                total[k] += g
        adam.step(params, total, opts.lr)
        if step % 10 == 0:
            print(f"step {step}: mean reward of this step's samples {np.mean(rewards):.2f} "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)

    print(f"after RL: {evaluate():.2f} on average")
    decoder.load(params)
    for _ in range(3):
        s = int(rng.integers(0, len(data) - opts.prompt_len))
        out = generate(decoder, list(data[s:s + opts.prompt_len]), opts.gen_len, 1.0, rng)
        print(f"  {chars.decode(out[:opts.prompt_len])!r} -> {chars.decode(out[opts.prompt_len:])!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
