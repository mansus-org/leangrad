"""Chapter 29 (docs/29-a-system-one-model.md): turn a chat model into one that decides.

A "System One" model reads a state and a closed question, and returns a
probability for every allowed answer. It writes nothing. An ordinary language
model nearly does that already: it gives every token a probability. So list the
options as letters, run the model ONCE, and look only at the scores of those
letters at the last position:

    state + question + "A. ... B. ... C. ..."  ->  one forward pass  ->  softmax over {A, B, C}

Training is cross-entropy over the options, with no new layers. Three kinds of
question share this one mechanism:

    yes/no   two options                        (BoolQ: does the passage say so?)
    choice   up to 14 named options, shuffled   (DBpedia: what is this article about?)
    score    ordered levels; the answer is the  (HelpSteer2: how long-winded is this reply?)
             average level, weighted by probability

A fourth data set (Banking77) is never trained on. It tests whether the model
learned to decide, or only learned three tasks.

    uv run --group llm llm/system_one.py [--per-task 4000] [--lr 1e-5]
    uv run --group llm llm/system_one.py --lora 16 --lr 2e-4 --out system_one_lora
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import string
import sys
import time
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import lora
from common import SMALL_CHAT, WORK
from scoring import ece, expected_level, fit_temperature, nll, softmax

LETTERS = string.ascii_uppercase


@dataclass
class Decision:
    task: str
    state: str
    question: str
    options: list[str]
    label: int  # the index of the right option


# The data: four public data sets, rewritten as decisions.

def table(repo: str, file: str):
    return pq.read_table(hf_hub_download(repo, file, repo_type="dataset"))


def words(name: str) -> str:
    """MeanOfTransportation -> mean of transportation; card_not_working -> card not working."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ").lower().strip(" ?")


def label_names(t, column: str) -> list[str]:
    return json.loads(t.schema.metadata[b"huggingface"])["info"]["features"][column]["names"]


def pick(names: list[str], right: int, count: int, rng) -> tuple[list[str], int]:
    """The right name among count - 1 wrong ones, in random order: the letter then
    says nothing about the answer, and the model has to read the options."""
    wrong = rng.choice([i for i in range(len(names)) if i != right], size=count - 1, replace=False)
    shown = rng.permutation([right, *wrong])
    return [words(names[i]) for i in shown], int(np.flatnonzero(shown == right)[0])


def yes_no(split: str, count: int, rng) -> list[Decision]:
    t = table("google/boolq", f"data/{split}-00000-of-00001.parquet")
    rows = t.take(rng.permutation(t.num_rows)[:count]).to_pylist()
    return [Decision("yes/no", r["passage"], r["question"].capitalize() + "?", ["yes", "no"], 0 if r["answer"] else 1)
            for r in rows]


def choice(split: str, count: int, rng) -> list[Decision]:
    t = table("fancyzhx/dbpedia_14", f"dbpedia_14/{split}-00000-of-00001.parquet")
    names, out = label_names(t, "label"), []
    for r in t.take(rng.permutation(t.num_rows)[:count]).to_pylist():
        options, label = pick(names, r["label"], int(rng.integers(3, 15)), rng)
        out.append(Decision("choice", r["content"].strip(), "What is this text about?", options, label))
    return out


LEVELS = ["very short and to the point", "short", "of medium length", "long and detailed", "very long-winded"]


def rating(split: str, count: int, rng) -> list[Decision]:
    path = hf_hub_download("nvidia/HelpSteer2", f"{split}.jsonl.gz", repo_type="dataset")
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    return [Decision("score", f"Request: {rows[i]['prompt']}\n\nReply: {rows[i]['response']}",
                     "How long-winded is the reply, for this request?", LEVELS, rows[i]["verbosity"])
            for i in rng.permutation(len(rows))[:count]]


def unseen(count: int, rng) -> list[Decision]:
    t = table("PolyAI/banking77", "data/test-00000-of-00001.parquet")
    names, out = label_names(t, "label"), []
    for r in t.take(rng.permutation(t.num_rows)[:count]).to_pylist():
        options, label = pick(names, r["label"], 8, rng)
        out.append(Decision("unseen", r["text"], "What does this bank customer need help with?", options, label))
    return out


def decisions(tok, n: int, m: int, max_len: int, seed: int):
    """(train, tune, test, rng): n training and m test decisions of each kind, with their prompts."""
    rng = np.random.default_rng(seed)

    def ready(made: list[Decision], count: int) -> list[tuple[list[int], Decision]]:
        """The first `count` decisions that fit in max_len tokens, with their prompts."""
        fits = ((ids, d) for d in made if (ids := encode(tok, d, max_len)) is not None)
        return [pair for pair, _ in zip(fits, range(count))]

    train = [x for make in (yes_no, choice, rating) for x in ready(make("train", 3 * n, rng), n)]
    held = [ready(make(split, 6 * m, rng), 2 * m)
            for make, split in ((yes_no, "validation"), (choice, "test"), (rating, "validation"))]
    # Half of the held-out decisions tune one temperature; the other half is the test.
    tune = [x for part in held for x in part[len(part) // 2:]]
    test = [x for part in held for x in part[:len(part) // 2]] + ready(unseen(2 * m, rng), m)
    return train, tune, test, rng


# The model: one forward pass, one row of scores.

def letter_ids(tok) -> torch.Tensor:
    return torch.tensor([tok(c).input_ids[0] for c in LETTERS], device="cuda")


def encode(tok, d: Decision, max_len: int) -> list[int] | None:
    """The decision as a prompt, state first. None if it is too long."""
    listed = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(d.options))
    text = f"{d.state}\n\nQuestion: {d.question}\n{listed}\n\nReply with one letter."
    ids = tok(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                      add_generation_prompt=True), add_special_tokens=False).input_ids
    return ids if len(ids) <= max_len else None


def option_logits(model, letters: torch.Tensor, prompts: list[list[int]], counts: list[int]) -> torch.Tensor:
    """[batch, most options]: the scores of the option letters after each prompt.
    Letters that aren't options of a question get -inf, so softmax gives them 0."""
    width = max(map(len, prompts))
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts], device="cuda")
    last = torch.tensor([len(p) - 1 for p in prompts], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(input_ids=ids).last_hidden_state[torch.arange(len(prompts), device="cuda"), last]
    most = max(counts)
    # Only the rows of the output layer that belong to our letters: 14 products, not 151,936.
    z = h.float() @ model.lm_head.weight[letters[:most]].float().T
    used = torch.arange(most, device="cuda")[None] < torch.tensor(counts, device="cuda")[:, None]
    return z.masked_fill(~used, -math.inf)


@torch.no_grad()
def predict(model, letters, data: list[tuple[list[int], Decision]], batch: int = 32) -> list[np.ndarray]:
    """One array of option logits per decision."""
    model.eval()
    out: list[np.ndarray] = [None] * len(data)  # type: ignore[list-item]
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        counts = [len(data[i][1].options) for i in part]
        z = option_logits(model, letters, [data[i][0] for i in part], counts).cpu().numpy().astype(np.float64)
        for i, row, n in zip(part, z, counts):
            out[i] = row[:n]
    model.train()
    return out


def report(when: str, data, logits: list[np.ndarray], temperature: float = 1.0) -> None:
    print(f"\n{when}\n{'task':8} {'n':>5} {'accuracy':>9} {'sure of it':>10} {'ECE':>6} {'NLL':>6} {'guess':>6}")
    for task in dict.fromkeys(d.task for _, d in data):
        rows = [(softmax(z / temperature), z, d) for (_, d), z in zip(data, logits) if d.task == task]
        top = np.array([p.max() for p, _, _ in rows])
        right = np.array([p.argmax() == d.label for p, _, d in rows], dtype=float)
        loss = nll([z for _, z, _ in rows], [d.label for _, _, d in rows], temperature)
        guess = np.mean([math.log(len(d.options)) for _, _, d in rows])  # the NLL of equal probabilities
        line = (f"{task:8} {len(rows):5} {right.mean():9.1%} {top.mean():10.1%} "
                f"{ece(top, right):6.3f} {loss:6.3f} {guess:6.3f}")
        if task == "score":
            line += f"   off by {np.mean([abs(expected_level(p) - d.label) for p, _, d in rows]):.2f} levels"
        print(line, flush=True)


@torch.no_grad()
def latency(model, tok, letters, d: Decision) -> None:
    """The same question, decided in one pass and answered in writing."""
    ids = encode(tok, d, 512)
    as_json = tok(tok.apply_chat_template(
        [{"role": "user", "content": f"{d.state}\n\nQuestion: {d.question}\nOptions: {', '.join(d.options)}\n\n"
          'Reply with JSON: {"answer": <option>, "confidence": <0 to 1>}'}],
        tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    model.eval()

    def median_ms(f) -> float:
        times = []
        for _ in range(25):
            torch.cuda.synchronize()
            start = time.perf_counter()
            f()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
        return float(np.median(times[5:]))  # the first few warm up

    def write():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.generate(as_json, max_new_tokens=20, min_new_tokens=20, do_sample=False,
                                  pad_token_id=tok.pad_token_id)

    print(f"\nlatency, one question of {len(ids)} tokens: one pass {median_ms(lambda: option_logits(model, letters, [ids], [len(d.options)])):.1f} ms, "
          f"writing 20 tokens {median_ms(write):.1f} ms")


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--per-task", type=int, default=4000, help="training decisions of each kind")
    args.add_argument("--test", type=int, default=1000, help="held-out decisions of each kind")
    args.add_argument("--epochs", type=int, default=1)
    args.add_argument("--batch", type=int, default=16)
    args.add_argument("--lr", type=float, default=1e-5)
    args.add_argument("--max-len", type=int, default=512, help="skip longer prompts")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--lora", type=int, default=0, metavar="R", help="train rank-R corrections instead of the weights")
    args.add_argument("--out", default="system_one", help="save to llm/work/OUT")
    opts = args.parse_args()

    torch.manual_seed(opts.seed)
    tok = AutoTokenizer.from_pretrained(SMALL_CHAT)
    model = AutoModelForCausalLM.from_pretrained(SMALL_CHAT, dtype=torch.float32).to("cuda")
    letters = letter_ids(tok)
    train, tune, test, rng = decisions(tok, opts.per_task, opts.test, opts.max_len, opts.seed)
    print(f"train {len(train)} decisions, tune {len(tune)}, test {len(test)}")
    report("BEFORE: the ordinary chat model, read the same way", test, predict(model, letters, test))

    if opts.lora:
        lora.add(model, opts.lora, alpha=2 * opts.lora)
    trained = [p for p in model.parameters() if p.requires_grad]
    print(f"\ntraining {sum(p.numel() for p in trained):,} of {sum(p.numel() for p in model.parameters()):,} parameters")
    decay = [p for p in trained if p.ndim >= 2]
    no_decay = [p for p in trained if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                                  lr=opts.lr, betas=(0.9, 0.95))
    steps = opts.epochs * len(train) // opts.batch
    warmup = max(1, steps // 20)
    order = np.concatenate([rng.permutation(len(train)) for _ in range(opts.epochs)])
    start, losses = time.perf_counter(), []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        batch = [train[i] for i in order[step * opts.batch:(step + 1) * opts.batch]]
        z = option_logits(model, letters, [ids for ids, _ in batch], [len(d.options) for _, d in batch])
        loss = torch.nn.functional.cross_entropy(z, torch.tensor([d.label for _, d in batch], device="cuda"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        t = (step - warmup) / max(1, steps - warmup)
        for group in optimizer.param_groups:
            group["lr"] = opts.lr * ((step + 1) / warmup if step < warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * t)))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{steps}: loss {np.mean(losses[-50:]):.3f}, "
                  f"{(time.perf_counter() - start) / (step + 1):.2f} s/step", flush=True)

    print(f"peak GPU memory in training: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if opts.lora:
        lora.merge(model)

    after = predict(model, letters, test)
    report("AFTER: trained on the first three tasks", test, after)
    temperature = fit_temperature(predict(model, letters, tune), [d.label for _, d in tune])
    report(f"AFTER, all logits divided by {temperature:.2f}", test, after, temperature)

    print("\nexamples")
    for i in [next(i for i, (_, d) in enumerate(test) if d.task == t) for t in ("yes/no", "choice", "score", "unseen")]:
        d, p = test[i][1], softmax(after[i] / temperature)
        print(f"  {d.question}  right: {d.options[d.label]}")
        print("   ", ", ".join(f"{d.options[j]} {p[j]:.2f}" for j in np.argsort(-p)[:3]))
    latency(model, tok, letters, next(d for _, d in test if d.task == "unseen"))
    out = WORK / opts.out
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
