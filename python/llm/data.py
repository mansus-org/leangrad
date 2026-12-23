"""Chapter 26 (docs/26-distilling-a-real-model.md), step 1: chat exchanges, tokenized exactly as both models will see them.

Source: HuggingFaceH4/ultrachat_200k (MIT license), multi-turn chats made for
training chat models. We keep the first question and answer of each chat,
render the question with the student's chat template and append the answer:

    <|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{answer}<|im_end|>
    ^ prompt                                                                             first ^

The answer is tokenized on its own and appended, so `first` (where the answer
starts) is exact. The teacher's logits and the training loss cover only the
answer: the student learns to answer, not to ask. Ending on <|im_end|> teaches
it when to stop. The empty <think> block is how Qwen's template asks for an
answer without visible reasoning.

    uv run --group llm llm/data.py [--train 4000] [--val 200] [--max-len 1024]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import STUDENT, WORK, Sequences

DATASET = "HuggingFaceH4/ultrachat_200k"
SHARDS = {  # one shard of each split is plenty: 60k and 23k chats
    "train": "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
    "val": "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
}


def exchanges(split: str, seed: int) -> Iterator[tuple[str, str]]:
    """(question, answer) pairs from one shard, in a seeded random order."""
    path = hf_hub_download(DATASET, SHARDS[split], repo_type="dataset")
    chats = pq.read_table(path, columns=["messages"]).column("messages").to_pylist()
    for i in np.random.default_rng(seed).permutation(len(chats)):
        m = chats[i]
        if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
            yield m[0]["content"].strip(), m[1]["content"].strip()


def encode(tok, question: str, answer: str) -> tuple[list[int], int]:
    """The exchange's tokens, and the index of the first answer token."""
    prompt = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False).input_ids
    a = tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
    return p + a, len(p)


def build(tok, split: str, count: int, max_len: int, seed: int) -> Sequences:
    seqs, first, seen = [], [], 0
    for question, answer in exchanges(split, seed):
        seen += 1
        ids, f = encode(tok, question, answer)
        if len(ids) <= max_len and len(ids) - f >= 16:  # fits, and has an answer worth learning
            seqs.append(np.array(ids, dtype=np.int32))
            first.append(f)
            if len(seqs) == count:
                break
    data = Sequences.build(seqs, first)
    lengths = np.diff(data.starts)
    print(f"{split}: {len(data)} exchanges (of {seen} read), {lengths.sum():,} tokens, "
          f"{data.answer_tokens():,} in answers; length median {int(np.median(lengths))}, max {lengths.max()}")
    return data


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--train", type=int, default=4000)
    args.add_argument("--val", type=int, default=200)
    args.add_argument("--max-len", type=int, default=1024)
    opts = args.parse_args()

    tok = AutoTokenizer.from_pretrained(STUDENT)
    example, f = encode(tok, "What is 2 + 2?", "4.")
    print(f"format: {tok.decode(example[:f])!r} + {tok.decode(example[f:])!r}\n")
    for split, count, seed in (("train", opts.train, 0), ("val", opts.val, 1)):
        build(tok, split, count, opts.max_len, seed).save(WORK / "data" / f"{split}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
