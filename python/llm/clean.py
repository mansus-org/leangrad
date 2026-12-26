"""Chapter 25 (docs/25-data.md): look at a fine-tuning set, and clean it.

The chats chapter 26 fine-tunes on, checked before a model sees them:

    1. rules     drop answers that are too short, cut off, refusals, or mostly repetition
    2. exact     drop chats whose question was seen before, up to case, spacing and punctuation
    3. near      drop chats whose question and answer both nearly repeat an earlier chat's (MinHash)
    4. leakage   drop training chats whose question nearly repeats a held-out one

Every rule prints how much it removed and an example: a rule nobody looks at is
a rule nobody can trust.

    uv run --group llm llm/clean.py [--threshold 0.7] [--rows 60000]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import zlib
from collections import Counter, defaultdict

import numpy as np

SHINGLE = 5  # words per shingle
PRIME = (1 << 31) - 1  # products of two numbers below it fit in 64 bits
REFUSAL = re.compile(r"\bas an ai\b|\bi'?m sorry, but\b|\bi (?:cannot|can't|am unable to) (?:provide|access|browse|fulfill)\b", re.I)


UNFINISHED = set("""a an the and or but nor of to in on at by for from with into as than if while when where because is are
was were be been has have had this that these those their its his her our your my which who will would can could should
may might""".split())  # words a sentence doesn't end on


def normalize(text: str) -> str:
    """Lower case, no punctuation, single spaces: what two copies still have in common."""
    return " ".join(re.findall(r"\w+", text.lower()))


def complaint(answer: str) -> str | None:
    """Why this answer shouldn't be trained on, or None. Rules are guesses: read what they remove."""
    words = answer.split()
    if len(words) < 5:
        return "too short"
    if REFUSAL.search(answer[:200]):
        return "refusal"
    if len(words) > 50 and len(shingles(answer)) < 0.3 * (len(words) - SHINGLE + 1):
        return "repetitive"  # stuck in a loop: a table or a workout plan is above 0.35
    if len(words) > 50 and cut_off(answer):
        return "cut off"
    return None


def cut_off(answer: str) -> bool:
    """Does it stop in the middle of a sentence? Ending without punctuation isn't enough:
    lists, poems, signatures and code do that too."""
    last = answer.rstrip().splitlines()[-1]
    if not last[-1].isalnum() or "```" in answer:
        return False
    words = last.split()
    return words[-1].lower() in UNFINISHED or len(words) >= 12 and re.search(r"[.!?] ", last) is not None


def shingles(text: str) -> set[int]:
    """Every run of 5 words, as a 32-bit number. Two texts are near copies if they share most of them."""
    words = normalize(text).split()
    return {zlib.crc32(" ".join(words[i:i + SHINGLE]).encode()) for i in range(max(1, len(words) - SHINGLE + 1))}


def jaccard(a: set[int], b: set[int]) -> float:
    """Shared shingles over all shingles: 1 for the same set, 0 for nothing in common."""
    return len(a & b) / len(a | b)


class MinHash:
    """A short signature per text. For a random hash function, the chance that two sets
    have the same smallest hash is exactly their Jaccard similarity. So compare a few
    dozen smallest hashes instead of whole texts, and only texts that agree on a full
    band of them: the others never meet."""

    def __init__(self, bands: int = 16, rows: int = 4, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.bands, self.rows = bands, rows
        self.a = rng.integers(1, PRIME, bands * rows, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, bands * rows, dtype=np.uint64)

    def signature(self, s: set[int]) -> np.ndarray:
        x = np.fromiter(s, dtype=np.uint64, count=len(s)) % np.uint64(PRIME)
        return ((x[:, None] * self.a + self.b) % np.uint64(PRIME)).min(axis=0)

    def keys(self, s: set[int]) -> list[tuple[int, bytes]]:
        sig = self.signature(s).reshape(self.bands, self.rows)
        return [(b, sig[b].tobytes()) for b in range(self.bands)]


class Index:
    """The texts kept so far, findable by near copies."""

    def __init__(self, threshold: float) -> None:
        self.threshold, self.hash = threshold, MinHash()
        self.sets: list[set[int]] = []
        self.buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    def match(self, s: set[int], keys) -> tuple[int, float] | None:
        """The first kept text at least `threshold` similar, and how similar. Candidates are checked exactly."""
        for i in dict.fromkeys(i for k in keys for i in self.buckets.get(k, ())):
            if (sim := jaccard(s, self.sets[i])) >= self.threshold:
                return i, sim
        return None

    def add(self, s: set[int], keys) -> None:
        for k in keys:
            self.buckets[k].append(len(self.sets))
        self.sets.append(s)


def short(text: str, n: int = 150) -> str:
    return repr(text if len(text) <= n else text[:n] + "...")


def main() -> int:
    from data import exchanges

    args = argparse.ArgumentParser()
    args.add_argument("--threshold", type=float, default=0.7, help="the similarity that makes a copy")
    args.add_argument("--rows", type=int, default=60000)
    opts = args.parse_args()

    start = time.perf_counter()
    train = [c for c, _ in zip(exchanges("train", 0), range(opts.rows))]
    held = list(exchanges("val", 1))
    print(f"{len(train):,} training chats, {len(held):,} held out")

    removed: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)

    def drop(why: str, example: str) -> None:
        removed[why] += 1
        examples[why].append(example)

    # Compare questions: they hold the article or the code the chat is about.
    held_index, held_exact = Index(opts.threshold), {normalize(q) for q, _ in held}
    for q, _ in held:
        s = shingles(q)
        held_index.add(s, held_index.hash.keys(s))
    seen, index, kept = set(), Index(opts.threshold), []
    for q, a in train:
        if why := complaint(a):
            drop(why, short(a[-150:] if why == "cut off" else a))
            continue
        if (n := normalize(q)) in seen:
            drop("exact copy of a question", short(q))
            continue
        seen.add(n)
        s = shingles(q)
        keys = index.hash.keys(s)
        # A second question about the same article is new material. The same answer again isn't.
        hit = index.match(s, keys)
        if hit and jaccard(shingles(a), shingles(kept[hit[0]][1])) >= opts.threshold:
            drop("near copy", f"{hit[1]:.2f} {short(q)}\n          of {short(kept[hit[0]][0])}")
            continue
        if n in held_exact:
            drop("leak: held-out question", short(q))
            continue
        if hit := held_index.match(s, keys):
            drop("leak: nearly a held-out question", f"{hit[1]:.2f} {short(q)}\n          of {short(held[hit[0]][0])}")
            continue
        index.add(s, keys)
        kept.append((q, a))

    rng = np.random.default_rng(0)
    for why, n in removed.most_common():
        print(f"\n{why}: {n:,} ({n / len(train):.2%})")
        for i in rng.permutation(n)[:3]:
            print(f"   {examples[why][i]}")
    print(f"\nkept {len(kept):,} of {len(train):,} ({len(kept) / len(train):.1%}) in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
