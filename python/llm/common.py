"""Chapter 24 (docs/24-distilling-a-real-model.md). What the distillation scripts share: models, paths, and the two on-disk formats.

    data.py      chat data, tokenized        -> work/data/{train,val}.npz     (Sequences)
    teacher.py   teacher top-k per position  -> work/teacher/{train,val}.npz  (TopK)
    distill.py   fine-tune the student       -> work/student/
    chat.py      compare answers before and after
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"  # generated files: a few GB, safe to delete

# The student: the smallest Qwen3.5, as pretrained (no chat tuning), so the
# effect of fine-tuning is plain to see. Its tokenizer (248,320 entries) is
# the one the whole Qwen3.5 / 3.6 family shares, which is what makes
# logit distillation from a bigger family member possible.
STUDENT = "Qwen/Qwen3.5-0.8B-Base"

# Chapters 25 and 26 start from an ordinary small chat model instead: it can
# already do a little of what they train, so there is something to improve.
SMALL_CHAT = "Qwen/Qwen2.5-0.5B-Instruct"

# The teacher: Qwen3.6-35B-A3B (a mixture of experts: 35B weights, 3B used per
# token), as Unsloth's 4-bit GGUF (UD-Q4_K_M, one of the sizes PolyStrata offers).
TEACHER_REPO = "unsloth/Qwen3.6-35B-A3B-GGUF"
TEACHER_FILE = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"


@dataclass
class Sequences:
    """Token sequences back to back: sequence i is tokens[starts[i]:starts[i+1]],
    and its answer starts at index first[i] within it."""

    tokens: np.ndarray  # int32
    starts: np.ndarray  # int64, len(self) + 1 entries
    first: np.ndarray  # int32

    def __len__(self) -> int:
        return len(self.first)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.tokens[self.starts[i]:self.starts[i + 1]]

    def answer_tokens(self) -> int:
        return int((np.diff(self.starts) - self.first).sum())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, tokens=self.tokens, starts=self.starts, first=self.first)

    @classmethod
    def load(cls, path: Path) -> Sequences:
        f = np.load(path)
        return cls(f["tokens"], f["starts"], f["first"])

    @classmethod
    def build(cls, seqs: list[np.ndarray], first: list[int]) -> Sequences:
        starts = np.zeros(len(seqs) + 1, dtype=np.int64)
        np.cumsum([len(s) for s in seqs], out=starts[1:])
        return cls(np.concatenate(seqs).astype(np.int32), starts, np.array(first, dtype=np.int32))


@dataclass
class TopK:
    """The teacher at every answer position: sequence i, position first[i] + j is
    row rows[i] + j. Row r: the k most likely next tokens (ids[r], most likely
    first) with their log-probabilities, and the log-probability the teacher
    gave the token that actually comes next (target[r])."""

    ids: np.ndarray  # int32 [rows, k]
    logprobs: np.ndarray  # float32 [rows, k]
    target: np.ndarray  # float32 [rows]
    rows: np.ndarray  # int64, len(sequences) + 1 entries

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=self.ids, logprobs=self.logprobs, target=self.target, rows=self.rows)

    @classmethod
    def load(cls, path: Path) -> TopK:
        f = np.load(path)
        return cls(f["ids"], f["logprobs"], f["target"], f["rows"])
