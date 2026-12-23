"""Chapter 27 (docs/27-distilling-a-real-model.md), step 2: the teacher's next-token distributions on the distillation data, via llama.cpp.

The teacher is a GGUF file: Qwen3.6-35B-A3B quantized to about 4.5 bits per
weight (Unsloth's UD-Q4_K_M, one of the sizes PolyStrata offers for this model),
which llama.cpp runs on the GPU through Vulkan. teacher.c (built here on first
use, against the Nix shell's llama.cpp) runs each sequence through the model
in one batch and keeps, at every answer position, the k most likely next
tokens and their log-probabilities.

Why only the top k: the full distribution is 248,320 floats per position
(1 MB). The top 32 usually hold nearly all the probability; what they miss
is kept as one number, the "tail" (1 - their sum), so the student still
trains against a proper distribution (see distill.py).

First, the teacher's vocabulary is compared with the student's tokenizer:
logit distillation only works if token i means the same thing to both.

    uv run --group llm llm/teacher.py [--k 32] [--ctx 1024]
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import HERE, STUDENT, TEACHER_FILE, TEACHER_REPO, WORK, Sequences, TopK

SRC = HERE / "teacher.c"
LIB = WORK / "libleangrad_teacher.so"


def build() -> Path:
    """Compile teacher.c if it changed. llama.h and libllama come from the Nix
    shell, whose compiler wrapper adds their paths (and an rpath)."""
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        LIB.parent.mkdir(parents=True, exist_ok=True)
        print(f"building {LIB.name}")
        # x86-64-v3 (AVX2, FMA): the top-k pass over 248k logits per position
        # vectorizes. (Nix's compiler wrapper drops -march=native.)
        subprocess.run(["cc", "-std=c11", "-O3", "-march=x86-64-v3", "-ffast-math", "-fopenmp", "-shared",
                        "-fPIC", str(SRC), "-o", str(LIB), "-lllama", "-lm"], check=True)
    return LIB


class Teacher:
    def __init__(self, path: Path, n_ctx: int) -> None:
        lib = ctypes.CDLL(str(build()))
        lib.lgt_error.restype = ctypes.c_char_p
        lib.lgt_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        lib.lgt_n_vocab.argtypes = [ctypes.c_void_p]
        lib.lgt_token_text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.lgt_token_text.restype = ctypes.c_char_p
        lib.lgt_topk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lgt_close.argtypes = [ctypes.c_void_p]
        self.lib, self.handle = lib, ctypes.c_void_p()
        self._check(lib.lgt_open(str(path).encode(), n_ctx, ctypes.byref(self.handle)))
        self.n_vocab = lib.lgt_n_vocab(self.handle)

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            self.lib.lgt_close(self.handle)
            self.handle = None

    def _check(self, rc: int) -> None:
        if rc:
            raise RuntimeError(self.lib.lgt_error().decode())

    def token_text(self, i: int) -> str:
        return self.lib.lgt_token_text(self.handle, i).decode("utf-8", errors="replace")

    def topk(self, tokens: np.ndarray, first: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For positions first..len-1: top-k ids, their log-probabilities, and the
        log-probability of the actual token."""
        tokens = np.ascontiguousarray(tokens, dtype=np.int32)
        rows = len(tokens) - first
        ids = np.empty((rows, k), dtype=np.int32)
        logprobs = np.empty((rows, k), dtype=np.float32)
        target = np.empty(rows, dtype=np.float32)
        self._check(self.lib.lgt_topk(self.handle, tokens.ctypes.data, len(tokens), first, k,
                                      ids.ctypes.data, logprobs.ctypes.data, target.ctypes.data))
        return ids, logprobs, target


def check_vocabulary(teacher: Teacher, tok) -> None:
    """Every token the student's tokenizer can produce must mean the same to the teacher."""
    n = len(tok)
    if teacher.n_vocab < n:
        raise SystemExit(f"teacher has {teacher.n_vocab} tokens, student tokenizer {n}")
    student = tok.convert_ids_to_tokens(list(range(n)))
    bad = [i for i in range(n) if teacher.token_text(i) != student[i]]
    if bad:
        raise SystemExit(f"{len(bad)} of {n} tokens differ, e.g. id {bad[0]}: "
                         f"teacher {teacher.token_text(bad[0])!r}, student {student[bad[0]]!r}")
    print(f"vocabulary: all {n:,} student tokens match the teacher's ({teacher.n_vocab:,} in the GGUF)")


def run(teacher: Teacher, data: Sequences, k: int, name: str) -> TopK:
    rows = np.zeros(len(data) + 1, dtype=np.int64)
    np.cumsum(np.diff(data.starts) - data.first, out=rows[1:])
    out = TopK(np.empty((rows[-1], k), dtype=np.int32), np.empty((rows[-1], k), dtype=np.float32),
               np.empty(rows[-1], dtype=np.float32), rows)
    start, done = time.perf_counter(), 0
    for i in range(len(data)):
        ids, logprobs, target = teacher.topk(data[i], int(data.first[i]), k)
        out.ids[rows[i]:rows[i + 1]], out.logprobs[rows[i]:rows[i + 1]], out.target[rows[i]:rows[i + 1]] = (
            ids, logprobs, target)
        done += len(data[i])
        if (i + 1) % 100 == 0 or i + 1 == len(data):
            elapsed = time.perf_counter() - start
            print(f"  {name}: {i + 1}/{len(data)} sequences, {done / elapsed:,.0f} tokens/s", flush=True)
    mass = np.exp(out.logprobs.astype(np.float64)).sum(axis=1)
    print(f"{name}: top-{k} mass mean {mass.mean():.4f} (min {mass.min():.3f}); "
          f"teacher cross-entropy on the answers {-out.target.mean():.3f} nats/token")
    return out


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--k", type=int, default=32)
    args.add_argument("--ctx", type=int, default=1024, help="longest sequence (data.py --max-len)")
    opts = args.parse_args()

    path = Path(hf_hub_download(TEACHER_REPO, TEACHER_FILE))
    print(f"teacher: {path.name} ({path.stat().st_size / 1e9:.1f} GB)")
    teacher = Teacher(path, opts.ctx)
    check_vocabulary(teacher, AutoTokenizer.from_pretrained(STUDENT))
    for split in ("val", "train"):
        data = Sequences.load(WORK / "data" / f"{split}.npz")
        run(teacher, data, opts.k, split).save(WORK / "teacher" / f"{split}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
