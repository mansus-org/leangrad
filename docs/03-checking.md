# 3. Trust, but check: reference interpreter and gradient checking

**Read:** `LeanGrad/Cpu.lean`, `LeanGrad/GradCheck.lean`, `Examples/Check.lean`;
twins `leangrad/cpu.py`, `leangrad/gradcheck.py`, `python/tests/test_engine.py`.
**Run:** `lake exe check`, `cd python && uv run --group test pytest`.

## A slow, obviously correct executor

`Cpu.run` evaluates a tape in float64, one node at a time, with loops a
reader can verify by eye. It is not meant to be fast. Every optimization
later in the course (GPU kernels, scheduling, fusion) is checked against it.
When a fast path disagrees with the reference, the fast path is wrong until
proven otherwise.

## Central differences

For each entry x_k of a parameter:

    ∂L/∂x_k ≈ (L(x + h·e_k) − L(x − h·e_k)) / 2h

The Taylor terms of order h cancel, so the truncation error is O(h²).
Floating point adds a rounding error of about ε·|L|/h, where ε ≈ 1.1e-16 in
float64. The total, O(h²) + O(ε/h), is smallest near h ≈ ε^(1/3) ≈ 5e-6.
`numericGrad` uses h = 1e-5. The perceptron's analytic gradients agree to
about 1e-12, which is as close as float64 gets.

It costs two forward passes per parameter entry, so it is only for small
problems. It also only runs the forward part of the tape: it checks `grad`
against the definition of the derivative, not against itself.

## Comparing numbers

`maxRelErr a b = max_k |a_k − b_k| / max(1, |a_k|, |b_k|)`: a relative error
for large values, and an absolute one below 1, so values near zero don't
blow it up.

Expected sizes:

- **CPU gradient vs central differences:** about 1e-12 (both float64).
- **GPU float32 vs CPU float64:** about 1e-8 to 1e-6. A float32 sum of n terms
  carries a relative error up to about n·6e-8 (usually √n times that). The
  checks allow 1e-5 (tests) or 1e-4 (the large benchmark).
- **GPU fused vs unfused:** they also differ at the 1e-8 level, because fusion
  adds numbers in a different order. Floating-point addition is not
  associative, so any change of schedule changes the last bits. This is why
  "bitwise identical" is a much stronger promise than "correct".

Our GPU reductions add in a fixed order (no atomics), so each plan gives the
same bits on every run. Atomics-based reductions don't, which is one reason
PyTorch has a "deterministic algorithms" switch.

## Exercises

1. Sweep h from 1e-1 to 1e-12 for one gradient entry and plot the error on
   log-log axes. Find the V shape and check where its bottom is.
2. Run the gradient check in float32 (numpy `float32`). What is the best error
   you can get, and at which h?
3. Write a property test: random tapes (random ops on random shapes, a scalar
   loss at the end) must pass the gradient check. It finds bugs in VJPs that
   hand-written cases miss.
