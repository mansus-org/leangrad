# GPU runs for the post-training chapters

For the agent on the `nixos` machine (Radeon 8060S). Everything runs inside
`nix-shell` from the repository root, then `cd python`. `shell.nix` now adds
bubblewrap, which `llm/judge.py` needs: run `nix-shell` again after pulling.

Please keep each run's full stdout as `python/llm/results/<run>/log.txt`
(`... 2>&1 | tee llm/results/<run>/log.txt`). The scripts print every number
the chapters need, so no other output files are required. Don't commit
checkpoints. Note the wall-clock time of each run in its results entry.

The time estimates are guesses from chapter 28's run (rlvr.py: about 20 s per
step of 64 attempts of up to 320 tokens). Nothing here has been run yet.

## Order

| # | run | command | what it checks or produces | guess |
|---|---|---|---|---|
| 0 | tests | `uv run --group test pytest tests/test_judge.py tests/test_scoring.py` | the sandbox and pass@k, on the CPU; `test_judge.py` skips if `bwrap` is missing, which would mean the shell is stale | 1 min |
| 1 | `rlvr-smoke` | `uv run --group llm llm/rlvr.py --steps 2 --test 20` | `update` was refactored (no change in behaviour intended): check it still trains | 3 min |
| 2 | `code-smoke` | `uv run --group llm llm/rlvr_code.py --steps 2 --test 20 --passk 4 --passk-problems 8 --gsm8k 20` | the whole pipeline of run 4, small | 5 min |
| 3 | `self-smoke` | `uv run --group llm llm/self_distill.py --rounds 1 --limit 16 --test 20 --passk 4 --passk-problems 8 --gsm8k 20` | the whole pipeline of run 5, small | 5 min |
| 4 | `rlvr_code` | `uv run --group llm llm/rlvr_code.py` | chapter 27, *Rewards from unit tests* | 2 to 3 h |
| 5 | `self_distill` | `uv run --group llm llm/self_distill.py` | chapter 28, *Results* (with examples in the teacher's prompt) | 1 to 2 h |
| 6 | `self_distill_plain` | `uv run --group llm llm/self_distill.py --shots 0 --out self_distill_plain` | chapter 28, *Results* (no examples: rejection sampling alone) | 1 to 2 h |

Runs 4 to 6 are independent of each other and of the earlier chapters' runs.
If GPU memory allows, 5 and 6 can run side by side.

## What the chapters need from each run

**Run 4, `rlvr_code` (chapter 27).** From the log:

- the `before`, `after 50/100/150 steps` and `after` lines: share of greedy
  answers that pass all tests, pass only the shown test, contain a code block,
  and tokens per answer, on 500 MBPP test problems;
- the `pass@1, pass@4, pass@16` lines, before and after (200 problems);
- the GSM8K lines, before and after (500 problems);
- every `step N` line: reward, problems drawn per useful group, s/step;
- the "passes the shown test only" examples printed after training, if any.

**Runs 5 and 6, `self_distill` and `self_distill_plain` (chapter 28).** From each
log:

- per round: `kept N of M attempts; S of 464 problems solved at least once`,
  and the MBPP line after the round;
- before and after the last round: pass@1/4/16, GSM8K;
- the minutes per round.

## Results

<!-- filled in by the GPU agent: one entry per run, with its real output -->
