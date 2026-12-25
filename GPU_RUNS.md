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

Machine: `nixos`, AMD Radeon 8060S (Strix Halo, gfx1151), torch 2.15.0+rocm10.0,
branch at 81fef44, fresh `nix-shell` (bwrap from the shell). Times are wall-clock,
including model load. Full output in `python/llm/results/<run>/log.txt`.

### 0. tests: passed, 9 s

`18 passed in 8.19s` (test_judge.py 11, test_scoring.py 7; none skipped, so bwrap was found).

### 1. `rlvr-smoke`: passed, 51 s

`update` still trains after the refactor. The run is too small to show learning (2 steps, no `step N` line, since those print every 10):

```
before: right and stated 5.0%, right anywhere 40.0%, 280 tokens per answer (20 test problems)
after: right and stated 5.0%, right anywhere 25.0%, 278 tokens per answer (20 test problems)
```

### 2. `code-smoke`: passed, 2 min 20 s

```
464 training problems, 20 test problems
before: all tests pass 30.0%, only the shown test 0.0%, code block 100.0%, 235 tokens per answer (20 test problems)
before: pass@1 21.9%, pass@4 50.0% (4 samples for each of 8 problems)
before: GSM8K right and stated 5.0%, right anywhere 35.0% (20 problems)
after: all tests pass 35.0%, only the shown test 0.0%, code block 100.0%, 231 tokens per answer (20 test problems)
after: pass@1 18.8%, pass@4 25.0% (4 samples for each of 8 problems)
after: GSM8K right and stated 5.0%, right anywhere 35.0% (20 problems)
```

### 3. `self-smoke`: passed, 1 min 5 s

```
16 training problems, 20 test problems, 3 examples in the teacher's prompt
before: all tests pass 30.0%, only the shown test 0.0%, code block 100.0%, 235 tokens per answer (20 test problems)
round 1:
  kept 13 of 128 attempts; 4 of 16 problems solved at least once
  1 steps of 16 answers
after round 1: all tests pass 25.0%, only the shown test 5.0%, code block 90.0%, 36 tokens per answer (20 test problems)
after round 1: pass@1 25.0%, pass@4 62.5% (4 samples for each of 8 problems)
after round 1: GSM8K right and stated 5.0%, right anywhere 30.0% (20 problems)
  1 min so far
```

After one optimizer step, answers drop from 235 to 36 tokens. The kept attempts come from the 3-shot prompt, whose examples are bare code blocks, so the student copies the teacher's format, not its explanations. That looks like context distillation at work. Worth watching in runs 5 and 6.

The one "passes the shown test only" example is a palindrome counter given for "substrings starting and ending with same characters": a real wrong answer, not test gaming.

### Speed

The smoke runs took a third to a half of the guessed times. The long runs will likely need well under the 1 to 3 h guessed.
