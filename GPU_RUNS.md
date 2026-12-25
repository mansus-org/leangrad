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

The smoke runs took a third to a half of the guessed times. Run 4 took 1 h 43 min against a guess of 2 to 3 h.

### 4. `rlvr_code`: passed, 1 h 43 min (15:50 to 17:33 CET)

This run had the GPU to itself, so its s/step is clean. Default flags (200 steps, 8 problems × 8 attempts, 2 epochs, lr 2e-6, clip 0.2/0.28, seed 0).

```
464 training problems, 500 test problems
before: all tests pass 26.4%, only the shown test 6.8%, code block 97.8%, 251 tokens per answer (500 test problems)
before: pass@1 15.5%, pass@4 34.4%, pass@16 52.0% (16 samples for each of 200 problems)
before: GSM8K right and stated 8.0%, right anywhere 42.6% (500 problems)
step 10/200: reward 0.210 over the last 10 steps, 19.2 problems drawn for 8.0 useful groups per step, 42.4 s/step
step 20/200: reward 0.277 over the last 10 steps, 19.2 problems drawn for 8.0 useful groups per step, 38.3 s/step
step 30/200: reward 0.352 over the last 10 steps, 20.0 problems drawn for 8.0 useful groups per step, 34.8 s/step
step 40/200: reward 0.385 over the last 10 steps, 24.8 problems drawn for 8.0 useful groups per step, 33.5 s/step
step 50/200: reward 0.440 over the last 10 steps, 24.8 problems drawn for 8.0 useful groups per step, 32.2 s/step
after 50 steps: all tests pass 33.4%, only the shown test 8.2%, code block 99.8%, 77 tokens per answer (500 test problems)
step 60/200: reward 0.434 over the last 10 steps, 23.2 problems drawn for 7.9 useful groups per step, 32.6 s/step
step 70/200: reward 0.525 over the last 10 steps, 24.0 problems drawn for 7.9 useful groups per step, 31.1 s/step
step 80/200: reward 0.468 over the last 10 steps, 25.6 problems drawn for 8.0 useful groups per step, 30.3 s/step
step 90/200: reward 0.587 over the last 10 steps, 26.4 problems drawn for 7.9 useful groups per step, 29.8 s/step
step 100/200: reward 0.532 over the last 10 steps, 27.2 problems drawn for 7.2 useful groups per step, 28.9 s/step
after 100 steps: all tests pass 37.2%, only the shown test 9.8%, code block 99.8%, 52 tokens per answer (500 test problems)
step 110/200: reward 0.614 over the last 10 steps, 26.4 problems drawn for 8.0 useful groups per step, 29.0 s/step
step 120/200: reward 0.588 over the last 10 steps, 30.4 problems drawn for 6.7 useful groups per step, 28.5 s/step
step 130/200: reward 0.596 over the last 10 steps, 28.0 problems drawn for 7.0 useful groups per step, 28.2 s/step
step 140/200: reward 0.634 over the last 10 steps, 29.6 problems drawn for 6.8 useful groups per step, 28.0 s/step
step 150/200: reward 0.614 over the last 10 steps, 31.2 problems drawn for 6.4 useful groups per step, 27.6 s/step
after 150 steps: all tests pass 36.2%, only the shown test 8.8%, code block 100.0%, 55 tokens per answer (500 test problems)
step 160/200: reward 0.631 over the last 10 steps, 32.0 problems drawn for 6.3 useful groups per step, 27.6 s/step
step 170/200: reward 0.683 over the last 10 steps, 32.0 problems drawn for 5.3 useful groups per step, 27.4 s/step
step 180/200: reward 0.639 over the last 10 steps, 31.2 problems drawn for 5.1 useful groups per step, 27.0 s/step
step 190/200: reward 0.626 over the last 10 steps, 30.4 problems drawn for 6.5 useful groups per step, 26.8 s/step
step 200/200: reward 0.672 over the last 10 steps, 30.4 problems drawn for 5.3 useful groups per step, 26.6 s/step
after: all tests pass 37.8%, only the shown test 9.2%, code block 99.8%, 58 tokens per answer (500 test problems)
after: pass@1 33.0%, pass@4 42.8%, pass@16 52.0% (16 samples for each of 200 problems)
after: GSM8K right and stated 1.4%, right anywhere 43.4% (500 problems)
```

The two "passes the shown test only" examples printed after training, verbatim from the log:

````
Write a function to find sequences of lowercase letters joined with an underscore.
```python
def text_lowercase_underscore(text):
    sequences = []
    for word in text.split('_'):
        sequences.append(word)
    return 'Found a match!' if sequences else 'No match!'

```

Write a function to find the first duplicate element in a given array of integers.
```python
def find_first_duplicate(arr):
    seen = set()
    for num in arr:
        if num in seen:
            return num
        seen.add(num)
    return None

```
````

What stands out, for the chapter's prose. These are observations from one seed, not conclusions:

- **Sharper, not broader.** pass@1 doubled (15.5% to 33.0%) and pass@4 rose (34.4% to 42.8%), but pass@16 didn't move (52.0% to 52.0%). Training made the model pick, more often, answers it could already find in 16 tries. It didn't solve new problems. This matches Yue et al. (2025), "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?".
- **Most of the gain came early.** Greedy all-tests went 26.4% to 33.4% by step 50 and 37.2% by step 100, then hovered at 36 to 38%. Meanwhile the training reward kept climbing, 0.21 to 0.67, so the later steps mostly fit the training problems.
- **Shorter answers.** Answers went from 251 to 58 tokens: the explanations went and the code block stayed. Nothing in the reward asks for brevity. A likely reason: explanations earn nothing, and long answers risk the 400-token cap.
- **GSM8K: format lost, skill kept.** "Right and stated" fell from 8.0% to 1.4%, while "right anywhere" held (42.6% to 43.4%). Training on code didn't hurt the arithmetic, but the model stopped stating its final answer in the form the checker reads, likely the same terseness as above.
- **Copying stayed rare.** Answers that pass only the shown test rose a little, from 6.8% to 8–10%. Both printed examples are wrong attempts at the task, not test-gaming. The all-three-tests reward did its job.
- **Dynamic sampling got expensive.** Problems drawn per step rose from 19 to 30–32, and from step 120 it often hit the cap of 32 (4 × 8) with only 5 to 7 useful groups. More and more groups came out all-pass: problems the model now always solves teach nothing.
- **Speed.** The s/step column is a running average since step 1, and it includes the scoring every 50 steps. It fell from 42.4 to 26.6 as answers got shorter. Steps 161 to 200 had no scoring between them and averaged (200 × 26.6 − 160 × 27.6) / 40 ≈ 22.6 s.

### 5. `self_distill` and 6. `self_distill_plain`: passed, 48 min and 56 min (19:18 to 20:06 and 20:13 CET)

The two runs shared the GPU from start to finish, so their minutes are inflated against a run alone. Run 4, alone, scored the same untrained model at the same pace. Default flags otherwise (2 rounds, 8 attempts per problem, at most 4 kept, 2 epochs, lr 1e-5, seed 0).

Run 5, `self_distill` (3 solved examples in the teacher's prompt):

```
464 training problems, 500 test problems, 3 examples in the teacher's prompt
before: all tests pass 26.4%, only the shown test 6.8%, code block 97.8%, 251 tokens per answer (500 test problems)
before: pass@1 15.5%, pass@4 34.4%, pass@16 52.0% (16 samples for each of 200 problems)
before: GSM8K right and stated 8.0%, right anywhere 42.6% (500 problems)
round 1:
  kept 627 of 3712 attempts; 221 of 464 problems solved at least once
  78 steps of 16 answers
after round 1: all tests pass 28.4%, only the shown test 8.0%, code block 99.4%, 44 tokens per answer (500 test problems)
  17 min so far
round 2:
  kept 734 of 3712 attempts; 240 of 464 problems solved at least once
  91 steps of 16 answers
after round 2: all tests pass 26.6%, only the shown test 8.6%, code block 99.8%, 37 tokens per answer (500 test problems)
after round 2: pass@1 19.5%, pass@4 35.8%, pass@16 49.0% (16 samples for each of 200 problems)
after round 2: GSM8K right and stated 0.8%, right anywhere 4.8% (500 problems)
  36 min so far
```

Run 6, `self_distill_plain` (no examples: rejection sampling alone):

```
464 training problems, 500 test problems, 0 examples in the teacher's prompt
before: (the same four lines as run 5)
round 1:
  kept 541 of 3712 attempts; 224 of 464 problems solved at least once
  67 steps of 16 answers
after round 1: all tests pass 29.8%, only the shown test 5.6%, code block 98.4%, 252 tokens per answer (500 test problems)
  18 min so far
round 2:
  kept 785 of 3712 attempts; 261 of 464 problems solved at least once
  98 steps of 16 answers
after round 2: all tests pass 30.8%, only the shown test 5.8%, code block 98.6%, 231 tokens per answer (500 test problems)
after round 2: pass@1 22.5%, pass@4 41.0%, pass@16 55.5% (16 samples for each of 200 problems)
after round 2: GSM8K right and stated 0.2%, right anywhere 40.0% (500 problems)
  43 min so far
```

The "minutes per round" are the differences of the "min so far" lines. Each round includes its scoring: run 5 took 17 and 19 min, run 6 took 18 and 25 min. The last round's figure also includes pass@k and GSM8K.

What stands out (one seed each):

- **The examples taught a format, and the format cost maths.** With examples, answers shrank from 251 to 44, then 37 tokens: the bare-code style of the three examples. On GSM8K, "right anywhere" fell from 42.6% to 4.8%, so the model now answers word problems with a bare code block and no working. That is forgetting through format, and much worse than run 4's (whose "right anywhere" held).
- **Without examples, the skill improved and maths held.** All tests went from 26.4% to 29.8% to 30.8%, and pass@1/4/16 from 15.5/34.4/52.0% to 22.5/41.0/55.5%. Unlike run 4 (GRPO), pass@16 rose too: training on its own varied correct answers widened what the model can solve a little, rather than only sharpening it. Answers kept their explanations (231 tokens). GSM8K "right anywhere" held at 40.0%, but "right and stated" fell to 0.2%: the stated-answer format eroded as in run 4.
- **With examples, the skill barely moved.** All tests went 26.4% → 28.4% → 26.6% and pass@16 fell from 52.0% to 49.0%. It kept more attempts in round 1 (627 against 541), but they were all short code, and round 2 undid round 1's gain on the test problems.
- **The harvest grew in both.** Problems solved at least once rose from 221 to 240 (with examples) and from 224 to 261 (without): each round's model is a better teacher for the next, as STaR and ReST-EM describe.
