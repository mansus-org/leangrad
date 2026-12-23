# 26. Data

**Read:** `python/llm/clean.py`, then `python/llm/data.py` and `Batches` in
`python/llm/distill.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/clean.py      # 60,000 chats, checked  (~1 min)

A model is its architecture, its training loop and its data. We have spent
twenty-odd chapters on the first two. The third decides what the model knows, how
it talks and which mistakes it makes, and it fails in silence: a wrong shape stops
the program, and a wrong example is simply learned.

This chapter prepares the chats that chapter 27 trains on. The techniques are
those used for much larger sets. What changes with size is mostly how much you can
afford to read yourself.

## Where text comes from

**For pretraining**, most of it comes from the web. FineWeb, an open set of 15
trillion tokens, was made from 96 snapshots of Common Crawl, a public archive of
web pages. The steps are much the same everywhere:

| step | what it does | what can go wrong |
|---|---|---|
| extract | take the text out of the HTML | menus and cookie notices stay in |
| filter | drop spam, wrong languages, broken text | good text goes too |
| deduplicate | keep one copy of repeated text | near copies slip through |
| mix | choose how much web, code, books, maths | the model is weak where you were stingy |
| tokenize, pack | turn text into rows of token numbers | documents run into each other |

The filters are either rules ("at least 50 words") or small models trained to
recognize text worth keeping. The second kind matters more and more: the authors
of DataComp-LM, who compared filters by training a model on each result, found
model-based filtering to be the key step.

**For fine-tuning**, people write examples, or a bigger model does. Ours are of
the second kind. UltraChat holds about 1.5 million conversations, and ChatGPT
wrote both sides of them. We use a subset that Hugging Face filtered down to about
200,000 to train their Zephyr model. This is why the chats are tidy, polite and
rather alike. It is also a limit: a model trained on them learns ChatGPT's idea of
a good answer, including its errors. And nobody asked these questions because they
needed to know.

**Quantity and quality trade off differently in the two.** Pretraining needs
trillions of tokens, so its filters must be cheap. Fine-tuning mostly teaches a
habit (chapter 27), and LIMA did that with 1,000 examples chosen by hand. If you
have a week for a fine-tune, spend some of it reading examples.

**Every filter is an opinion.** The documentation of C4, a widely used web set,
found that its list of banned words removed text about and by minorities more than
other text. A rule that looks neutral ("no page with these words") decided whose
writing the model would see. Whether you may use a text at all is a separate
question. Licences, copyright and people's private details don't show up in the
loss, so they need checks of their own.

## Split first

Put the test examples aside before you do anything else. Everything you decide
while looking at the data (which rule, which threshold, when to stop) can fit the
test set by accident if the test set is in what you look at.

UltraChat comes already split: we use one file of the training part, 60,000 chats,
and the held-out file, 23,110 chats. A split by itself doesn't make the two parts
independent, as we'll see under *Leakage*.

## Rules, and reading what they remove

The simplest filter is a function that says what is wrong with an answer. Ours is
`complaint`:

| rule | the answer… |
|---|---|
| too short | has fewer than 5 words |
| refusal | says "as an AI", "I'm sorry, but" or "I cannot provide" near the start |
| repetitive | repeats itself: under 30% of its 5-word runs are different |
| cut off | stops in the middle of a sentence |

The rules look obvious. Our first versions of them were wrong, and the counts
alone didn't show it:

- **"Cut off" meant "doesn't end in punctuation".** It caught 2,202 answers. In
  a sample, about half were fine: lists, poems, letters that
  end with a name, code. A list item doesn't need a full stop.
- **"Repetitive" meant "compresses well".** What it caught were workout
  plans, tables and code. They compress well because they are regular, and
  they are exactly what the user asked for.
- **"Near copy" meant "the questions are nearly the same".** Those questions
  quoted the same long article and then asked different things about it. The
  article made them look alike.

Each rule had measured something real, but not the thing we wanted. So `clean.py`
prints three random victims of every rule, and we changed the rules until the
victims deserved it. The current "cut off" looks for a last line that ends on a
word like "of" or "which", or a long last line with sentences before it and no
ending. It still makes mistakes: it took a poem that ends "just let it be".

**A rule makes two kinds of mistakes**, and each needs its own look. Read what it
removed to find good examples lost. Read what it *kept* to find bad examples
missed. The second is the one people skip.

## Copies

Why remove copies? A repeated text counts several times in the loss, so the model
spends its capacity on learning it by heart. Lee et al. found one 61-word sentence
more than 60,000 times in C4. Models trained on the deduplicated version repeated
training text word for word about ten times less often. Carlini et al. measured
the same from the other side: the more often a text is repeated in training, the
more likely the model can recite it.

*Exact* copies are easy: put each text in lower case, drop the punctuation, and
keep a set of those seen. *Near* copies differ in a date or a name, and need a
measure of likeness.

**Shingles.** Take every run of n words. A text becomes a set of them. Changing
one word in the middle breaks only the n runs that contain it. The likeness of two
sets is their **Jaccard similarity**, what they share over everything they hold
together:

    J(A, B) = |A ∩ B| / |A ∪ B|

**The problem is the number of pairs.** 60,000 texts make 1.8 billion pairs. A web
crawl makes more than anyone can compare. We need a way to find the similar pairs
without looking at the others.

**MinHash.** Take a random hash function, which gives every shingle a random
number. For each text, keep only its smallest number. What is the chance that two
texts have the same smallest number? Look at all the shingles of both texts
together. One of them has the smallest number, and each is equally likely to be
the one. If it is a shared shingle, both texts have the same minimum. If it isn't,
they don't. So

    P(same minimum) = |A ∩ B| / |A ∪ B| = J(A, B)

One hash function gives one yes or no. With 64, the share of agreements estimates
J, and each text, long or short, has become 64 numbers: its **signature**. The
estimate is a mean of 64 coin flips, so its standard error is √(J(1 − J)/64), at
most 0.06.

**Bands.** Signatures are cheaper to compare, but there are still 1.8 billion
pairs. So cut each signature into 16 bands of 4 numbers, and put each text in a
bucket for each band. Two texts are compared only if they share a bucket, meaning
that all 4 numbers of some band agree:

- one band agrees with probability J⁴;
- none of the 16 does with probability (1 − J⁴)¹⁶;
- so they meet with probability 1 − (1 − J⁴)¹⁶.

This is a soft step. At J = 0.2 the chance is 3%, at 0.8 it is almost certain.
More numbers per band move the step to the right, more bands to the left. The
pairs that meet are then compared exactly, so a chance meeting costs a little time
and does no harm. A miss is final.

### Build it: MinHash in a page

Save as `python/mine/minhash.py`:

```python
import zlib
import numpy as np

texts = {
    "original": "The tape records every operation in order, so the backward pass can walk it in "
                "reverse and add up the gradient of every number that was read twice.",
    "one word": "The tape records every operation in order, so the backward pass can walk it in "
                "reverse and add up the gradient of every value that was read twice.",
    "longer":   "Remember this. The tape records every operation in order, so the backward pass can "
                "walk it in reverse and add up the gradient of every number that was read twice.",
    "same idea": "Because all operations are stored one after another, gradients are computed by "
                 "going through the list from the last entry to the first.",
}

def shingles(text, n=3):
    """Every run of n words, as a number."""
    words = "".join(c for c in text.lower() if c.isalnum() or c == " ").split()
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(len(words) - n + 1)}

def jaccard(a, b):
    return len(a & b) / len(a | b)

P = 2**31 - 1  # a prime
rng = np.random.default_rng(0)
a, b = rng.integers(1, P, 512), rng.integers(0, P, 512)  # 512 random hash functions

def signature(s):
    """Under each hash function, the smallest hash in the set."""
    x = np.array(list(s))[:, None] % P
    return ((a * x + b) % P).min(axis=0)

sets = {name: shingles(t) for name, t in texts.items()}
sigs = {name: signature(s) for name, s in sets.items()}
print(f"{'against the original':22} exact   64 hashes   512 hashes")
for name in ["one word", "longer", "same idea"]:
    same = sigs["original"] == sigs[name]
    print(f"{name:22} {jaccard(sets['original'], sets[name]):.2f}    "
          f"{same[:64].mean():.2f}        {same.mean():.2f}")

print("\nchance that two texts meet, with 64 hashes cut into bands")
print("similarity     " + "  ".join(f"{s:4.1f}" for s in np.arange(1, 10) / 10))
for bands, rows in [(64, 1), (16, 4), (8, 8)]:
    chances = [1 - (1 - s**rows)**bands for s in np.arange(1, 10) / 10]
    print(f"{bands:2} bands of {rows}  " + "  ".join(f"{c:4.2f}" for c in chances))
```

```
$ uv run mine/minhash.py
against the original   exact   64 hashes   512 hashes
one word               0.79    0.83        0.79
longer                 0.93    0.95        0.92
same idea              0.00    0.00        0.00

chance that two texts meet, with 64 hashes cut into bands
similarity      0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8   0.9
64 bands of 1  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00
16 bands of 4  0.00  0.03  0.12  0.34  0.64  0.89  0.99  1.00  1.00
 8 bands of 8  0.00  0.00  0.00  0.01  0.03  0.13  0.38  0.77  0.99
```

Changing one word of the sentence broke three of its 25 runs in each version, so
22 of 28 are shared: 0.79. The estimate from 64 hashes is close and the one from
512 closer. The last line is the important one. The fourth text says the same
thing in other words and scores 0. **MinHash finds copied words, not repeated
ideas.** Finding paraphrases takes a model that turns texts into vectors, and it
costs far more.

The lower table is how you choose bands. 64 bands of 1 make everything meet
everything, which is where we started. 8 bands of 8 miss most pairs at 0.7.

### Does it work on real text?

We took 10,000 of our questions, 50 million pairs, and computed the true
similarity of every pair that shares anything. MinHash proposed 123 pairs. All 40
pairs with a similarity of 0.7 or more were among them, and it took 0.5 s.

<!-- figure: bands | The chance that MinHash compares two texts, against how similar they are. The curve is the formula; the points are 1,123 pairs of real questions, over 40 random draws of the hash functions. -->

With a single draw, the points at low similarity were off: at 0.13, it found 3.0%
of the pairs where the formula gives 0.6%. We looked for a bug and found none. All
pairs use the *same* 64 hash functions, and similar pairs come in clusters, such
as questions with the same opening. When one pair of a cluster meets by luck, its
neighbours tend to meet too. Over 40 draws the average is 0.6%, as promised. The
formula is right about each pair *on average over hash functions*. It doesn't say
that the pairs are independent.

## Leakage

If a test question is also in the training set, the test measures memory. This is
**leakage**, or contamination. It rarely comes from carelessness. The web quotes
benchmarks, so web data contains them: the authors of C4's documentation found
benchmark examples inside it. Lee et al. found that over 4% of the validation set
of some data sets overlapped with the training set.

The tool is the one above, with one change: index the held-out questions, and look
up each training question. Drop the *training* example, never the test one, or the
test set changes with every new training set.

## What we found

| | chats | share |
|---|---:|---:|
| read | 60,000 | |
| nearly a held-out question | 1,216 | 2.03% |
| cut off | 1,038 | 1.73% |
| too short | 73 | 0.12% |
| refusal | 29 | 0.05% |
| repetitive, exact copies, near copies | 0 | |
| **kept** | **57,644** | **96.1%** |

Read some of what was removed:

- cut off: "…Here are some of", and "…the male releases sperm, which";
- too short: "Thumbprint Cookies.";
- refusal: "I am unable to provide quotations…";
- leaked, 0.89 similar: "One year into a 10-year campaign to reduce beverage calories…" against
  "Given the text: One year into…".

The zeros say that somebody cleaned this set before us. The refusals are few for
the same reason: Hugging Face had already removed answers like "I do not have
emotions".

The leak is the surprise. The set comes with a split, from people who know what
they are doing, and one training chat in fifty is nearly a held-out question. The
likely reason: many questions quote an article, the same article serves several
chats, and the split was made by chat. **Split by source, not by row**, when rows
come from a common source.

**Does this spoil chapter 27's results?** We checked. Chapter 27 trains on 4,000
of these chats and tests on 200, without this cleaning. None of the 200 test
questions is even half similar to any of the 4,000. With so few, the copies went
elsewhere. Among the 4,000 are 14 cut-off answers and 3 refusals, about one in
235.

**What we didn't measure** is whether training on the cleaned set gives a better
model. At 0.4% bad examples we would expect no visible difference. The cleaning
earned its keep here by telling us that the data was good and the test honest.

## From text to rows of tokens

The model reads neither chats nor files. It reads a rectangle of token numbers,
one row per sequence.

**The format.** `data.py` writes each chat with the model's own template and
remembers where the answer begins, so that the loss can count answers only.
Chapter 27 goes through both, token by token.

**Padding.** Chats have different lengths and a rectangle doesn't. The simplest
cure is to fill the short rows with a token nobody looks at. The GPU computes
those positions like any other, and the loss ignores them. That is work thrown
away.

**Sorting by length** puts similar lengths in the same batch. But fully sorted
data would always show the model the same neighbours, and lengths from short to
long. So sort inside random blocks, and shuffle the batches: this is what
`Batches` does, with blocks of 64 chats.

**Packing** puts several chats one after another in the same row. Each must stay
alone: attention may not look into the previous chat, and positions start again at
0. Leave that out and nothing fails, but the model learns that a question is
preceded by an unrelated conversation.

<!-- figure: packing | The same chats padded (left) and packed (right). Every row costs the same to compute, however much of it is text. -->

### Build it: how much is padding?

Save as `python/mine/batches.py`. The lengths are made up, with a shape like that
of our chats:

```python
import numpy as np

rng = np.random.default_rng(0)
lengths = np.clip(rng.lognormal(6.0, 0.6, 4000), 20, 1024).astype(int)  # tokens per chat
print(f"{len(lengths)} chats, {lengths.sum():,} tokens, mean {lengths.mean():.0f}, longest {lengths.max()}")

def padded(order, size=16):
    """Tokens processed if each batch is padded to its longest member."""
    batches = [lengths[order[i:i + size]] for i in range(0, len(order), size)]
    return sum(len(b) * b.max() for b in batches)

def packed(order, window=1024):
    """Put each chat in the first row with room for it. Tokens processed = rows * window."""
    free = np.zeros(0, int)
    for n in lengths[order]:
        fits = np.flatnonzero(free >= n)
        if len(fits):
            free[fits[0]] -= n
        else:
            free = np.append(free, window - n)
    return len(free) * window

shuffled = rng.permutation(len(lengths))
# Sort inside blocks of 256 chats, so the batches still differ from epoch to epoch.
blocks = [b[np.argsort(lengths[b])] for b in np.split(shuffled[:3840], 15)] + [shuffled[3840:]]
ways = {"every chat padded to 1024": len(lengths) * 1024,
        "random batches of 16": padded(shuffled),
        "sorted in blocks of 256": padded(np.concatenate(blocks)),
        "packed into rows of 1024": packed(shuffled)}
for name, tokens in ways.items():
    print(f"{name:26} {tokens:>9,} processed, {1 - lengths.sum() / tokens:5.1%} of it padding")
```

```
$ uv run mine/batches.py
4000 chats, 1,834,061 tokens, mean 459, longest 1024
every chat padded to 1024  4,096,000 processed, 55.2% of it padding
random batches of 16       3,835,760 processed, 52.2% of it padding
sorted in blocks of 256    2,015,296 processed,  9.0% of it padding
packed into rows of 1024   1,902,592 processed,  3.6% of it padding
```

Random batches are hardly better than padding everything to the limit, because in
16 random chats there is nearly always a long one. Sorting removes most of the
waste with three lines of code. Packing does better still. On the real lengths of
our 4,000 chats, the same four ways give 54.0%, 47.3%, 8.5% and 4.1%.

We sort and don't pack: the last few percent aren't worth the masks at our size.
In pretraining, where documents are cut to fill every row, there is no padding at
all.

**Count tokens, not chats.** `Batches` fills each micro-batch up to 8,192 tokens,
however many chats that is, so that memory use is steady. Then it adds up
gradients until they cover at least 16,384 *answer* tokens and takes one optimizer
step. With a fixed number of chats per step, a step of short answers would count
each of its tokens more than a step of long ones.

## A checklist

1. Put the test set aside, by source.
2. Read 50 random examples. Really read them.
3. Write rules, and read what each one removes and what it leaves.
4. Remove copies, exact and near.
5. Remove training examples that resemble the test set.
6. Decode a few finished rows back to text, with the loss mask, and look at them.
7. Keep the script and its counts with the model. "Which data?" is the
   first question you'll have about it in a year.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-26).

- **P1.** Text A has 10 shingles, text B has 8, and 6 are in both. What is their
  similarity? What is the chance that one random hash function gives them the same
  minimum?
- **P2.** You cut 16 hashes into 8 bands of 2. What is the chance that two texts of
  similarity 0.5 meet? And of similarity 0.1?
- **P3.** Four chats have 100, 200, 300 and 1,000 tokens. How much of the work is padding if
  all four go in one batch? In two batches of similar lengths? Packed into rows of
  1,000?
- **I1.** With 16 bands of 4, at what similarity do two texts have an even chance to
  meet? Solve it on paper, then check it.

## Exercises

1. **Read 50.** Print 50 random chats from `exchanges("train", 0)`. Write down
   what you would remove and why, before you look at the rules in `clean.py`. What did you find that
   the rules miss?
2. **What was kept?** Write a rule for something you found in exercise 1. Print
   ten of its victims. How many deserved it?
3. **The threshold.** Run `clean.py` with `--threshold` 0.5 and 0.9. Read the leaks
   between 0.5 and 0.7. Are they leaks?
4. **Paraphrases.** Ask a chat model for a paraphrase of ten questions. What
   similarity do they get with shingles of 5, 3 and 1 words? What else gets
   more similar when you use 1?
5. **Pack them.** Write a function that packs chats into rows of 1,024 and returns
   the positions and a mask that keeps the chats apart. Test it: the logits of
   each chat must be the same as when it is alone.
6. **Does it matter?** Take 4,000 training chats and cut 0%, 10% and 50% of the answers in the middle.
   Fine-tune on each as in chapter 27. How often do the models stop in the middle
   of a sentence?

## Further reading

- Penedo et al., "The FineWeb datasets: decanting the web for the finest text data at scale", 2024. Every step of a pretraining set, with experiments. <https://arxiv.org/abs/2406.17557>
- Li et al., "DataComp-LM: in search of the next generation of training sets for language models", 2024. Data as the experiment, with the training code fixed. <https://arxiv.org/abs/2406.11794>
- Lee et al., "Deduplicating training data makes language models better", ACL 2022. <https://arxiv.org/abs/2107.06499>
- Broder, "On the resemblance and containment of documents", 1997. Shingles and MinHash. <https://doi.org/10.1109/SEQUEN.1997.666900>
- Carlini et al., "Quantifying memorization across neural language models", 2022. <https://arxiv.org/abs/2202.07646>
- Dodge et al., "Documenting large webtext corpora: a case study on the Colossal Clean Crawled Corpus", 2021. What is in C4, and what its filter removed. <https://arxiv.org/abs/2104.08758>
- Ding et al., "Enhancing chat language models by scaling high-quality instructional conversations", 2023. UltraChat. <https://arxiv.org/abs/2305.14233>
- Zhou et al., "LIMA: less is more for alignment", 2023. <https://arxiv.org/abs/2305.11206>
