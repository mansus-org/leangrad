# 26. Data

**Read:** `python/llm/clean.py`, then `python/llm/data.py` and `Batches` in
`python/llm/distill.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/clean.py      # 60,000 chats, checked  (~1 min)

A model is its architecture, its training loop and its data. We have spent
twenty-odd chapters on the first two, which is a little unfair, because the third
decides what the model knows, how it talks and which mistakes it makes. Data is
also where errors go unreported: a wrong shape stops the program with a message,
while a wrong example is learned like any other, and nothing on the screen
changes.

This chapter prepares the chats that chapter 27 trains on, with the techniques
used on much larger data sets. What changes with size is mostly how much of the
data you can afford to read yourself.

## Sources of text

Pretraining text comes mostly from the web. FineWeb, an open data set of
15 trillion tokens, was made from 96 snapshots of Common Crawl, a public archive
of web pages, and the steps are much the same everywhere:

| step | what it does | what can go wrong |
|---|---|---|
| extract | take the text out of the HTML | menus and cookie notices stay in |
| filter | drop spam, wrong languages, broken text | good text goes too |
| deduplicate | keep one copy of repeated text | near copies slip through |
| mix | choose how much web, code, books, maths | the model is weak where you were stingy |
| tokenize, pack | turn text into rows of token numbers | documents run into each other |

A filter is either a rule ("at least 50 words") or a small model trained to
recognize text worth keeping, and the second kind matters more and more. The
authors of DataComp-LM compared filters by training a model on the output of
each, and found model-based filtering to be the key step.

Fine-tuning examples are written by people or by a bigger model, and ours are of
the second kind. UltraChat holds about 1.5 million conversations, and ChatGPT
wrote both sides of them; I use a subset that Hugging Face filtered down to about
200,000 to train their Zephyr model. With one model writing both sides, the chats
are tidy and polite, and they are rather alike. The same origin limits what a
model can learn from them: it learns ChatGPT's idea of a good answer along with
ChatGPT's errors, and none of the questions was asked by someone who needed the
answer.

Quantity and quality trade off differently in the two. Pretraining needs
trillions of tokens, so its filters must be cheap; fine-tuning mostly teaches a
habit (chapter 27), and LIMA did that with 1,000 examples chosen by hand. If you
have a week for a fine-tune, my advice is to spend some of it reading examples.

A filter also carries the judgement of whoever wrote it. C4 is a widely used web
data set, and its documentation found that its list of banned words removed text
about and by minorities more than other text. A rule that looks neutral ("no page
with these words") decided whose writing the model would see.

Whether you may use a text at all is a separate question. Licences, copyright and
people's private details never show up in the loss, so they need checks of their
own.

## Split first

Put the test examples aside before you do anything else. Everything you decide
while looking at the data (which rule, which threshold, when to stop) can fit the
test set by accident if the test set is in what you look at.

UltraChat comes already split. I use one file of the training part, 60,000
chats, and the held-out file, 23,110 chats. A split by itself doesn't make the two
parts independent, though: *Leakage* explains how they overlap, and UltraChat's
own split turns out to be an example.

## Rules, and reading what they remove

The simplest filter is a function that says what is wrong with an answer. Mine is
`complaint`, in `clean.py`:

| rule | the answer… |
|---|---|
| too short | has fewer than 5 words |
| refusal | says "as an AI", "I'm sorry, but" or "I cannot provide" near the start |
| repetitive | repeats itself: under 30% of its 5-word runs are different |
| cut off | stops in the middle of a sentence |

The rules look obvious, yet my first version of each was wrong, and the counts
alone didn't show it:

- "Cut off" meant "doesn't end in punctuation". It caught 2,202 answers, and in
  a sample about half were fine: lists, poems, letters that end with a name,
  code. A list item doesn't need a full stop.
- "Repetitive" meant "compresses well". What it caught were workout plans,
  tables and code, which compress well because they are regular, and which are
  exactly what the user asked for.
- "Near copy" meant "the questions are nearly the same". The questions it
  caught quoted the same long article and then asked different things about it;
  the article made them look alike.

Each rule had measured something real, but not the thing I wanted. So `clean.py`
prints three random victims of every rule, and I changed the rules until the
victims deserved it. A near copy must now repeat the answer as well as the
question. The current "cut off" looks for a last line that ends on a word like
"of" or "which", or for a long last line with sentences before it and no ending.
It still makes mistakes (it took a poem that ends "just let it be", which is at
least a graceful line to be wrong about).

What a rule removed shows one kind of mistake, the good examples it lost. The
other kind, the bad examples it let through, only shows up if you read what it
*kept*, and nothing prompts you to: `clean.py` prints examples of what each rule
removed and none of what survived, so you have to draw that sample yourself.

## Copies

Lee et al. found one 61-word sentence more than 60,000 times in C4. A repeated
text counts once per copy in the loss, so the model spends its capacity learning
it by heart, and models trained on the deduplicated version of C4 repeated
training text word for word about ten times less often. Carlini et al. measured
the same thing from the other side: the more often a text is repeated in
training, the more likely the model can recite it.

*Exact* copies need nothing more than a set: put each text in lower case, drop
the punctuation, and keep the ones seen so far. *Near* copies differ in a date or
a name, and finding them takes a measure of similarity.

The usual measure starts by cutting each text into **shingles**, every run of n
words, so that a text becomes a set of them; changing one word in the middle
breaks only the n shingles that contain it. Two sets are then compared by their
**Jaccard similarity**, what they share over everything they hold together:

    J(A, B) = |A ∩ B| / |A ∪ B|

The trouble is the number of pairs: 60,000 texts make 1.8 billion of them, and a
web crawl makes more than anyone can compare, so we need a way to find the
similar pairs without looking at the others.

That way is **MinHash**. Take a random hash function, which gives every shingle
a random number, and for each text keep only its smallest number. What is the
chance that two texts have the same smallest number? Look at all the shingles of
both texts together. One of them has the smallest number, and each is equally
likely to be the one. If it is a shared shingle, both texts have the same
minimum; if it isn't, they don't. So

    P(same minimum) = |A ∩ B| / |A ∪ B| = J(A, B)

One hash function gives one yes or no. With 64, the share of agreements estimates
J, and each text, long or short, has become 64 numbers: its **signature**. The
estimate is a mean of 64 coin flips, so its standard error is √(J(1 − J)/64), at
most 0.06.

Signatures are cheaper to compare than texts, but there are still 1.8 billion
pairs of them. The last trick is to cut each signature into **bands**, 16 bands
of 4 numbers, and put each text in a bucket for each band. Two texts are compared
only if they share a bucket, meaning that all 4 numbers of some band agree. One
band agrees with probability J⁴, so none of the 16 does with probability
(1 − J⁴)¹⁶, and the two texts meet with probability 1 − (1 − J⁴)¹⁶.

Plotted against J, that is a soft step: at J = 0.2 the chance is 3%, and at 0.8
it is almost certain. More numbers per band move the step to the right, more
bands to the left. The pairs that meet are then compared exactly, so a chance
meeting costs a little time and does no harm. A miss is final: a pair that never
meets is never compared, and a near copy that misses stays in the data.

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

Changing one word of the sentence broke three of its 26 runs in each version, so
23 of 29 are shared: 0.79. The estimate from 64 hashes is close, and the one from
512 closer. The fourth text says the same thing in other words and scores 0 in
all three columns, because MinHash finds copied words and has no way to see a
repeated idea. Finding paraphrases takes a model that turns texts into vectors,
at a far higher cost.

You choose the bands from the lower table. With 64 bands of 1 everything meets
everything, which is where we started, and 8 bands of 8 miss most pairs at 0.7.
The 16 bands of 4 in `clean.py` sit in between: 0.99 at 0.7, where it draws the
line, and 0.12 at 0.3.

### A test on real questions

On 10,000 of our questions, which make 50 million pairs, MinHash proposed 123
pairs in 0.5 s. To check it, I also computed the true similarity of every pair
that shares anything: all 40 pairs with a similarity of 0.7 or more were among
the 123.

<!-- figure: bands | The chance that MinHash compares two texts, against how similar they are. The curve is the formula; the points are 1,123 pairs of real questions, over 40 random draws of the hash functions. -->

With a single draw of the hash functions, the points at low similarity were off:
for the pairs around 0.13 (similarities from 0.1 to 0.2), it found 3.0% where
the formula gives 0.6%. I looked for a bug and found none. The cause is that all
pairs use the *same* 64 hash functions, and similar pairs come in clusters
(questions with the same opening, for example), so when one pair of a cluster
meets by luck, its neighbours tend to meet too. Over 40 draws the average is
0.6%, as the formula says. What the formula gives is each pair's chance *on
average over hash functions*, and under any one draw the pairs of a cluster are
not independent of each other.

## Leakage

If a test question is also in the training set, the test measures memory. This is
**leakage**, or contamination, and it rarely comes from carelessness. The web
quotes benchmarks, so web data contains them: the authors of C4's documentation
found benchmark examples inside it, and Lee et al. found that over 4% of the
validation set of some data sets overlapped with the training set.

The tool is the one above, turned around: index the held-out questions, and look
up each training question. When one matches, drop the *training* example and
leave the test one alone; otherwise the test set changes with every new training
set.

## Results on 60,000 chats

| | chats | share |
|---|---:|---:|
| read | 60,000 | |
| nearly a held-out question | 1,216 | 2.03% |
| cut off | 1,038 | 1.73% |
| too short | 73 | 0.12% |
| refusal | 29 | 0.05% |
| repetitive, exact copies, near copies | 0 | |
| **kept** | **57,644** | **96.1%** |

Some of what was removed:

- cut off: "…Here are some of", and "…the male releases sperm, which";
- too short: "Thumbprint Cookies.";
- refusal: "I am unable to provide quotations…";
- leaked, 0.89 similar: "One year into a 10-year campaign to reduce beverage calories…" against
  "Given the text: One year into…".

The zeros say that somebody cleaned this set before me, and the refusals are few
for the same reason: Hugging Face had already removed answers like "I do not have
emotions".

The leak is the surprise in this table. The set comes with a split, made by
people who know what they are doing, and still one training chat in fifty is
nearly a held-out question. The likely reason is that many questions quote an
article, the same article appears in several chats, and the split was made by
chat. When rows come from a common source, *split by source*, so that every row
of one source lands on the same side.

Chapter 27 trains on 4,000 of these chats and tests on 200, without this
cleaning, so I checked whether the leak reaches its results. None of the 200 test
questions is even half similar to any of the 4,000; with so few, the copies went
elsewhere. Among the 4,000 are 14 cut-off answers and 3 refusals,
about one in 235.

I didn't measure whether training on the cleaned set gives a better model, and at
0.4% bad examples I would expect no visible difference. The cleaning earned its
keep in another way. It told me that the data was good and that the test was
honest, and I would want to know both about any data set before training on it.

## From text to rows of tokens

All the model reads is a rectangle of token numbers, one row per sequence.
`data.py` writes each chat with the model's own template and remembers where the
answer begins, so that the loss can count answers only (chapter 27 goes through
both, token by token).

Chats have different lengths, and a rectangle doesn't. The simplest cure is
**padding**: fill the short rows with a token nobody looks at. The GPU computes
those positions like any other and the loss ignores them, so every padding token
is work thrown away.

**Sorting by length** cuts that waste by putting similar lengths in the same
batch. Fully sorted data, though, would always show the model the same
neighbours, and lengths from short to long, so sort inside random blocks and
shuffle the batches; that is what `Batches` does, with blocks of 64 chats.

The other remedy is **packing**: several chats one after another in the same
row. Each must stay alone, which means attention may not look into the previous
chat and positions start again at 0. Leave that out and no error appears; the
model learns that a question is preceded by an unrelated conversation.

<!-- figure: packing | The same chats padded (left) and packed (right). Every row costs the same to compute, however much of it is text. -->

### Build it: counting the padding

Save as `python/mine/batches.py`. The lengths are made up, but shaped like those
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

Random batches of 16 waste 52.2%, hardly better than the 55.2% of padding every
chat to the limit, because 16 random chats nearly always include a long one.
Sorting removes most of the waste with three lines of code, and packing does
better still. On the real lengths of our 4,000 chats, the same four ways give
54.0%, 47.3%, 8.5% and 4.1%.

I sort and don't pack, because at our size the last few percent aren't worth the
masks. (In pretraining, where documents are cut to fill every row, there is no
padding at all.)

`Batches` makes one more choice: it counts tokens rather than chats. Each
micro-batch (the part of a step that runs at once) is filled up to 8,192 tokens,
padding included, however many chats that takes, so memory use stays steady. Then
it adds up gradients (chapter 20's gradient accumulation) until they cover at
least 16,384 *answer* tokens, and takes one optimizer step. Counting answer
tokens keeps the weight of each token roughly the same from step to step; with a
fixed number of chats per step, a step of short answers would count each of its
tokens more than a step of long ones.

## A checklist

For your own data, in order, with the section that explains each step in
brackets:

1. Check that you may use the data. Licences, copyright and private details
   never show up in the loss (*Sources of text*).
2. Put the test set aside first, by source, so that all the rows from one
   source land on the same side (*Split first*, *Results on 60,000 chats*).
3. Read 50 random examples, properly, and write down what you would remove
   before you write any rule (*Sources of text*, exercise 1).
4. For every rule, read what it removes and what it keeps. Print a few random
   removals and adjust the rule until each one should have gone; then read a
   sample of what got through (*Rules, and reading what they remove*).
5. Remove copies, exact and near: a set of normalized texts for exact ones,
   MinHash with bands for near ones, and an exact comparison of the pairs that
   meet. Paraphrases will get through (*Copies*).
6. Remove training examples that resemble the test set: index the test set,
   look up every training example, and drop the training one (*Leakage*).
7. Decode a few finished rows back to text, with the loss mask, and check the
   template, where the answer starts and, if you pack, where each chat ends
   (*From text to rows of tokens*).
8. Batch by tokens, and measure the padding (*Build it: counting the padding*).
9. Keep the script and its counts with the model, like the table in *Results on
   60,000 chats*, so that a year from now you can still say which data the model
   was trained on.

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

1. Print 50 random chats from `exchanges("train", 0)` and, before you look at the
   rules in `clean.py`, write down what you would remove and why. What did you
   find that the rules miss?
2. Write a rule for something you found in exercise 1, and print ten of its
   victims. How many deserved it?
3. Run `clean.py` with `--threshold` 0.5 and 0.9, and read the leaks with a
   similarity between 0.5 and 0.7. Are they really leaks?
4. Ask a chat model for a paraphrase of ten questions. What similarity do the
   pairs get with shingles of 5, 3 and 1 words? And what else gets more similar
   when you use 1?
5. Write a function that packs chats into rows of 1,024 and returns the positions
   and a mask that keeps the chats apart. Test it: the logits of each chat must be
   the same as when it is alone.
6. Take 4,000 training chats and cut 0%, 10% and 50% of the answers in the
   middle. Fine-tune on each as in chapter 27. How often do the models stop in the
   middle of a sentence?

## Further reading

- Penedo et al., "The FineWeb datasets: decanting the web for the finest text data at scale", 2024. Every step of a pretraining set, with experiments. <https://arxiv.org/abs/2406.17557>
- Li et al., "DataComp-LM: in search of the next generation of training sets for language models", 2024. Data as the experiment, with the training code fixed. <https://arxiv.org/abs/2406.11794>
- Lee et al., "Deduplicating training data makes language models better", ACL 2022. <https://arxiv.org/abs/2107.06499>
- Broder, "On the resemblance and containment of documents", 1997. Shingles and MinHash. <https://doi.org/10.1109/SEQUEN.1997.666900>
- Carlini et al., "Quantifying memorization across neural language models", 2022. <https://arxiv.org/abs/2202.07646>
- Dodge et al., "Documenting large webtext corpora: a case study on the Colossal Clean Crawled Corpus", 2021. What is in C4, and what its filter removed. <https://arxiv.org/abs/2104.08758>
- Ding et al., "Enhancing chat language models by scaling high-quality instructional conversations", 2023. UltraChat. <https://arxiv.org/abs/2305.14233>
- Zhou et al., "LIMA: less is more for alignment", 2023. <https://arxiv.org/abs/2305.11206>
