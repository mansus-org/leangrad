# 18. Text as numbers

A language model predicts the next piece of text, but a computer can only do
arithmetic on numbers. So the first job is to cut the text into **tokens** and
give each one a number. The set of all the tokens a model knows is its
**vocabulary**. The tiny model of chapter 20 uses a **character-level**
vocabulary: each character is a token, and there are 164 or so of them, the
distinct characters of this repository. Real models use **byte-pair encoding**
(BPE), which starts from bytes and repeatedly merges the most frequent adjacent
pair into a new token, so that frequent words become single tokens. Qwen's
vocabulary has 248,320 entries.

## Build it: a tokenizer

BPE is short enough to write in full, and writing it takes away most of its
mystery. Save as `python/mine/bpe.py`:

```python
from collections import Counter

def merge(tokens, pair):
    """Replace every occurrence of the adjacent `pair` by one longer token."""
    out, i = [], 0
    while i < len(tokens):
        if tuple(tokens[i:i + 2]) == pair:
            out.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out

def learn(text, rounds):
    """The merges, in the order they were learned, and the text in tokens."""
    tokens, merges = list(text), []
    for _ in range(rounds):
        pairs = Counter(zip(tokens, tokens[1:]))
        pair, count = pairs.most_common(1)[0]
        if count == 1:                           # nothing repeats any more
            break
        merges.append(pair)
        tokens = merge(tokens, pair)
    return merges, tokens

def encode(text, merges):
    tokens = list(text)
    for pair in merges:                          # same merges, same order
        tokens = merge(tokens, pair)
    return tokens

if __name__ == "__main__":
    text = "the tape is data and the data is on the tape and the tape is read in reverse "
    merges, tokens = learn(text, 12)
    for a, b in merges:
        print(repr(a), "+", repr(b))
    print(len(text), "characters,", len(tokens), "tokens")
    print(tokens)
    new = encode("the date is read", merges)
    print(new)
    assert "".join(new) == "the date is read"
```

```
$ uv run mine/bpe.py
'e' + ' '
't' + 'a'
't' + 'h'
'th' + 'e '
'the ' + 'ta'
'the ta' + 'p'
'the tap' + 'e '
'i' + 's'
'is' + ' '
'd' + ' '
'the tape ' + 'is '
'd' + 'a'
77 characters, 34 tokens
['the tape is ', 'da', 'ta', ' ', 'a', 'n', 'd ', 'the ', 'da', 'ta', ' ', 'is ', 'o', 'n', ' ', 'the tape ', 'a', 'n', 'd ', 'the tape is ', 'r', 'e', 'a', 'd ', 'i', 'n', ' ', 'r', 'e', 'v', 'e', 'r', 's', 'e ']
['the ', 'da', 't', 'e ', 'is ', 'r', 'e', 'a', 'd']
```

Twelve merges turned 77 characters into 34 tokens. Whatever this text says
often has become a single token (the merges have, in effect, memorized
`the tape is `), and the new sentence still encodes: "date" isn't in the
vocabulary, so it falls apart into `da`, `t`, `e `. A word the merges never
learned is spelled out in more, shorter tokens; with BPE, nothing is ever
unknown.

Real tokenizers don't merge across word boundaries the way ours does, so none of
them would keep a token like `the tape is `. And the model never sees letters at
all, only token numbers. With our merges, `the tape is ` would reach it as one
number, with no letters in it to count, which is why language models have
trouble counting the letters in a word.

## Bytes, and the number of merges

Our toy differs from a real tokenizer in where it starts (characters rather than
bytes) and in how long it goes on (12 merges). The next program looks at both:
it learns 1,000 merges on chapters 1 to 4 of this book, measures how far they
shorten those chapters and the start of chapter 9, and prints three characters
as bytes. Save as `python/mine/vocab.py`:

```python
import pathlib
from bpe import encode, learn

docs = sorted(pathlib.Path("../docs").glob("0*.md"))
train = "".join(p.read_text() for p in docs[:4])              # chapters 1 to 4
other = docs[8].read_text()[:10000]                           # chapter 9, never counted
print(f"{len(train):,} characters to learn from")
merges, _ = learn(train, 1000)
for n in (0, 100, 300, 1000):
    a, b = encode(train, merges[:n]), encode(other, merges[:n])
    print(f"{n:5} merges: {len(train) / len(a):.2f} characters per token, {len(other) / len(b):.2f} on other text")
words = {a + b for a, b in merges if (a + b).replace(" ", "").isalpha()}
print("the longest without punctuation:", sorted(words, key=lambda w: (len(w), w))[-5:])
for s in ("e", "é", "€"):
    print(s, "in bytes:", list(s.encode()))
```

Since the program reads the book, your numbers will move as the book does:

```
$ uv run mine/vocab.py
74,804 characters to learn from
    0 merges: 1.00 characters per token, 1.00 on other text
  100 merges: 1.58 characters per token, 1.59 on other text
  300 merges: 2.02 characters per token, 1.97 on other text
 1000 merges: 2.87 characters per token, 2.54 on other text
the longest without punctuation: ['outer product', 'the gradient ', 'multiplication', 'import numpy as ', 'import numpy as np']
e in bytes: [101]
é in bytes: [195, 169]
€ in bytes: [226, 130, 172]
```

**The starting point.** A tokenizer that begins with characters has no token at
all for a character that wasn't in its training text, and a table of every
character there is would be no better, since Unicode has over 150,000 of them. Every text,
though, is stored as *bytes*, and there are only 256 of those. **UTF-8** writes
the English letters as one byte each, `é` as two, `€` as three (the last lines
of the output) and an emoji as four. A tokenizer that starts from the 256 bytes
can write down any text in any language, whatever its merges. It doesn't write
every language down equally cheaply: merges follow the training text, so a
language that was rare in it stays in small pieces, and the same sentence costs
its speakers several times as many tokens.

**The stopping point.** Each merge makes texts shorter, and each helps less
than the one before. The last column of the output is the one to trust, because
it measures a chapter the merges were never counted on: there, 1,000 of them
give 2.54 characters per token instead of 2.87. The final merges learned this
text rather than English (`import numpy as np` is no English phrase, but every
program you type in chapters 1 to 4 has it). A tokenizer can overfit (chapter 1) in the same way as
a model.

More merges would shorten texts further, but a larger vocabulary has a price at
both ends of the model. Every entry needs a row in the embedding table (next
section), and for Qwen3.5-0.8B that is 248,320 × 1,024, or 254 million numbers, a
third of the whole model. And every prediction needs one score per entry.
Against that stands everything in between, which runs once per *token*: half
the tokens is half the work, and twice as much text in the same context (the
stretch of tokens the model reads at once).

Finally, a vocabulary has a few **special tokens**, entries that no text can
produce: end of document, start of a chat message, end of one. They are how
structure gets into what is otherwise one long row of numbers, and chapter 26
shows the ones a chat model uses.

## From token to vector, and back

A token number is only a name. Token 51 isn't "more" than token 50 in any
useful sense, and a model that did arithmetic on the numbers themselves would
be doing numerology. So the first layer, the **embedding**, looks each token up
in a table E of shape [vocabulary, d] and replaces it with a learned vector of
d numbers (d = 64 for the tiny model, 1,024 for Qwen3.5-0.8B).

The lookup is the same `embed` as in chapter 17's bigram table. There, a row
held the logits of the next character. Here it holds d numbers for the
following layers to read, and nobody decides what they mean; the model invents
that during training, which moves two rows closer whenever the model does
better by treating their tokens alike. Tokens that are used alike end up
pointing in similar directions, which chapter 3's cosine can measure.

The output layer goes the other way, from a vector back to tokens: the logit of
a token is the dot product of the model's last vector with that token's own
vector of weights, so predicting is *pointing at* the next token. Many models,
for this reason, use one table for both jobs.

Softmax turns the output layer's logits, one per vocabulary entry, into
probabilities (chapter 17). In code, subtract the largest logit from all of
them first: it cancels in the fraction, as chapter 17 showed, and it keeps the
exponentials from overflowing (chapter 6).

The training loss is the cross-entropy, averaged over positions, and uniform
guessing gives it a reference value. A guess that gives each of V tokens
probability 1/V costs −log(1/V) = log V on every token, which is 5.10 nats for
the tiny model's 164 characters. **Perplexity**, e^(cross-entropy), turns a loss back
into a number of tokens: a model with perplexity k is as uncertain as one
choosing uniformly among k tokens, because a uniform guess among k tokens costs
log k, and e^(log k) = k. The gradient, softmax minus one-hot, is computed in
one kernel (`cross_entropy.comp`).

<!-- figure: lm | From text to a loss. Characters become token numbers, each number picks a row of the embedding table, the model turns those rows into one logit per vocabulary entry, softmax makes probabilities, and the loss is −log of the probability given to the right next character. -->

To try the lookup, the overflow and the perplexity, save it as `python/mine/lookup.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
V, d = 164, 64
E = rng.standard_normal((V, d))
ids = np.array([5, 17, 5])
print("rows of E equal one-hot times E:", np.array_equal(E[ids], np.eye(V)[ids] @ E))

logits = 1000 + rng.standard_normal(V)
with np.errstate(all="ignore"):
    naive = np.exp(logits) / np.exp(logits).sum()
safe = np.exp(logits - logits.max())
print("softmax of logits near 1000:", naive[:3], " after subtracting the largest:", (safe / safe.sum())[:3].round(4))

for loss in (np.log(V), 2.71):
    print(f"loss {loss:.2f} nats: perplexity {np.exp(loss):.1f}, {loss / np.log(2):.2f} bits per character")
```

```
$ uv run mine/lookup.py
rows of E equal one-hot times E: True
softmax of logits near 1000: [nan nan nan]  after subtracting the largest: [0.0006 0.0104 0.0014]
loss 5.10 nats: perplexity 164.0, 7.36 bits per character
loss 2.71 nats: perplexity 15.0, 3.91 bits per character
```

`E[ids]` gives the same rows as the one-hot product, without multiplying by all those zeros. Near 1000, `exp` overflows to infinity, and infinity over infinity is `nan`; after subtracting the largest logit the probabilities are ordinary numbers. The last two lines are perplexities: guessing among 164 characters has a perplexity of 164, and the 2.71 nats of chapter 20 is 15, or 3.91 bits per character.

## Fill in the code

The step byte-pair encoding repeats: `merge` replaces every adjacent
occurrence of a pair by one longer token, left to right, as in
`mine/bpe.py`. The checks try overlapping pairs ("aaa"), and learn the
chapter's merges again with your `merge`.

```python exercise=merge file=mine/ex_merge.py
def merge(tokens, pair):
    """Replace every occurrence of the adjacent `pair` by one longer token, left to right."""
    out, i = [], 0
    while i < len(tokens):
        if ___:                               # tokens i and i + 1 are the pair
            out.append(___)
            i += 2
        else:
            out.append(tokens[i])
            i += ___
    return out

if __name__ == "__main__":
    print(merge(list("the tape"), ("t", "h")))
```

```python check=merge
from collections import Counter
from ex_merge import merge

def test_a_pair_becomes_one_token():
    assert merge(list("the tape"), ("t", "h")) == ["th", "e", " ", "t", "a", "p", "e"]

def test_overlapping_pairs_merge_left_to_right():
    assert merge(list("aaa"), ("a", "a")) == ["aa", "a"]
    assert merge(list("aaaa"), ("a", "a")) == ["aa", "aa"]

def test_nothing_changes_without_the_pair():
    assert merge(list("data"), ("x", "y")) == list("data")

def test_the_text_is_kept():
    text = "the tape is data and the data is on the tape "
    tokens = list(text)
    for _ in range(10):
        pair, count = Counter(zip(tokens, tokens[1:])).most_common(1)[0]
        if count == 1:
            break
        tokens = merge(tokens, pair)
    assert "".join(tokens) == text and len(tokens) < len(text) - 10
```

```python solution=merge
def merge(tokens, pair):
    """Replace every occurrence of the adjacent `pair` by one longer token, left to right."""
    out, i = [], 0
    while i < len(tokens):
        if tuple(tokens[i:i + 2]) == pair:   # tokens i and i + 1 are the pair
            out.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out

if __name__ == "__main__":
    print(merge(list("the tape"), ("t", "h")))
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-18).

- **P1.** Run two rounds of pair merging by hand on `abababc`, starting from
  characters and merging from left to right. Which tokens are left?
- **P2.** A model has a loss of 2.43 nats per character. What is its perplexity,
  and how many bits does it need per character? What would uniform guessing among
  164 characters score?
- **I1.** Predict `len("héllo")` and `len("héllo".encode())` before you run
  them, then do the same for an emoji.

## Exercises

1. Learn merges from a text file of your own, with 200 rounds. Which tokens
   surprise you? How many characters does a token hold on average?
2. `learn` counts all pairs again in every round. How does its running time grow
   with the length of the text and the number of rounds? What would you keep
   between rounds to avoid it?
3. Fit the bigram model of chapter 17 to your tokens instead of characters.
   Why can't you compare the two losses directly? What should you divide by?

## Further reading

- Sennrich, Haddow and Birch, "Neural machine translation of rare words with subword units", ACL 2016. Byte-pair encoding for language models. <https://arxiv.org/abs/1508.07909>
- Radford et al., "Language models are unsupervised multitask learners", OpenAI, 2019. GPT-2, and byte-level BPE. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
- Qwen, the Qwen3.5-0.8B-Base model card. <https://huggingface.co/Qwen/Qwen3.5-0.8B-Base>
