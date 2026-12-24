# 18. Text as numbers

A language model predicts the next piece of text, but a computer can only do
arithmetic on numbers. So the first job is to cut the text into **tokens** and
give each one a number. The set of all the tokens a model knows is its
**vocabulary**, and this book uses two kinds:

- **Character-level** (chapter 20's tiny model): each character is a token; the
  vocabulary is the ~164 distinct characters of this repository.
- **Byte-pair encoding** (BPE, real models): start from bytes, repeatedly merge
  the most frequent adjacent pair into a new token. Frequent words become
  single tokens. Qwen's vocabulary has 248,320 entries.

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

Whatever this text says often ends up as a single token; the merges have, in
effect, memorized `the tape is `. The new sentence still works, though. "date"
isn't in the vocabulary, so it falls apart into `da`, `t`, `e `, and that is the
whole bargain of BPE: nothing is ever unknown, only longer.

Real tokenizers don't merge across word boundaries the way ours does. (A token
like `the tape is ` would never survive in one.) And the model never sees
letters at all, only token numbers, which is why language models have trouble
counting the letters in a word: nobody ever showed them the letters.

## Bytes, and how many merges

Our toy differs from a real tokenizer in where it starts and in how long it
goes on, and one program can show both. Save as `python/mine/vocab.py`:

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

It learns merges on this book, so your numbers will move as the book does:

```
$ uv run mine/vocab.py
48,060 characters to learn from
    0 merges: 1.00 characters per token, 1.00 on other text
  100 merges: 1.59 characters per token, 1.57 on other text
  300 merges: 2.04 characters per token, 1.94 on other text
 1000 merges: 2.94 characters per token, 2.45 on other text
the longest without punctuation: ['learning rat', 'outer product', 'the gradient ', '            ca', '            case ']
e in bytes: [101]
é in bytes: [195, 169]
€ in bytes: [226, 130, 172]
```

**Where to start.** Start from characters, and a character that wasn't in the
training text has no token at all; a table of every character there is would be
no better, since Unicode has over 150,000 of them. But every text is stored as
*bytes*, and there are only 256 of those. **UTF-8** writes the English letters
as one byte each, `é` as two, `€` as three, and an emoji as four. Start from the
256 bytes, and any text in any language can be written down, whatever the
merges. The bill is uneven, though. Merges follow the training text, so a
language that was rare in it stays in small pieces, and the same sentence costs
its speakers several times as many tokens.

**How long to go on.** Each merge makes texts shorter, and each helps less than
the one before. The last column is the honest one, because it measures a
chapter the merges were never counted on: there, 1,000 of them give 2.45
characters per token instead of 2.94. The final merges learned this text rather
than English (`learning rat` is no animal I know of, only "learning rate" one
letter short).
It is overfitting, in a tokenizer.

Why not keep merging, then? Because a larger vocabulary has a price at both
ends of the model. Every entry needs a row in the embedding table (next
section), and for Qwen3.5-0.8B that is 248,320 × 1,024, or 254 million numbers,
a third of the whole model. And every prediction needs one score per entry.
Against that stands everything in between, which runs once per *token*: half
the tokens is half the work, and twice as much text in the same context (the
stretch of tokens the model reads at once).

Finally, a vocabulary has a few **special tokens**, entries that no text can
produce: end of document, start of a chat message, end of one. They are how
structure gets into what is otherwise one long row of numbers, and chapter 27
shows the ones a chat model uses.

## From token to vector, and back

A token number is only a name. Token 51 isn't "more" than token 50 in any
useful sense, and a model that did arithmetic on the numbers themselves would
be doing numerology. So the first layer, the **embedding**, looks each token up
in a table E of shape [vocabulary, d] and replaces it with a learned vector of
d numbers (d = 64 for the tiny model, 1,024 for Qwen3.5-0.8B).

It is the same `embed` as in chapter 17's bigram table, with a new job. There, a
row held the logits of the next character; here it holds d numbers whose
meaning the model invents for itself, for the following layers to read.

What will those d numbers mean? Nobody decides. Training moves two rows closer
whenever the model does better by treating their tokens alike, so tokens that
are used alike end up pointing in similar directions, which chapter 3's cosine
can measure. The output layer works the same way, read backwards: the logit of
a token is the dot product of the model's last vector with that token's own
vector of weights, so predicting is *pointing at* the next token. Many models,
for this reason, use one table for both jobs.

The last layer produces one logit per vocabulary entry, and softmax makes them
probabilities (chapter 17). In code, subtract the largest score from all of
them first: it cancels in the fraction, as chapter 17 showed, and it keeps the
exponentials from overflowing (chapter 6).

The training loss is the cross-entropy, averaged over positions, and it comes
with a yardstick. Uniform guessing over V tokens gives each one 1/V, so every
token costs −log(1/V) = log V: 5.10 nats for the tiny model's 164 characters.
**Perplexity**, e^(cross-entropy), turns a loss back into a head count: "as
uncertain as choosing uniformly among this many tokens", because a uniform
guess among k tokens costs log k, and e^(log k) = k. The gradient, softmax
minus one-hot, is computed in one kernel (`cross_entropy.comp`).

<!-- figure: lm | From text to a loss. Characters become token ids, ids become embedding rows, the model turns them into one logit per vocabulary entry, softmax makes probabilities, and the loss is −log of the probability given to the right next character. -->

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-18).

- **P1.** Run two rounds of pair merging by hand on `abababc`, starting from
  characters. Merge from left to right. Which tokens are left?
- **P2.** A model has a loss of 2.43 nats per character. What is its perplexity,
  and how many bits does it need per character? What would uniform guessing among
  164 characters score?
- **I1.** Predict `len("héllo")` and `len("héllo".encode())`. Then do the same for
  an emoji.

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
