# 18. Text as numbers

A language model predicts the next piece of text. To compute with text, we
cut it into **tokens** and number them.

- **Character-level** (chapter 20's tiny model): each character is a token; the
  vocabulary is the ~164 distinct characters of this repository.
- **Byte-pair encoding** (BPE, real models): start from bytes, repeatedly merge
  the most frequent adjacent pair into a new token. Frequent words become
  single tokens. Qwen's vocabulary has 248,320 entries.

## Build it: a tokenizer

BPE is short enough to write in full. Save as `python/mine/bpe.py`:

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

What this text says often becomes one token. The new sentence still works:
"date" isn't in the vocabulary, so it falls apart into `da`, `t`, `e `. Nothing
is ever unknown, only longer.

Real tokenizers start from bytes instead of characters, so any language and any
emoji works, and don't merge across word boundaries as ours does. The trade is
always the same. A larger vocabulary makes shorter sequences and a wider output
layer. And the model never sees letters, only token numbers, which is why
language models have trouble counting the letters in a word.

## From token to vector, and back

A model can't do arithmetic on token *numbers* (token 51 isn't "more" than
token 50). So the first layer, the **embedding**, looks each token up in a
table E of shape [vocabulary, d] and replaces it with a learned vector of d
numbers (d = 64 for the tiny model, 1,024 for Qwen3.5-0.8B).

This is the same `embed` as in chapter 17's bigram table. There, a row held the
logits of the next character. Here it holds d numbers whose meaning
the model invents, for the following layers to read.

The last layer produces one logit per vocabulary entry, and softmax makes them
probabilities (chapter 17). In code, subtract the maximum score first. It
cancels in the fraction, and avoids overflow.

The training loss is the cross-entropy, averaged over positions. Uniform
guessing over V tokens costs log V: 5.10 nats for the tiny model's 164
characters. **Perplexity** is e^(cross-entropy): "as uncertain as choosing
uniformly among this many tokens". The gradient, softmax minus one-hot, is
computed in one kernel (`cross_entropy.comp`).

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
3. Encode the text with the bigram model of chapter 17 on top of your tokens
   instead of characters. Why can't you compare the two losses directly? What
   should you divide by?

## Further reading

- Sennrich, Haddow and Birch, "Neural machine translation of rare words with subword units", ACL 2016. Byte-pair encoding for language models. <https://arxiv.org/abs/1508.07909>
- Radford et al., "Language models are unsupervised multitask learners", OpenAI, 2019. GPT-2, and byte-level BPE. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
- Qwen, the Qwen3.5-0.8B-Base model card. <https://huggingface.co/Qwen/Qwen3.5-0.8B-Base>
