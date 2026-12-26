# 3. Vectors, matrices and shapes

Everything from here on, from the perceptron to a language model, is made of a
handful of operations on arrays of numbers. This chapter is the linear algebra
the book uses, and no more (the subject fills whole university courses; we need
a small corner of it). If `X @ w` and "a matrix of shape [m, n]" already feel
natural, skim it, but read the sections on rank and on cost: later chapters
lean on both.

## Shapes

A **tensor** is an array of numbers with a **shape**, the list of its sizes:

| shape | name | in this book |
|---|---|---|
| `[]` | scalar, one number | the loss, the bias b |
| `[n]` | vector | the weights w, one example's features |
| `[m, n]` | matrix, m rows and n columns | the data X, a layer's weights |

Shapes are the types of this kind of program. Most bugs in model code are two
arrays that don't line up, and most of understanding an unfamiliar model is
writing the shape next to each line. I'd start that habit now, while the models
still have three weights. LeanGrad checks shapes when an operation is recorded
on its tape (chapter 4), and refuses the ones that don't fit.

In memory there are no rows and columns, only one long line of numbers. We
store matrices **row by row** (*row-major*, like C and numpy), so the `[2, 3]`
matrix with rows 1 2 3 and 4 5 6 is the line 1 2 3 4 5 6. Entry (i, j) of an
`[m, n]` matrix, the one in row i and column j, is at position `i·n + j`, with
i and j counting from 0 as they do in code: the 6 above is entry (1, 2), at
position 1·3 + 2 = 5. The entries of a row are therefore neighbours, and the
entries of a column are n apart. The layout is irrelevant to the mathematics
and decisive for speed, as Part II will show.

## The dot product measures agreement

    x · w = x₁w₁ + x₂w₂ + … + xₙwₙ

Here x₁ is the first entry of x, x₂ the second, and so on up to xₙ. (Formulas
count from 1 and code counts from 0; you get used to living in both.) The dot
product multiplies matching entries and adds up. It is large and positive when
the two vectors have the same signs in the same places, near zero when they are
unrelated, and negative when they disagree: (1, −1) · (2, −2) = 4,
(1, −1) · (1, 1) = 0 and (1, −1) · (−2, 2) = −4. A neuron is a dot product
with a pattern w, asking every input "how much do you look like what I'm
looking for?", and attention, in chapter 19, scores pairs of words with exactly
the same operation.

## Matrix times vector, two ways

With A of shape `[m, n]` and x of shape `[n]`, `A·x` has shape `[m]`. (The book
writes · for every kind of product, of numbers, vectors or matrices, and the
shapes say which kind is meant.) For example:

    A = 1 2 3      x = ( 1, 0, −1 )      A·x = ( 1·1 + 2·0 − 3·1,  4·1 + 5·0 − 6·1 ) = ( −2, −2 )
        4 5 6

Read by rows, entry i of the result is the dot product of row i with x, which
is how we think of data: each row is an example, each result a prediction.
Taken column by column, the result is x₁ times the first column, plus x₂ times
the second, and so on: a weighted mix of A's columns. In the example that is
1·(1, 4) + 0·(2, 5) − 1·(3, 6) = (−2, −2), the same answer the rows gave.

The **transpose** Aᵀ swaps rows and columns, so it has shape `[n, m]`, and
Aᵀ·y takes a vector with one entry per row and gives back one with one entry
per column. You have met it already: in chapter 2 the errors, one per example,
came back to the weights as `X.T @ g` (`.T` is numpy's transpose). The forward
pass went through X and the backward pass through Xᵀ. That pairing turns up for
every **linear** operation (one that only multiplies its inputs by fixed
numbers and adds up the results), and chapter 5 shows why.

The **outer product** u ⊗ v goes the other way. Where the dot product makes
one number out of two vectors, the outer product makes a whole matrix, with
entry (i, j) equal to uᵢ·vⱼ: (1, 2) ⊗ (3, 4, 5) has the rows 3 4 5 and 6 8 10.

## Matrix times matrix

`A·B`, with A of shape `[m, k]` and B of shape `[k, n]`, has shape `[m, n]`:
the inner sizes must match, and then they vanish. The book reads the same
product in more than one way:

- Entry (i, j) is the dot product of row i of A with column j of B. This
  reading says what each number in the result means.
- Column j of the result is A times column j of B, so a matrix product is n
  matrix-vector products side by side: one layer, applied to many examples at
  once. That is why matrix products are everywhere in machine learning.
- The whole result is a sum of k outer products, column p of A with row p of B.
  Here that looks like a curiosity; chapter 16 shows that this reading is the
  closest to how fast kernels compute a product.

Order matters: A·B and B·A are different, and usually only one of them even has
matching shapes. Grouping doesn't change the result, since
(A·B)·C = A·(B·C), but it can change the cost enormously. If A is
`[1000, 1000]`, B is `[1000, 1000]` and x is a vector, (A·B)·x costs about a
billion multiplications and A·(B·x) two million. Reverse mode (chapter 5) is,
at heart, the habit of picking the cheap grouping.

We'll use one more rule constantly: transposing a product reverses its order,
**(A·B)ᵀ = Bᵀ·Aᵀ**. The shapes show that the order can't stay as it was. With
A `[m, k]` and B `[k, n]`, (A·B)ᵀ is `[n, m]`, and so is Bᵀ·Aᵀ, `[n, k]` times
`[k, m]`; Aᵀ·Bᵀ, `[k, m]` times `[n, k]`, doesn't even fit unless m = n.

## Entry by entry, and broadcasting

Addition, ⊙ (entry-by-entry multiplication) and functions like the sigmoid
work on each entry alone, so the shapes must be equal. Yet `predict` in
chapter 1 computes `X @ w + b`, 64 dot products plus the scalar b, and numpy
accepts it: without a word, it repeats b 64 times, once per example, and adds
the copies. This is **broadcasting**. It saves typing, and numpy will apply it
as readily to two arrays you never meant to combine.

LeanGrad makes the repetition a step of its own, `expand`, because the
repetition has a derivative, and a step you can't see is one whose derivative
you can forget. You have already computed this one: b was copied 64 times, so
its gradient is the sum of the 64 entries of g, the `np.sum(g)` in chapter 2's
`gradient` (chapter 5 derives the rule).

## Length and angle

The **length** of a vector is |x| = √(x · x) = √(x₁² + x₂² + … + xₙ²):
Pythagoras, in any number of dimensions. For a matrix, the same formula over
all its entries is called the *Frobenius norm*. When this book says that a
change is "0.8% of the weights", it is comparing two such lengths.

The dot product is also tied to the angle θ between two vectors:

    x · y = |x| · |y| · cos θ

Since cos θ is 1 when θ is 0, 0 at a right angle and −1 when the vectors point
in opposite directions, the dot product is largest when they point the same
way, zero when they are at right angles (**orthogonal**), and negative when
they oppose. The agreement the dot product measures is therefore the cosine of
an angle, scaled by the two lengths. Divide by both lengths and only cos θ is
left: the *cosine similarity*.

## Rank

Take an outer product u ⊗ v, with m entries in u and n in v. It has m·n entries,
but only m + n numbers went into it, and it shows: every row is a multiple of
v (in (1, 2) ⊗ (3, 4, 5), the second row, 6 8 10, is twice the first). We say
it has **rank** 1. A sum of r outer products has rank at most r, and the rank
of an `[m, n]` matrix is the smallest number of outer products that add up to
it. It can't be more than the smaller of m and n, since one outer product per
row always does the job, and so does one per column.

A 4,096 × 4,096 matrix of rank 16, kept as a `[4096, 16]` matrix times a
`[16, 4096]` one, would be 128 times cheaper to store and to apply than the
full matrix. The saving comes from the grouping in *Matrix times matrix*: if
A = B·C with B `[m, r]` and C `[r, n]`, then A·x = B·(C·x) costs r·(m + n)
instead of m·n, and 16 · (4,096 + 4,096) is 4,096² divided by 128.

Real matrices rarely have a low rank exactly, but many are *close* to one that
does. The tool that says how close is the **singular value decomposition**
(SVD), which writes any matrix as a sum of outer products

    A = s₁·u₁⊗v₁ + s₂·u₂⊗v₂ + …        s₁ ≥ s₂ ≥ … ≥ 0

in which all the u's have length 1 and are orthogonal to each other, and so are
the v's. The **singular values** s₁, s₂, … say how much each term weighs,
largest first. Stop after r terms and you have the best approximation of rank r
there is (the Eckart–Young theorem), and what you lose is exactly the terms you
left out: the squared length of the error, |error|², is the sum of the
remaining s².

### Build it: a real table, and noise

The first matrix below is built from two outer products, to see the SVD find
them. The second is real: the Mauna Loa CO2 record of chapter 1, laid out as a
table with a row for each year from 1959 to 2024 and a column for each month,
minus its average. The third is random numbers of the same shape. Save as
`python/mine/rank.py`:

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

A = np.outer([1, 2, 3], [1, 0, -1, 2]) + np.outer([0, 1, 1], [2, 1, 0, 0])
print(A)
print("singular values:", np.linalg.svd(A, compute_uv=False).round(3) + 0)

URL = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt"
data = Path(__file__).with_name("co2_mm_mlo.txt")       # chapter 1's fit.py may have it already
if not data.exists():
    urlretrieve(URL, data)
rows = np.loadtxt(data, comments="#")
table = rows[(rows[:, 0] >= 1959) & (rows[:, 0] <= 2024), 3].reshape(-1, 12)   # a row per year, a column per month
co2 = table - table.mean()
noise = np.random.default_rng(0).normal(size=co2.shape)
print(f"\n{co2.shape[0]} years x {co2.shape[1]} months: relative error of the best approximation of rank r")
print("r          1      2      3      4      6")
for name, M in (("CO2", co2), ("noise", noise)):
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{name:6}", " ".join(f"{np.sqrt((s[r:]**2).sum() / (s**2).sum()):6.1%}" for r in (1, 2, 3, 4, 6)))
```

```
$ uv run mine/rank.py
[[ 1  0 -1  2]
 [ 4  1 -2  4]
 [ 5  1 -3  6]]
singular values: [10.645  0.83   0.   ]

66 years x 12 months: relative error of the best approximation of rank r
r          1      2      3      4      6
CO2      5.8%   0.8%   0.7%   0.6%   0.4%
noise   91.1%  83.1%  75.9%  69.0%  55.7%
```

The first matrix looks full, but it was made from two outer products, and the
SVD finds exactly two terms in it: singular values 10.645 and 0.83, then 0.

The CO2 table is almost entirely its first two terms, and they are easy to
read. In the first, the month part is the same for all twelve months, and the
year part rises from 1959 to 2024: it is each year's level, the rising trend.
In the second, the year part is about the same for every year, and the month
part is the seasons, highest in May and lowest in September and October. Two
terms, (66 + 12) × 2 = 156 numbers, do the work of the table's 792, with an
error of 0.8%. The random table has no such structure: with 6 of its 12 terms
you still miss more than half of it.

That contrast comes back later: chapter 23 compresses keys and values this way,
and chapter 30 trains low-rank changes to a model and then asks whether the
real changes have a low rank.

## The cost of each operation

| operation | shapes | multiply-adds | numbers read |
|---|---|---|---|
| dot product | `[n]`, `[n]` | n | 2n |
| matrix × vector | `[m, n]`, `[n]` | m·n | m·n + n |
| outer product | `[m]`, `[n]` | m·n (multiplies only) | m + n |
| matrix × matrix | `[m, k]`, `[k, n]` | m·k·n | m·k + k·n |

Compare the last two columns. A matrix-vector product does about one
multiply-add (a multiplication and an addition) per number it reads; a product
of two N × N matrices does N³ of them on 2N² numbers, N/2 for each number read
(2,048 when N = 4,096). The first will be limited by memory and the second by
arithmetic, and Part II needs a different technique for each (chapters 15
and 16).

## The gradient has the shape of the parameter

∂L/∂W holds one slope per entry of W, so it always has W's shape, and that one
fact settles most arguments about where a transpose goes. Take `Y = X·W` with X
`[B, n]` and W `[n, k]`, and suppose you know G = ∂L/∂Y, of shape `[B, k]`.
The gradient of W must be `[n, k]`, and it must be made of X and G. Try the
possibilities: X·G doesn't fit at all, Gᵀ·X comes out `[k, n]`, and only
Xᵀ·G, `[n, B]` times `[B, k]`, gives the `[n, k]` we need. The same reasoning
gives G·Wᵀ for X. Shapes don't *prove* these
formulas, but they catch nearly every way of writing them wrong. Both products
come back in chapter 5, where they make the backward pass of a linear layer
cost about twice its forward pass.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-3).

- **P1.** A has the rows (1, 2), (3, 4), (5, 6), and x = (10, 1). Compute A·x
  twice: as three dot products with the rows, and as a sum of the two columns.
- **P2.** A and B are 1,000 × 1,000 and x has 1,000 entries. How many
  multiplications does (A·B)·x take, and how many does A·(B·x)?
- **P3.** A `[64, 3]` matrix is stored row by row. At which position is entry
  (10, 2)? Which entry is at position 100? (Everything counts from 0.)
- **I1.** Let `A = np.arange(6).reshape(2, 3)`. Predict `A.T` and
  `A.reshape(3, 2)`. Both have shape `[3, 2]`. Are they equal?

## Exercises

1. Without running it: what are the shapes of `X.T @ (X @ w)`, `np.outer(w, w)`
   and `(X @ W) @ v`, for X `[64, 3]`, w `[3]`, W `[3, 8]`, v `[8]`? Check with
   numpy.
2. Write `matmul` as three nested Python loops, then reorder the loops. All six
   orders give the same answer. Which reads both matrices along their rows?
3. Show that (A·x) · y = x · (Aᵀ·y) by writing both as a double sum. Then check
   it with random arrays. This identity is the reason `matvec`'s gradient is a
   product with Aᵀ.
4. X·Xᵀ has shape `[B, B]`. What does entry (i, j) say about examples i and j?

## Further reading

- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020, chapters 2 and 3. Free online. <https://mml-book.github.io/>
- Parr and Howard, "The Matrix Calculus You Need For Deep Learning", 2018: gradients of vector and matrix expressions, from school calculus up. <https://arxiv.org/abs/1802.01528>
- 3Blue1Brown, "Essence of linear algebra": the geometry, in pictures. <https://www.3blue1brown.com/topics/linear-algebra>
