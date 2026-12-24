# 3. Vectors, matrices and shapes

Everything from here on, from the perceptron to a language model, is made of a
few operations on arrays of numbers. This chapter is the linear algebra the
book uses, and no more. If `X @ w` and "a matrix of shape [m, n]" already feel
natural, skim it for the table at the end.

## Shapes

A **tensor** is an array of numbers with a **shape**, the list of its sizes:

| shape | name | in this book |
|---|---|---|
| `[]` | scalar, one number | the loss, the bias b |
| `[n]` | vector | the weights w, one example's features |
| `[m, n]` | matrix, m rows and n columns | the data X, a layer's weights |

Shapes are the types of this kind of program. Most bugs in model code are two
arrays that don't line up, and most of understanding an unfamiliar model is
writing the shape next to each line. LeanGrad checks shapes when an operation
is recorded and refuses the ones that don't fit.

In memory there are no rows and columns, only a line of numbers. We store
matrices **row by row** (*row-major*, like C and numpy): entry (i, j) of an
`[m, n]` matrix is at position `i·n + j`. So the entries of a row are
neighbours, and the entries of a column are n apart. That's irrelevant to the
mathematics and decisive for speed, as Part II will show.

## The dot product measures agreement

    x · w = x₁w₁ + x₂w₂ + … + xₙwₙ

It multiplies matching entries and adds up. It is large and positive when the
two vectors have the same signs in the same places, near zero when they are
unrelated, and negative when they disagree. Geometrically it is
|x| · |w| · cos θ, where θ is the angle between them and |x| = √(x · x) is the
length of x. A neuron is a dot product with a pattern w: "how much does this
input look like what I'm looking for?" Attention in chapter 19 scores
pairs of words with exactly the same operation.

## Matrix times vector, two ways

With A of shape `[m, n]` and x of shape `[n]`, `A·x` has shape `[m]`:

    A = 1 2 3      x = ( 1, 0, −1 )      A·x = ( 1·1 + 2·0 − 3·1,  4·1 + 5·0 − 6·1 ) = ( −2, −2 )
        4 5 6

- **By rows:** entry i is the dot product of row i with x. This is how we
  think of data: each row is an example, each result a prediction.
- **By columns:** the result is x₁ times the first column, plus x₂ times the
  second, and so on: a weighted mix of A's columns.

The **transpose** Aᵀ swaps rows and columns, so it has shape `[n, m]`, and
Aᵀ·y takes a vector with one entry per row and gives one with one entry per
column. You have already met it: in chapter 2 the errors, one per example,
came back to the weights as `X.T @ g`. The forward pass goes through X and the
backward pass through Xᵀ. That pairing turns up for every linear operation, and
chapter 5 shows why.

The **outer product** u ⊗ v goes the other way from the dot product: from
two vectors, a whole matrix with entry (i, j) equal to uᵢ·vⱼ.
(1, 2) ⊗ (3, 4, 5) has the rows 3 4 5 and 6 8 10.

## Matrix times matrix

`A·B` with A of shape `[m, k]` and B of shape `[k, n]` has shape `[m, n]`. The
inner sizes must match, and they vanish. Three ways to see the same product:

- entry (i, j) is the dot product of row i of A with column j of B;
- column j of the result is A times column j of B, so a matrix product is n
  matrix-vector products side by side;
- the whole result is a sum of k outer products, column p of A with row p of B.

The first says what each number means. The second is why it is natural for
machine learning: one layer applied to many examples at once. The third is
closest to how fast kernels compute it (chapter 16).

Order matters: A·B and B·A are different, and usually only one of them even has
matching shapes. Grouping doesn't: (A·B)·C = A·(B·C). The result is the same,
the cost isn't. If A is `[1000, 1000]`, B is `[1000, 1000]` and x is a vector,
(A·B)·x costs about a billion multiplications and A·(B·x) two million. Reverse
mode is, at heart, picking the cheap grouping.

And one rule we use constantly: **(A·B)ᵀ = Bᵀ·Aᵀ**, transposing reverses the
order.

## Entry by entry, and broadcasting

Addition, ⊙ (entry-by-entry multiplication) and functions like the sigmoid
work on each entry alone, so the shapes must be equal. `X @ w + b` adds a
scalar to a vector, which is only allowed because numpy silently repeats b 64
times. That is **broadcasting**. LeanGrad makes the repetition a step of its
own, `expand`, for a good reason: the repetition has a derivative, and a step
you can't see is a derivative you can forget.

## Length and angle

The **length** of a vector is |x| = √(x · x), Pythagoras in any number of
dimensions. For a matrix, the same formula over all its entries is called the
*Frobenius norm*. When this book says that a change is "0.8% of the weights", it
compares two such lengths.

The dot product also knows the angle between two vectors:

    x · y = |x| · |y| · cos θ

It is largest when they point the same way, zero when they are at right angles
(**orthogonal**) and negative when they oppose. So a dot product measures
*agreement*. A neuron is large when its input points along its weights, and
attention (chapter 19) uses dot products to decide which words concern each
other. Divide by both lengths and only the angle is left: the *cosine
similarity*.

## Rank: how much is really in a matrix

An outer product u ⊗ v has m·n entries but only m + n numbers went into it. All
its rows are multiples of v. We say it has **rank** 1. A sum of r outer products
has rank at most r. The rank of a matrix is the smallest number of outer
products that add up to it, and it can't be more than the smaller of m and n.

This matters because of the brackets above. If A = B·C with B `[m, r]` and C
`[r, n]`, then A·x = B·(C·x) costs r·(m + n) instead of m·n. A 4,096 × 4,096
matrix of rank 16 would be 128 times cheaper to store and to apply.

Real matrices rarely have a low rank exactly. Many are *close* to one that does.
The tool that says how close is the **singular value decomposition** (SVD). It
writes any matrix as a sum of outer products

    A = s₁·u₁⊗v₁ + s₂·u₂⊗v₂ + …        s₁ ≥ s₂ ≥ … ≥ 0

in which all the u's have length 1 and are orthogonal to each other, and so are
the v's. The **singular values** s say how much each term weighs. Stop after r
terms and you have the best approximation of rank r there is (the Eckart–Young
theorem), and what you lose is exactly the terms you left out: |error|² = the
sum of the remaining s².

### Build it: two matrices, one of them simple

Save as `python/mine/rank.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
A = np.outer([1, 2, 3], [1, 0, -1, 2]) + np.outer([0, 1, 1], [2, 1, 0, 0])
print(A)
print("singular values:", np.linalg.svd(A, compute_uv=False).round(3) + 0)

n = 200
i, j = np.mgrid[0:n, 0:n] / n
smooth = np.exp(-8 * (i - j)**2)          # each row is a slightly shifted copy of its neighbour
noise = rng.normal(size=(n, n))
print("\nrelative error of the best approximation of rank r")
print("r          1      2      4      8     16     64")
for name, M in (("smooth", smooth), ("noise", noise)):
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{name:6}", " ".join(f"{np.sqrt((s[r:]**2).sum() / (s**2).sum()):6.1%}" for r in (1, 2, 4, 8, 16, 64)))
```

```
$ uv run mine/rank.py
[[ 1  0 -1  2]
 [ 4  1 -2  4]
 [ 5  1 -3  6]]
singular values: [10.645  0.83   0.   ]

relative error of the best approximation of rank r
r          1      2      4      8     16     64
smooth  53.5%  21.4%   1.6%   0.0%   0.0%   0.0%
noise   99.0%  98.1%  96.2%  92.7%  86.2%  52.8%
```

The first matrix looks full, but it was made from two outer products, and the
third singular value is 0. Of the two large ones, the smooth matrix is nearly
all in 4 directions: 1,600 numbers instead of 40,000, with an error of 1.6%. The
random matrix has no structure to exploit. With 64 of its 200 directions you
still miss half of it.

Remember the contrast. Chapter 23 compresses keys and values this way, and
chapter 30 trains low-rank changes to a model and asks whether the real changes
have a low rank.

## What it costs

| operation | shapes | multiply-adds | numbers read |
|---|---|---|---|
| dot product | `[n]`, `[n]` | n | 2n |
| matrix × vector | `[m, n]`, `[n]` | m·n | m·n + n |
| outer product | `[m]`, `[n]` | m·n (multiplies only) | m + n |
| matrix × matrix | `[m, k]`, `[k, n]` | m·k·n | m·k + k·n |

Compare the last two columns. A matrix-vector product does about one
multiply-add per number it reads. A product of two N × N matrices does N³ on
2N² numbers, N/2 for each one read. The first will be limited by memory and
the second by arithmetic, and Part II needs a different technique for each
(chapters 15 and 16).

## The gradient has the shape of the parameter

∂L/∂W holds one slope per entry of W, so it has W's shape, always. This
settles most questions about where a transpose goes. Take `Y = X·W` with X
`[B, n]` and W `[n, k]`, and suppose you know G = ∂L/∂Y, of shape `[B, k]`.
The gradient of W must be `[n, k]` and must be made of X and G. The only
product that fits is Xᵀ·G. The same reasoning gives G·Wᵀ for X. Shapes
don't *prove* these formulas, but they catch nearly every way of writing them
wrong.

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
