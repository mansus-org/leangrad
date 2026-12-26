# Glossary

- **Activation**: an intermediate value computed in the forward pass (and kept
  for the backward pass).
- **Activation checkpointing**: keeping only some activations in the forward
  pass and recomputing the rest during the backward pass.
- **Adam / AdamW**: optimizers with per-parameter step sizes from running
  averages of the gradient and its square; AdamW adds decoupled weight decay.
- **Adjoint**: ∂L/∂(a node's value): the gradient flowing back into a node.
- **Advantage**: in RL, how much better a sample's reward is than a baseline.
- **Amdahl's law**: if a fraction f of the work is sequential, no number of
  processors gives a speedup above 1/f.
- **APU**: a processor that holds both CPU cores and a GPU, sharing the
  system's RAM.
- **Arithmetic intensity**: FLOPs per byte moved; a low one makes a kernel
  memory-bound.
- **Attention**: tokens combining each other's values, weighted by
  query-key similarity.
- **Attention sink**: the first tokens, where heads with nothing to say put
  their weight.
- **Autoregressive**: generating one token at a time, each conditioned on the
  previous ones.
- **Backpropagation**: reverse-mode automatic differentiation applied to
  neural networks.
- **Bandwidth**: bytes per second between memory and processor.
- **Barrier**: a synchronization point: work after it sees all writes before it.
- **Base model**: a model trained only to continue text, before any
  fine-tuning.
- **Baseline**: in RL, a number subtracted from every reward; it leaves the
  policy gradient's average unchanged and reduces its noise.
- **bf16**: 16-bit float with float32's exponent range (8 bits) and a 7-bit
  mantissa.
- **Bigram model**: a model that predicts each token (in chapter 17, each
  character) from the one before it.
- **Binding**: a numbered slot through which a kernel accesses a buffer.
- **Borrowed argument (@&)**: in Lean, an argument that a function may use
  during the call but must neither keep nor free, so its reference count isn't
  touched.
- **Bradley–Terry model**: a model of comparisons: A is preferred to B with
  probability σ(r(A) − r(B)); the loss reward models are trained with.
- **Broadcasting**: repeating a smaller array to match a larger one's shape, as
  numpy does without saying so.
- **Buffer**: an array in GPU-accessible memory.
- **Byte-pair encoding (BPE)**: a tokenizer that starts from bytes and
  repeatedly merges the most frequent adjacent pair.
- **Calibration**: how well a model's probabilities match how often it is
  right; a calibrated model that says 80% is right 80% of the time.
- **Catastrophic forgetting**: losing old abilities while training on new
  examples.
- **Causal mask**: zeroing attention to future positions.
- **Central differences**: estimating a derivative as (f(x + h) − f(x − h)) / 2h.
- **Chain rule**: the derivative of a composition is the product of the parts'
  derivatives.
- **Chat template**: a model family's fixed text format that writes the roles
  of a conversation into one token sequence.
- **Closure (Nix)**: a package together with everything it needs, down to the
  C library and the compiler.
- **Coalescing**: neighbouring threads accessing neighbouring addresses, so
  accesses merge into few memory transactions.
- **Command buffer**: recorded GPU work, submitted to a queue.
- **Compute unit (CU)**: one of the GPU's cores; runs workgroups.
- **Confirmation bias**: in self-training, a model learning its own mistakes
  from its own confident labels, more surely each round.
- **Context distillation**: training a model without a prompt on what it writes
  with the prompt, so that the prompt's effect moves into the weights.
- **Continuous batching**: rebuilding the batch after every generated token, so
  that finished requests leave and new ones enter.
- **Credit assignment**: deciding which of many actions earned a reward.
- **Cross-entropy**: −log of the probability given to the right answer.
- **Data race**: two threads using the same address at the same time, at least
  one of them writing. The result depends on who comes first.
- **Decode**: generating the answer one token at a time, after the prefill.
- **Deduplication**: removing repeated and nearly repeated texts from a data set.
- **Delta rule (linear attention)**: a fixed-size memory that writes only the
  difference between the new value and what it already returns.
- **Derivative**: the slope of a function at a point.
- **Descriptor set**: the small table that says which buffer sits at each
  binding of a dispatch.
- **Dispatch**: one kernel launch over a grid of workgroups.
- **Distillation**: training a student to match a teacher's output
  distributions.
- **Divergence**: lanes of a subgroup taking different branches of an if, so
  that both branches run with some lanes masked off.
- **Double buffering**: loading the next tile while computing with this one.
- **Doubly stochastic matrix**: positive entries, every row and column summing to 1.
- **DPO**: direct preference optimization: training directly on pairs of better
  and worse answers, skipping RL.
- **Driver**: the software that turns Vulkan calls into work for one GPU.
- **Dynamic sampling**: in RL, drawing problems until the batch holds enough
  groups whose rewards differ (DAPO).
- **Embedding**: a learned vector per token, looked up from a table.
- **Entropy**: the average surprise of a distribution about its own outcomes;
  the part of the loss no model can remove.
- **Epoch**: one pass over the training data.
- **Expectation (E[x])**: an average weighted by probabilities.
- **Expected calibration error (ECE)**: the average gap between how sure a
  model is and how often it is right.
- **Fence**: a flag the GPU sets when submitted work finishes.
- **FFI**: foreign function interface: calling functions written in another
  language; here, Lean and Python calling the C runtime.
- **Fine-tuning**: continuing the training of a trained model on new examples;
  supervised fine-tuning (SFT) uses examples of good answers.
- **FlashAttention**: attention computed tile by tile, with an online softmax,
  so that the scores never reach memory.
- **FLOP**: a floating-point operation; FLOP/s, operations per second.
- **Fusion**: merging several operations into one kernel to avoid memory
  round trips.
- **Gated attention**: a head's output multiplied by a sigmoid, a gate between
  0 and 1 that can close.
- **GEMM**: general matrix-matrix multiplication.
- **GGUF**: llama.cpp's model file format, usually quantized.
- **GLSL**: the C-like language our kernels are written in.
- **Gradient**: the vector of partial derivatives; points uphill.
- **Gradient accumulation**: running a batch in pieces and adding their
  gradients before one step.
- **Gradient checking**: comparing analytic gradients with finite differences.
- **Gradient clipping**: scaling the gradient down to a fixed length when it is
  longer.
- **Grid-stride loop**: with S threads (or subgroups) in a launch, number s
  takes items s, s + S, s + 2S and so on, so any launch size covers the work.
- **Grouped-query attention (GQA)**: groups of query heads that share one key and
  value.
- **GRPO**: group relative policy optimization: policy gradient with a
  per-prompt group as the baseline.
- **Hazard**: two dispatches touching the same buffer, in an order that matters:
  read-after-write, write-after-read or write-after-write.
- **Host**: Vulkan's name for the CPU side.
- **Hyper-connections**: several residual streams, mixed by small matrices at every
  layer; mHC keeps those matrices doubly stochastic.
- **Ill-conditioning**: very different curvatures in different directions, so
  that no single learning rate suits them all.
- **Importance sampling**: reweighting samples from one distribution by
  p_new / p_old to estimate an average under another.
- **Indexer**: a small scorer that decides which past tokens attention reads.
- **Induction**: proving a statement for everything built from smaller parts,
  by proving it for each whole while assuming it for its parts.
- **Jaccard similarity**: what two sets share over all they hold together.
- **Jacobian**: the matrix of all partial derivatives of a function's outputs
  with respect to its inputs.
- **Kernel**: a function the GPU runs in parallel over many threads.
- **KL divergence**: a measure of how one probability distribution differs
  from another; 0 when equal.
- **KL penalty**: β · KL(model ‖ pretrained model) subtracted from the reward,
  to keep a trained model near where it started.
- **KV cache**: stored keys and values of earlier tokens, so decoding doesn't
  recompute them.
- **Lake**: Lean's build tool, configured by a Lean file (lakefile.lean).
- **Latent attention (MLA)**: caching one small vector per token, from which all
  heads' keys and values derive.
- **Leakage (contamination)**: test examples, or near copies of them, in the training data.
- **Learning rate**: the step size of gradient descent.
- **Linear attention**: attention without the softmax, kept up to date as one
  d × d matrix.
- **Little's law**: amount in flight = throughput × latency.
- **Lockfile**: a file that pins the exact version and hash of every package a
  project needs (uv.lock here).
- **Log-derivative trick**: ∇E[r] = E[r · ∇log p]: the gradient of an average
  over samples, estimated from the samples themselves.
- **Logit**: an unnormalized score; softmax turns logits into probabilities.
- **LoRA**: fine-tuning by training two thin matrices beside each frozen weight
  matrix.
- **Loss**: the number training makes small.
- **Loss mask**: the choice of which positions count in the loss; in
  fine-tuning, those of the answer.
- **Loss scaling**: multiplying the loss, and so every gradient, by a constant
  to keep small gradients inside fp16's range.
- **Mantissa (fraction)**: the digits a floating-point number keeps after its
  leading 1; their count sets its precision.
- **Mathlib**: Lean's library of mathematics, including the real numbers and
  derivatives.
- **Matrix core**: hardware that multiplies small blocks of 16-bit numbers in
  one instruction (WMMA on this GPU).
- **Maximum likelihood**: choosing the model that gives the observed data the
  highest probability.
- **Memory-bound / compute-bound**: limited by bytes moved / by arithmetic.
- **MinHash**: a short signature of a set; two signatures agree as often as the sets
  are similar.
- **Mini-batch / SGD**: a random handful of examples / stochastic gradient
  descent, which steps on each handful's gradient.
- **Mixed precision**: matrix products in 16 bits, with the weights and the
  optimizer state kept in float32.
- **Mixture of experts (MoE)**: many feed-forward layers, of which a router picks a
  few per token.
- **Model collapse**: the loss of the rare parts of a distribution when models
  are trained, generation after generation, on earlier models' unfiltered
  output.
- **Momentum**: following a running sum of past gradients instead of the latest
  one.
- **Monad**: a type of computation that does something besides returning a
  value (fail, carry a state, do I/O), with the rule for chaining steps that
  Lean's do notation uses.
- **Multi-head attention**: several smaller attentions side by side, their
  outputs added.
- **Multi-query attention (MQA)**: attention in which all heads share one key
  and one value.
- **Multi-token prediction (MTP)**: an extra block that predicts the token after the
  next one.
- **n-gram**: a run of n consecutive tokens.
- **Nat / bit**: units of surprise, with the natural logarithm / with log₂;
  1 nat = 1/ln 2 bits.
- **Nix / nixpkgs**: a package manager that builds every package from a recipe
  into its own directory, named by a hash of its inputs / its collection of
  recipes.
- **Occupancy**: the number of subgroups resident on a compute unit at once.
- **On-policy**: learning only from samples drawn from the current model.
- **Online softmax**: a softmax computed block by block, with a running maximum
  and sum, rescaling the sum whenever the maximum grows.
- **Outer product**: the matrix of all products uᵢ·vⱼ of two vectors.
- **Overfitting**: learning the training examples instead of what they have in
  common: the training loss falls and the held-out loss doesn't.
- **Packing**: putting several examples in one row, instead of padding each.
- **Padding**: filler tokens that make rows equally long.
- **Paged KV cache**: a KV cache handed out in pages as the answers grow,
  instead of reserved in advance.
- **Parallelism (data, tensor, pipeline)**: splitting training across GPUs by
  examples, by slices of every matrix, or by layers.
- **Parameter**: a number the training adjusts (a weight).
- **pass@k**: the share of problems solved by at least one of k attempts.
- **Perplexity**: e^(cross-entropy).
- **Pipeline**: a kernel compiled for a specific GPU (and specialization
  constants).
- **Policy**: in RL, the model seen as the rule that decides what to do: a
  probability for each possible action.
- **Policy gradient**: raising the log-probability of actions in proportion to
  their (relative) reward.
- **PPO**: proximal policy optimization: a policy gradient with a value
  network, which clips the importance ratio p_new / p_old.
- **Prefill**: reading the prompt, all its tokens at once, before the first
  token is generated.
- **Proof assistant**: a program that checks proofs; Lean is one.
- **Pure function**: a function whose result depends only on its arguments, and
  that changes nothing else.
- **Push constants**: small kernel arguments stored in the command buffer.
- **QK-norm**: RMSNorm on queries and keys, to keep attention scores bounded.
- **QLoRA**: LoRA on a model whose frozen weights are stored in 4 bits.
- **Quantization**: storing numbers with fewer bits.
- **Query, key, value**: a token's three projections in attention: what it is
  looking for, what it contains, what it passes on.
- **Queue**: where command buffers are submitted.
- **Rank**: the number of outer products needed to build a matrix.
- **Reference counting**: freeing an object when the number of references to it
  drops to zero; how Lean manages memory.
- **Rejection sampling fine-tuning**: sampling several answers, keeping those a
  checker accepts, and fine-tuning on them; also called expert iteration.
- **Relative error**: an error divided by the size of the value.
- **Residual stream**: the per-token vector every transformer block adds to.
- **Resolver**: the program that finds one version of every package that
  satisfies all the version ranges at once.
- **Return**: in RL, the sum of the rewards from a token onward.
- **Reverse mode**: automatic differentiation from the output backwards; one
  pass gives all gradients.
- **Reward**: in RL, the number that scores what the model generated.
- **Reward hacking**: raising the reward by exploiting a flaw in it instead of
  doing the task.
- **Reward model**: a model trained on people's comparisons to give an answer a
  score, which RLHF then optimizes.
- **Ring all-reduce**: adding up everyone's numbers by passing pieces around a
  ring of machines.
- **RLHF**: reinforcement learning against a reward model trained on human
  preferences.
- **RLVR**: reinforcement learning with verifiable rewards, where a program
  checks the result.
- **RMSNorm**: dividing a vector by its root mean square.
- **ROCm**: AMD's software for computing on its GPUs; PyTorch is built for it
  here.
- **Roofline**: time ≥ max(bytes / bandwidth, FLOPs / peak).
- **RoPE**: rotary position embedding: position-dependent rotations of queries
  and keys.
- **Sandbox**: an environment that runs untrusted code without access to the
  files, network or processes around it.
- **Scaling law**: how the loss falls with a model's size and its training text,
  as a power law.
- **Self-distillation**: a model learning from its own outputs, produced under
  better conditions: with a prompt, with many attempts and a checker, or with
  time to reason.
- **Self-training**: a classifier labelling unlabelled data and learning from
  its own labels.
- **Shared expert**: in a mixture of experts, an expert that every token uses,
  beside the routed ones.
- **Shared memory (LDS)**: fast on-chip memory shared by a workgroup.
- **Shingle**: a run of n consecutive words, used to compare texts.
- **Sigmoid**: σ(z) = 1 / (1 + e^(−z)), squashing to (0, 1).
- **SiLU / SwiGLU**: x·σ(x), and the gated feed-forward layer built on it.
- **Singular value decomposition (SVD)**: a matrix as a sum of outer products at
  right angles, ordered by size.
- **Sinkhorn's algorithm**: making a positive matrix doubly stochastic by
  dividing each column by its sum, then each row, and repeating.
- **Sliding window**: attention in which each token sees only the last w tokens.
- **Soft targets**: a teacher's whole probability distribution, used as the
  training target instead of one correct token.
- **Softmax**: exponentiate and normalize: scores to probabilities.
- **Sparse attention**: attention that reads a chosen part of the past.
- **Specialization constants**: kernel constants fixed when the pipeline is
  compiled.
- **Speculative decoding**: a cheap model drafts tokens and the big one checks them
  together, without changing the distribution.
- **Spill**: a value the compiler parks in memory because it has run out of
  registers.
- **SPIR-V**: the portable bytecode Vulkan kernels are shipped in.
- **SSA**: static single assignment: every value assigned exactly once.
- **Staging buffer**: a host-visible buffer that data passes through on its way
  to a discrete GPU's memory.
- **Straight-through estimator**: rounding in the forward pass, and passing the
  gradient through unchanged in the backward pass.
- **Subgroup (wave, warp)**: threads that execute in lockstep.
- **System One model**: a model that reads a text and a closed question and
  returns probabilities for the allowed answers, without writing.
- **Tail effect**: launching more work than fits on the GPU at once, so that the
  extra waits for a second round.
- **Tape**: the recorded list of operations of a computation.
- **Task vector**: the change of weights a fine-tune made, which can be added to
  or subtracted from a model.
- **Temperature**: divides logits before sampling; sharpens or flattens.
- **Temperature scaling**: dividing all logits by one number fitted on
  held-out data, to fix a model that is too sure or not sure enough.
- **Tensor**: an n-dimensional array with a shape.
- **Throughput**: how many things finish per second.
- **Tiling**: splitting a matrix product into blocks that stay in fast memory
  while they are used.
- **Token / tokenizer**: a unit of text / the program that cuts text into
  tokens.
- **Topological order**: an order in which every step comes after everything it
  reads.
- **Training / validation / test set**: the data the model learns from / the
  data used to make choices (how many parameters, when to stop) / the data
  touched once, at the very end.
- **Transformer**: the architecture of almost every current LLM: attention +
  feed-forward blocks on a residual stream.
- **Transpose**: a matrix with its rows and columns swapped (Aᵀ).
- **Truncation error**: the error of a finite-difference estimate that comes
  from h not being 0.
- **Underfitting**: a model too simple for the data, so that both the training
  and the held-out loss stay high.
- **UTF-8**: the usual way to store text as bytes: one for an English letter, up
  to four for other characters.
- **uv**: the tool that manages this repository's Python project: its
  dependency groups and its lockfile.
- **Value network**: in RL, a second model that predicts, at each token, how the
  text will probably end.
- **Variance**: the average squared distance from the average.
- **Verifier**: a program with a definite answer about a model's result: the
  number matches the key, the tests pass, the proof compiles.
- **VJP**: vector-Jacobian product: an op's rule for passing gradients back.
- **Vulkan**: the cross-vendor API for GPU graphics and compute.
- **Weight decay**: shrinking every weight a little on each step.
- **Work / span**: the total number of steps / the number of steps on the
  longest chain of dependent steps (the time on infinitely many processors).
- **Workgroup**: a block of threads that share memory and can synchronize.
- **YaRN**: stretching RoPE's slow rotations so that long distances land on
  angles the model knows.
- **ZeRO**: each machine keeping only its share of the optimizer's averages
  (and, if needed, of the gradients and weights), fetching the rest when needed.
- **Zero-computation expert**: an expert that returns its input unchanged and
  costs nothing.
- **Zero-copy**: CPU and GPU using the same memory, with no transfers.
