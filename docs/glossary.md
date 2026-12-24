# Glossary

- **Activation**: an intermediate value computed in the forward pass (and kept
  for the backward pass).
- **Adam / AdamW**: optimizers with per-parameter step sizes from running
  averages of the gradient and its square; AdamW adds decoupled weight decay.
- **Adjoint**: ∂L/∂(a node's value): the gradient flowing back into a node.
- **Advantage**: in RL, how much better a sample's reward is than a baseline.
- **Attention**: tokens combining each other's values, weighted by
  query-key similarity.
- **Autoregressive**: generating one token at a time, each conditioned on the
  previous ones.
- **Backpropagation**: reverse-mode automatic differentiation applied to
  neural networks.
- **Bandwidth**: bytes per second between memory and processor.
- **Barrier**: a synchronization point: work after it sees all writes before it.
- **Base model**: a model trained only to continue text, before any
  fine-tuning.
- **bf16**: 16-bit float with float32's exponent range (8 bits) and a 7-bit
  mantissa.
- **Binding**: a numbered slot through which a kernel accesses a buffer.
- **Buffer**: an array in GPU-accessible memory.
- **Calibration**: of the answers a model gives 80%, 80% are right.
- **Catastrophic forgetting**: losing old abilities while training on new
  examples.
- **Causal mask**: zeroing attention to future positions.
- **Chain rule**: the derivative of a composition is the product of the parts'
  derivatives.
- **Coalescing**: neighbouring threads accessing neighbouring addresses, so
  accesses merge into few memory transactions.
- **Command buffer**: recorded GPU work, submitted to a queue.
- **Compute unit (CU)**: one of the GPU's cores; runs workgroups.
- **Continuous batching**: rebuilding the batch after every generated token, so
  that finished requests leave and new ones enter.
- **Cross-entropy**: −log of the probability given to the right answer.
- **Data race**: two threads using the same address at the same time, at least
  one of them writing. The result depends on who comes first.
- **Decode**: generating tokens with a trained model.
- **Deduplication**: removing repeated and nearly repeated texts from a data set.
- **Delta rule (linear attention)**: a fixed-size memory that writes only the
  difference between the new value and what it already returns.
- **Derivative**: the slope of a function at a point.
- **Dispatch**: one kernel launch over a grid of workgroups.
- **Distillation**: training a student to match a teacher's output
  distributions.
- **Doubly stochastic matrix**: positive entries, every row and column summing to 1.
- **Embedding**: a learned vector per token, looked up from a table.
- **Epoch**: one pass over the training data.
- **Expected calibration error (ECE)**: the average gap between how sure a
  model is and how often it is right.
- **Fence**: a flag the GPU sets when submitted work finishes.
- **Fine-tuning**: continuing the training of a trained model on new examples;
  supervised fine-tuning (SFT) uses examples of good answers.
- **FLOP**: a floating-point operation; FLOP/s, operations per second.
- **Fusion**: merging several operations into one kernel to avoid memory
  round trips.
- **GEMM**: general matrix-matrix multiplication.
- **GGUF**: llama.cpp's model file format, usually quantized.
- **GLSL**: the C-like language our kernels are written in.
- **Gradient**: the vector of partial derivatives; points uphill.
- **Gradient checking**: comparing analytic gradients with finite differences.
- **Grouped-query attention (GQA)**: groups of query heads that share one key and
  value.
- **GRPO**: group relative policy optimization: policy gradient with a
  per-prompt group as the baseline.
- **Hyper-connections**: several residual streams, mixed by small matrices at every
  layer; mHC keeps those matrices doubly stochastic.
- **Indexer**: a small scorer that decides which past tokens attention reads.
- **Jaccard similarity**: what two sets share over all they hold together.
- **Kernel**: a function the GPU runs in parallel over many threads.
- **KL divergence**: a measure of how one probability distribution differs
  from another; 0 when equal.
- **KV cache**: stored keys and values of earlier tokens, so decoding doesn't
  recompute them.
- **Latent attention (MLA)**: caching one small vector per token, from which all
  heads' keys and values derive.
- **Leakage (contamination)**: test examples, or near copies of them, in the training data.
- **Learning rate**: the step size of gradient descent.
- **Logit**: an unnormalized score; softmax turns logits into probabilities.
- **LoRA**: fine-tuning by training two thin matrices beside each frozen weight
  matrix.
- **Loss**: the number training makes small.
- **Loss mask**: the choice of which positions count in the loss; in
  fine-tuning, those of the answer.
- **Loss scaling**: multiplying the loss, and so every gradient, by a constant
  to keep small gradients inside fp16's range.
- **Memory-bound / compute-bound**: limited by bytes moved / by arithmetic.
- **MinHash**: a short signature of a set; two signatures agree as often as the sets
  are similar.
- **Mixture of experts (MoE)**: many feed-forward layers, of which a router picks a
  few per token.
- **Multi-token prediction (MTP)**: an extra block that predicts the token after the
  next one.
- **Occupancy**: how many subgroups are resident on a compute unit at once,
  as a share of the most it can hold.
- **Overfitting**: learning the training examples instead of what they have in
  common: the training loss falls and the held-out loss doesn't.
- **Packing**: putting several examples in one row, instead of padding each.
- **Padding**: filler tokens that make rows equally long.
- **Parameter**: a number the training adjusts (a weight).
- **Perplexity**: e^(cross-entropy).
- **Pipeline**: a kernel compiled for a specific GPU (and specialization
  constants).
- **Policy gradient**: raising the log-probability of actions in proportion to
  their (relative) reward.
- **Prefill**: reading the prompt, all its tokens at once, before the first
  token is generated.
- **Push constants**: small kernel arguments stored in the command buffer.
- **Quantization**: storing numbers with fewer bits.
- **Queue**: where command buffers are submitted.
- **Rank**: the number of outer products needed to build a matrix.
- **Residual stream**: the per-token vector every transformer block adds to.
- **Reverse mode**: automatic differentiation from the output backwards; one
  pass gives all gradients.
- **Ring all-reduce**: adding up everyone's numbers by passing pieces around a
  ring of machines.
- **RLVR**: reinforcement learning with verifiable rewards, where a program
  checks the result.
- **RMSNorm**: dividing a vector by its root mean square.
- **Roofline**: time ≥ max(bytes / bandwidth, FLOPs / peak).
- **RoPE**: rotary position embedding: position-dependent rotations of queries
  and keys.
- **Scaling law**: how the loss falls with a model's size and its training text,
  as a power law.
- **Shared memory (LDS)**: fast on-chip memory shared by a workgroup.
- **Sigmoid**: σ(z) = 1 / (1 + e^(−z)), squashing to (0, 1).
- **SiLU / SwiGLU**: x·σ(x), and the gated feed-forward layer built on it.
- **Singular value decomposition (SVD)**: a matrix as a sum of outer products at
  right angles, ordered by size.
- **Softmax**: exponentiate and normalize: scores to probabilities.
- **Sparse attention**: attention that reads a chosen part of the past.
- **Specialization constants**: kernel constants fixed when the pipeline is
  compiled.
- **Speculative decoding**: a cheap model drafts tokens and the big one checks them
  together, without changing the distribution.
- **SPIR-V**: the portable bytecode Vulkan kernels are shipped in.
- **SSA**: static single assignment: every value assigned exactly once.
- **Subgroup (wave, warp)**: threads that execute in lockstep.
- **System One model**: a model that reads a text and a closed question and
  returns probabilities for the allowed answers, without writing.
- **Tape**: the recorded list of operations of a computation.
- **Temperature**: divides logits before sampling; sharpens or flattens.
- **Tensor**: an n-dimensional array with a shape.
- **Token / tokenizer**: a unit of text / the program that cuts text into
  tokens.
- **Topological order**: an order in which every step comes after everything it
  reads.
- **Transformer**: the architecture of current LLMs: attention + feed-forward
  blocks on a residual stream.
- **UTF-8**: the usual way to store text as bytes: one for an English letter, up
  to four for other characters.
- **VJP**: vector-Jacobian product: an op's rule for passing gradients back.
- **Vulkan**: the cross-vendor API for GPU graphics and compute.
- **Weight decay**: shrinking every weight a little on each step.
- **Workgroup**: a block of threads that share memory and can synchronize.
- **Zero-copy**: CPU and GPU using the same memory, no transfers.
