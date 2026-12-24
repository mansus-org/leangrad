# LeanGrad/: the engine, in Lean

The autodiff engine and its GPU planner. Pure Lean: `lake build` compiles it
without any GPU toolchain. (Running on a GPU needs `nix-shell`; see the readme.)
New to Lean? Read [chapter 31 of the book](../docs/31-lean.md) first.

Read the files in this order; each depends only on the ones before:

| file | what it does | chapter |
|---|---|---|
| `Tape.lean` | the tape (a list of tensor operations) and the functions that build one, with shape checks | 4 |
| `Autodiff.lean` | `grad`: appends the backward pass to a tape, one VJP per node | 5 |
| `Cpu.lean` | the float64 reference interpreter every faster path is checked against | 6 |
| `GradCheck.lean` | central-difference gradients, the error metric, shared test data | 6 |
| `Gpu/Fusion.lean` | finds regions to run as one `rowfused` pass and compiles their row programs | 15 |
| `Gpu/Plan.lean` | lowers a tape to GPU buffers and kernel launches, prunes, sorts by dependency level | 13 |
| `Gpu/Backend.lean` | the interface a GPU API implements, and `compile`: record a plan once, replay it | 11, 13 |
| `Gpu/Vulkan.lean` | the direct Vulkan backend (FFI to `gpu/tape_vk.c`) | 11 |
| `Gpu/Kompute.lean` | the same through the Kompute library, for comparison | 11 |
| `Transformer.lean` | a small transformer language model, built from tape ops | 20 |

`../LeanGrad.lean` imports all of them, so `import LeanGrad` gets everything.
The examples that use the engine are in `../Examples/`. The same engine in
Python, file for file, is `../python/src/leangrad/`.
