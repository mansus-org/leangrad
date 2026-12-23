# Examples/: programs that use the Lean engine

Both run inside `nix-shell` from the repository root. They aren't `module`
files: ordinary Lean files can `#eval` code from imported modules in the
editor, which the module system blocks.

| file | command | what it shows |
|---|---|---|
| `Perceptron.lean` | `lake exe perceptron [--backend=vulkan\|kompute] [--device=N] [--fuse=on\|off] [--batch=B] [--features=n] [--steps=S]` | the whole pipeline on one model: build a tape, check its gradients, run it on the GPU (fused or not), train |
| `Check.lean` | `lake exe check [--backend=vulkan\|kompute] [--device=N]` | every op: its gradient against central differences, its GPU result against the CPU. Add a case for a new op and it gets both checks. |

`Perceptron.lean` also has an `#eval` that runs the CPU gradient check when
you open the file in an editor (no GPU needed).
