# nix/: building the native dependencies

`shell.nix` (in the repository root) describes the development environment;
`nix-shell` enters it. Nix builds every package from a recipe into its own
directory under /nix/store, so the exact versions here can't clash with
anything else on the machine ([chapter 32 of the book](../docs/32-nix-and-uv.md)).

| file | what it does |
|---|---|
| `kompute.nix` | Kompute (a C++ Vulkan library) built twice from one source: a static library the Lean FFI links (`kompute`), and its Python module (`kp`). It overrides nixpkgs' build options: logging off, position-independent code, a static fmt library. |
| `kp-memory-barrier.patch` | exposes Kompute's `OpMemoryBarrier` to Python. Kompute's dispatch only waits for transfers, so dependent kernels need an explicit barrier (chapter 11). |

Everything else in the shell comes straight from nixpkgs: the Vulkan loader
and headers, `glslc` (shaderc), `uv`, Python, and llama.cpp with its Vulkan
backend (for `python/llm/teacher.c`).
