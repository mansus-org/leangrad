-- lakefile.lean: how to build this repository's Lean and native code.
--
-- Lake is Lean's build tool (like cargo for Rust or npm scripts plus make).
-- This file is itself Lean code, run by `lake`. Common commands, from the
-- repository root:
--
--     lake build                 the Lean library (no GPU toolchain needed)
--     lake exe check             build and run Examples/Check.lean     (needs nix-shell)
--     lake exe perceptron        build and run Examples/Perceptron.lean (needs nix-shell)
--     lake build tape_vk         the C GPU runtime as a shared library, for Python
--
-- What gets built, and from what:
--
--   gpu/kernels/*.comp ──glslc──► SPIR-V ──► build/gpu/kernels.inc (C arrays)
--                                        └─► build/gpu/<name>.spv  (for Python's Kompute)
--   gpu/tape_vk.c + kernels.inc ──cc──► tape_vk.o ─► linked into the executables,
--                                                  └► libleangrad_vk.so (Python, ctypes)
--   gpu/lean_vk.c ──cc──► lean_vk.o (Lean ↔ tape_vk glue)
--   gpu/lean_kompute.cpp + Kompute ──c++──► libleangrad_kompute.so
--   LeanGrad/*.lean, Examples/*.lean ──lean──► the executables
--
-- The native parts need glslc, Vulkan and Kompute, which `nix-shell`
-- (shell.nix) provides.
import Lake
open Lake DSL System

package leangrad

-- Mathlib, Lean's math library: not used by the engine yet, kept for the
-- proofs the readme aims at (real-number semantics, derivatives).
require mathlib from git "https://github.com/leanprover-community/mathlib4.git"

/-- The engine: pure Lean, no Mathlib, so plain `lake build` needs no GPU
toolchain. `LeanGrad.lean` plus every module under `LeanGrad/`. -/
@[default_target]
lean_lib LeanGrad where
  globs := #[.one `LeanGrad, .submodules `LeanGrad]

/-- Every GPU kernel: the name the host launches it by, and its source file in
`gpu/kernels/` (without `.comp`). The element-wise ops share one file, which
is compiled once per op with `-DK_<NAME>` selecting the formula. -/
def kernels : Array (String × String) := #[
  ("fill", "elementwise"), ("add", "elementwise"), ("sub", "elementwise"),
  ("mul", "elementwise"), ("scale", "elementwise"), ("sigmoid", "elementwise"),
  ("sigmoid_back", "elementwise"), ("expand", "elementwise"),
  ("sum", "sum"), ("matvec", "matvec"), ("mattvec_partial", "mattvec_partial"),
  ("segsum", "segsum"), ("outer", "outer"), ("rowfused", "rowfused"), ("probe", "probe"),
  -- chapters 16 and 20: matrix products and transformer ops
  ("matmul", "gemm"), ("matmul_nt", "gemm"), ("matmul_tn", "gemm"), ("matmul_naive", "gemm_naive"),
  ("silu", "elementwise"), ("silu_back", "elementwise"),
  ("rmsnorm", "rmsnorm"), ("rmsnorm_back", "rmsnorm"),
  ("causal_softmax", "softmax"), ("softmax_back", "softmax"), ("rope", "rope"),
  ("embed", "embed"), ("embed_back", "embed"),
  ("cross_entropy", "cross_entropy"), ("cross_entropy_back", "cross_entropy"),
  -- chapter 22: generating text
  ("decode_block", "decode_block")]

/-- Compile every kernel with `glslc`, from GLSL (C-like GPU source) to
SPIR-V (the portable bytecode Vulkan drivers accept). Writes:

* `build/gpu/<name>.spv`: one file per kernel, read by Python's Kompute
  backend (python/src/leangrad/gpu/kompute.py);
* `build/gpu/kernels.inc`: the same SPIR-V as C arrays, plus a table
  `lg_kernels` of {name, code, length}. The C runtimes `#include` it, so the
  kernels are compiled into the executables and need no files at run time.

Lake reruns this target only when one of the kernel sources changes. -/
target spirv pkg : FilePath := do
  let dir := pkg.dir / "gpu" / "kernels"
  let files := #["common.glsl", "rows.glsl"] ++ (kernels.map (·.2 ++ ".comp")).toList.eraseDups.toArray
  let sources ← files.mapM fun (f : String) => inputTextFile (dir / f)
  let out := pkg.buildDir / "gpu" / "kernels.inc"
  buildFileAfterDep out (Job.collectArray sources) fun _ => do
    createParentDirs out
    let mut arrays := ""
    let mut table := ""
    for (name, file) in kernels do
      let args := #["--target-env=vulkan1.1", "-O", s!"-DK_{name.toUpper}",
                    (dir / s!"{file}.comp").toString]
      proc { cmd := "glslc", args := args ++ #["-o", (pkg.buildDir / "gpu" / s!"{name}.spv").toString] }
      -- `-mfmt=c` prints the words as a C initializer: {0x07230203, ...}
      let words ← captureProc { cmd := "glslc", args := args ++ #["-mfmt=c", "-o", "-"] }
      arrays := arrays ++ s!"static const uint32_t lg_spv_{name}[] = {words};\n"
      table := table ++ s!"    \{\"{name}\", lg_spv_{name}, sizeof lg_spv_{name} / sizeof lg_spv_{name}[0]},\n"
    IO.FS.writeFile out <| arrays ++
      "static const struct { const char* name; const uint32_t* code; size_t words; } lg_kernels[] = {\n" ++
      table ++ "};\n"

/-! ## Direct Vulkan: plain C, linked straight into the executables -/

/-- Content hashes of files a compile depends on but `buildO` doesn't know
about: headers and the generated kernels table. Passed as `extraDepTrace`, so
that changing only a kernel (or a header) rebuilds the C code that embeds it;
without it Lake would keep a stale runtime. -/
def fileTraces (files : Array FilePath) : JobM BuildTrace := do
  let mut trace := BuildTrace.nil
  for f in files do
    trace := trace.mix (← computeTrace (TextFilePath.mk f))
  return trace

/-- The Vulkan runtime (gpu/tape_vk.c), compiled with the kernels table. -/
target tape_vk.o pkg : FilePath := do
  let spirv ← spirv.fetch
  let header ← inputTextFile (pkg.dir / "gpu" / "tape_vk.h")
  let src ← inputTextFile (pkg.dir / "gpu" / "tape_vk.c")
  buildO (pkg.buildDir / "gpu" / "tape_vk.o") ((src.add spirv).add header) #[]
    #["-std=c11", "-O2", "-fPIC", "-I", (pkg.dir / "gpu").toString,
      "-I", (pkg.buildDir / "gpu").toString] "cc"
    (extraDepTrace := fileTraces #[pkg.dir / "gpu" / "tape_vk.h", pkg.buildDir / "gpu" / "kernels.inc"])

/-- The glue that lets Lean call tape_vk (gpu/lean_vk.c). -/
target lean_vk.o pkg : FilePath := do
  let header ← inputTextFile (pkg.dir / "gpu" / "tape_vk.h")
  let src ← inputTextFile (pkg.dir / "gpu" / "lean_vk.c")
  buildO (pkg.buildDir / "gpu" / "lean_vk.o") (src.add header) #[]
    #["-std=c11", "-O2", "-fPIC", "-I", (← getLeanIncludeDir).toString,
      "-I", (pkg.dir / "gpu").toString] "cc"
    (extraDepTrace := fileTraces #[pkg.dir / "gpu" / "tape_vk.h"])

/-- The same runtime as a shared library, for the Python package (ctypes):
`.lake/build/lib/libleangrad_vk.so`. -/
target tape_vk pkg : Dynlib := do
  let o ← tape_vk.o.fetch
  buildSharedLib "leangrad_vk" (pkg.sharedLibDir / nameToSharedLib "leangrad_vk") #[o] #[]
    #[] #["-lvulkan"] (linker := "cc")

/-! ## Kompute: C++, in its own shared library -/

target lean_kompute.o pkg : FilePath := do
  let spirv ← spirv.fetch
  let src ← inputTextFile (pkg.dir / "gpu" / "lean_kompute.cpp")
  let flags := #["-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden",
    "-DKOMPUTE_OPT_LOG_LEVEL_DISABLED=1",
    "-I", (← getLeanIncludeDir).toString, "-I", (pkg.buildDir / "gpu").toString]
  buildO (pkg.buildDir / "gpu" / "lean_kompute.o") (src.add spirv) #[] flags "c++"
    (extraDepTrace := fileTraces #[pkg.buildDir / "gpu" / "kernels.inc"])

/-- The Lean ↔ Kompute glue, Kompute and fmt in one shared library that
carries its own private copy of the C++ standard library (`-static-libstdc++`
+ `--exclude-libs`). Why: Lean's runtime is built on libc++, Kompute on
libstdc++. If the two C++ runtimes share symbols in one process, exceptions
thrown inside Kompute skip our `catch` blocks and abort the program. -/
target lean_kompute pkg : Dynlib := do
  let o ← lean_kompute.o.fetch
  buildSharedLib "leangrad_kompute" (pkg.sharedLibDir / nameToSharedLib "leangrad_kompute")
    #[o] #[] #[] #["-lkompute", "-lkp_logger", "-lfmt", "-lvulkan",
      "-static-libstdc++", "-static-libgcc", "-Wl,--exclude-libs,ALL"] (linker := "c++")

/-! ## Executables (run them inside `nix-shell`) -/

/-- `lake exe perceptron [--backend=vulkan|kompute] [--device=N] [--fuse=on|off] ...`:
the end-to-end example (Examples/Perceptron.lean). -/
lean_exe perceptron where
  root := `Examples.Perceptron
  moreLinkObjs := #[tape_vk.o, lean_vk.o]
  moreLinkLibs := #[lean_kompute]
  -- find libleangrad_kompute.so next to the executable at run time
  moreLinkArgs := #["-lvulkan", "-Wl,-rpath,$ORIGIN/../lib"]

/-- `lake exe check [--backend=vulkan|kompute] [--device=N]`: every op's
gradient and GPU result against the CPU (Examples/Check.lean). -/
lean_exe check where
  root := `Examples.Check
  moreLinkObjs := #[tape_vk.o, lean_vk.o]
  moreLinkLibs := #[lean_kompute]
  moreLinkArgs := #["-lvulkan", "-Wl,-rpath,$ORIGIN/../lib"]
