# Development shell, from the project root:  nix-shell
#   Lean:   lake exe perceptron [--device=N]
#   Python: cd python && uv run examples/perceptron.py [--device N]
{ pkgs ? import <nixpkgs> { } }:
let
  k = import ./nix/kompute.nix { inherit pkgs; };
  # llama.cpp, the reference runtime for GGUF models, with its Vulkan backend:
  # it runs the distillation teacher (python/llm/teacher.c links libllama).
  llama-cpp = pkgs.llama-cpp.override { vulkanSupport = true; };
in
pkgs.mkShell {
  # bubblewrap is the sandbox in which python/llm/judge.py runs model-written code.
  packages = [ pkgs.shaderc pkgs.uv k.python llama-cpp pkgs.bubblewrap ];

  # Headers and libraries for the native code: the Lean FFI shims (Lake
  # compiles and links them) and python/llm/teacher.c.
  buildInputs = [ k.kompute k.fmtStatic pkgs.vulkan-loader pkgs.vulkan-headers llama-cpp ];

  # uv manages the Python project, using this interpreter (the one `kp` is
  # built against); interpreters uv downloads itself don't run on NixOS.
  UV_PYTHON = "${k.python}/bin/python3";
  UV_PYTHON_DOWNLOADS = "never";

  # `kp` comes from Nix rather than PyPI: it links the Vulkan loader and
  # carries our OpMemoryBarrier patch (see nix/kompute.nix).
  PYTHONPATH = "${k.kp}/${k.python.sitePackages}";

  # Wheels from PyPI (numpy, later torch) expect libstdc++ & co. on the
  # default library path, which NixOS doesn't have.
  # Pango, HarfBuzz and fontconfig are for WeasyPrint, which sets the book's PDF.
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.glib pkgs.pango pkgs.harfbuzz pkgs.fontconfig.lib
  ];
}
