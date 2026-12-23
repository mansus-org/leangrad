# 30. Reproducible environments: Nix and uv

A project like this needs exact versions of many tools: the Vulkan loader,
glslc, Kompute, llama.cpp, a Python, and PyTorch built for ROCm.

- **Nix** builds every package from a precise recipe into its own directory
  (`/nix/store/<hash>-name`), so versions never clash, and `shell.nix`
  describes the environment that `nix-shell` builds. It uses your system's
  nixpkgs channel, so versions follow that channel; pinning nixpkgs to one
  commit would make it exactly reproducible anywhere. NixOS, the
  operating system here, is built the same way. `nix/kompute.nix` shows how to
  adjust a package: build options, a patch, a Python module.
- **uv** manages the Python project: `python/pyproject.toml` lists
  dependencies in groups (`bench`, `llm`, `test`), and `uv.lock` pins exact
  versions. PyTorch comes from pytorch.org's official ROCm index. uv is told to
  use Nix's Python, because interpreters downloaded by uv can't run on NixOS.
- Native libraries that Python wheels expect (libstdc++, zlib) are put on
  `LD_LIBRARY_PATH` by the shell, again because NixOS has no global `/usr/lib`.

## Build it: watch the hash

A Nix package is a function from inputs to a directory. Save as
`python/mine/greet.nix`:

```nix
{ pkgs ? import <nixpkgs> { }, who ? "tape" }:
pkgs.runCommand "greet" { } ''
  echo "hello, ${who}" > $out
''
```

```
$ nix-build --no-out-link python/mine/greet.nix
/nix/store/5cpmbdyiiyrgqspqk3bb3xccsqpda624-greet
$ nix-build --no-out-link python/mine/greet.nix --argstr who tape
/nix/store/5cpmbdyiiyrgqspqk3bb3xccsqpda624-greet
$ nix-build --no-out-link python/mine/greet.nix --argstr who gpu
/nix/store/fwpwipygg1f1fbbmqs1q8567kidf06as-greet
```

The name of the result is a hash of everything that went in: the script, the
shell, the compiler that built the shell. Same inputs, same path, and nothing
is built twice. Any change gives a new path, and the old one stays where it is.
So a new version can't break a program that uses the old one.

Your hashes will differ from ours, because your nixpkgs does. That is the point
made above: the recipe is exact, but `<nixpkgs>` is an input too, and this
repository doesn't pin it.

## Warm-ups

In the Python interpreter. [Answers](answers.md#chapter-30).

- **I1.** Nix names a path after a hash of everything that went into it. Compare the
  first characters of `hashlib.sha256(b"hello").hexdigest()` with those for
  `b"hello "`. Why is that useful for a build tool?

## Exercises

1. Run `nix-store --query --requisites` on one of the paths above. What does a
   one-line text file depend on, and why?
2. Pin nixpkgs in `greet.nix` to one commit, following the guide below. Do two
   machines now agree on the hash?
3. Delete `python/.venv` and run `uv sync` again. How long does it take, and
   where did the files come from?

## Further reading

- Dolstra, *The Purely Functional Software Deployment Model*, PhD thesis, Utrecht University, 2006. The idea behind Nix. <https://edolstra.github.io/pubs/phd-thesis.pdf>
- nix.dev, "Towards reproducibility: pinning Nixpkgs": the one step that makes a shell exactly reproducible. <https://nix.dev/tutorials/first-steps/towards-reproducibility-pinning-nixpkgs>
- uv documentation, "Managing dependencies": dependency groups and the lockfile. <https://docs.astral.sh/uv/concepts/projects/dependencies/>
- NixOS Wiki, "Python quickstart using uv": why uv's downloaded Pythons don't run on NixOS. <https://wiki.nixos.org/wiki/Python_quickstart_using_uv>
- PyTorch, "Start Locally": the official wheels, including ROCm. <https://pytorch.org/get-started/locally/>
