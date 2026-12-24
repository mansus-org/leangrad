# 32. Reproducible environments: Nix and uv

A project like this one needs exact versions of the Vulkan loader, glslc,
Kompute, llama.cpp, a Python, and PyTorch built for ROCm. This repository gets
them from Nix, which supplies everything down to the C library, and from uv,
which installs the Python packages on top.

**Nix** builds every package from a precise recipe into its own directory
(`/nix/store/<hash>-name`), so versions never clash. `shell.nix` describes the
environment, and `nix-shell` builds it. The recipes come from **nixpkgs**,
Nix's collection of package recipes, in the version your system's channel
provides, so the versions follow that channel. Pinning nixpkgs to one commit
would make the environment exactly reproducible anywhere. This repository
doesn't pin it, and the end of the chapter shows what that costs. (NixOS, the
operating system here, is built the same way.) When a package from
nixpkgs needs adjusting, `nix/kompute.nix` shows how: it builds Kompute twice
from the same source, once as the library the Lean engine links and once as
its Python module, and changes build options and adds a patch along the way.

**uv** manages the Python project. `python/pyproject.toml` lists dependencies
in groups (`bench`, `llm`, `site`, `test`), and `uv.lock` pins exact versions.
PyTorch comes from pytorch.org's official ROCm index. Interpreters downloaded
by uv can't run on NixOS, so `shell.nix` points uv at Nix's Python instead and
sets `UV_PYTHON_DOWNLOADS` to `never`. Python wheels (prebuilt packages) have
a similar problem: they expect native libraries such as libstdc++ and zlib in
a global `/usr/lib`, which NixOS doesn't have, so the shell puts those
libraries on `LD_LIBRARY_PATH`.

## Ranges, lockfiles and closures

"Install PyTorch and numpy" describes an environment, and next month the same
words will describe a different one. Saying more comes in levels, each stricter
than the one before:

1. **A range**: `numpy>=2`. It says what *should* work. This is what
   `pyproject.toml` holds, and it is written by hand.
2. **A lockfile**: numpy 2.x.y exactly, the exact version of everything numpy
   needs, and a hash of each file. A program (the **resolver**) found one
   combination that satisfies all the ranges at once, and wrote it down. This is
   `uv.lock`. It makes the *Python packages* the same everywhere.
3. **A closure**: also the C library, the compiler, the Vulkan loader, and
   whatever *they* need, down to the bottom. This is what Nix records.

The hashes matter as much as the versions. A version is only a name, and
nothing stops somebody from putting other contents under the same name; a hash
is computed from the contents themselves, so if one byte differs, the
installation stops.

Even level 3 stops short of the results. The same program can give slightly
different numbers on another GPU, because the additions happen in another
order (chapter 12), and the machine's driver isn't in the lockfile at all.
That is why I write down the hardware and the driver next to every
measurement. For this book that means an AMD Ryzen AI Max+ 395 with its
Radeon 8060S, and Mesa 26.1.8 (RADV) as the driver.

## Build it: watch the hash

A Nix package is a function from inputs to a path in the store (usually a
directory; here, a single file). The recipe below has two inputs, nixpkgs and a
name `who` that defaults to "tape", and its output is one line of text. Save it
as `python/mine/greet.nix`:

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
shell, even the compiler that built the shell. The first two commands print
the same path because `--argstr who tape` repeats the default, so every input
is the same, and Nix doesn't build anything twice. The third changes one
string, and the hash starts with `fwpw` instead of `5cpm`. The old path stays
exactly where it was, so a new version can't break a program that still uses
the old one; the price is disk space, since every version keeps a path of its
own.

Your hashes will differ from mine, because your nixpkgs does. The
`<nixpkgs>` on the recipe's first line is an input, like `who`, and it
means whatever version your system's channel provides. The recipe is exact,
but this repository doesn't pin that input, so two machines on different
channels build the same file to different paths.

## Warm-ups

In the Python interpreter. [Answers](answers.md#chapter-32).

- **I1.** Nix names a path after a hash of everything that went into it. Compare the
  first characters of `hashlib.sha256(b"hello").hexdigest()` with those for
  `b"hello "`, which has one extra space at the end. Why is that useful for a
  build tool?

## Exercises

1. Run `nix-store --query --requisites` on one of the paths above. What does a
   one-line text file depend on, and why?
2. Pin nixpkgs in `greet.nix` to one commit, following the nix.dev guide under
   *Further reading*. Do two machines now agree on the hash?
3. Delete `python/.venv` and run `uv sync` again. How long does it take, and
   where did the files come from?

## Further reading

- Dolstra, *The Purely Functional Software Deployment Model*, PhD thesis, Utrecht University, 2006. The idea behind Nix. <https://edolstra.github.io/pubs/phd-thesis.pdf>
- nix.dev, "Towards reproducibility: pinning Nixpkgs": the one step that makes a shell exactly reproducible. <https://nix.dev/tutorials/first-steps/towards-reproducibility-pinning-nixpkgs>
- uv documentation, "Managing dependencies": dependency groups and the lockfile. <https://docs.astral.sh/uv/concepts/projects/dependencies/>
- NixOS Wiki, "Python quickstart using uv": why uv's downloaded Pythons don't run on NixOS. <https://wiki.nixos.org/wiki/Python_quickstart_using_uv>
- PyTorch, "Start Locally": the official wheels, including ROCm. <https://pytorch.org/get-started/locally/>
