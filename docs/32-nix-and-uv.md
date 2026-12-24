# 32. Reproducible environments: Nix and uv

A project like this one needs exact versions of a surprising number of tools:
the Vulkan loader, glslc, Kompute, llama.cpp, a Python, and PyTorch built for
ROCm. Here is how this repository keeps them in line.

- **Nix** builds every package from a precise recipe into its own directory
  (`/nix/store/<hash>-name`), so versions never clash. `shell.nix` describes
  the environment, and `nix-shell` builds it. The recipes come from
  **nixpkgs**, Nix's collection of package recipes, in the version your
  system's channel provides, so the versions follow that channel. (Pinning
  nixpkgs to one commit would make the environment exactly reproducible
  anywhere; this repository doesn't, and the end of the chapter shows what
  that costs.) NixOS, the operating system here, is built the same way.
  `nix/kompute.nix` shows how to adjust a package: build options, a patch, a
  Python module.
- **uv** manages the Python project: `python/pyproject.toml` lists
  dependencies in groups (`bench`, `llm`, `site`, `test`), and `uv.lock` pins exact
  versions. PyTorch comes from pytorch.org's official ROCm index. uv is told to
  use Nix's Python, because interpreters downloaded by uv can't run on NixOS.
- Python wheels (prebuilt packages) expect native libraries such as libstdc++
  and zlib. The shell puts them on `LD_LIBRARY_PATH`, again because NixOS has
  no global `/usr/lib`.

## What "the same environment" means

"Install PyTorch and numpy" is a description, and next month it will describe
something different. There are three levels of saying more, each stricter than
the last:

1. **A range**: `numpy>=2.0`. It says what *should* work. This is what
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
measurement: one line of plain text beside a table, covering exactly what the
lockfile can't.

## Build it: watch the hash

A Nix package is a function from inputs to a path in the store (a directory,
usually; here, a single file), and the quickest way to believe it is to watch
one. Save as `python/mine/greet.nix`:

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
shell, even the compiler that built the shell. Same inputs, same path, and
nothing is built twice. Change anything and you get a new path, while the old
one stays exactly where it was, so a new version can't break a program that
still uses the old one. (The bill for all this safety arrives as disk space.)

Your hashes will differ from mine, because your nixpkgs does. That is the point
made above, now with evidence: the recipe is exact, but `<nixpkgs>` is an input
too, and this repository doesn't pin it.

## Warm-ups

In the Python interpreter. [Answers](answers.md#chapter-32).

- **I1.** Nix names a path after a hash of everything that went into it. Compare the
  first characters of `hashlib.sha256(b"hello").hexdigest()` with those for
  `b"hello "`. Why is that useful for a build tool?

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
