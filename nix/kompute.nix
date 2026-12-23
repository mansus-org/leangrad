# Kompute, built twice from the same source:
#   kompute: static library + headers, linked into the Lean FFI shim
#   kp:      Kompute's Python module, used by the Python package
{ pkgs ? import <nixpkgs> { } }:
rec {
  python = pkgs.python3;

  # Kompute formats its exception messages with fmt. A static, position-independent
  # copy can be linked into our shared library, so that library carries no libstdc++.
  fmtStatic = pkgs.fmt.overrideAttrs (old: {
    cmakeFlags = (old.cmakeFlags or [ ]) ++ [
      "-DBUILD_SHARED_LIBS=OFF"
      "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    ];
    doCheck = false;
  });

  kompute = (pkgs.kompute.override { fmt = fmtStatic; }).overrideAttrs (old: {
    cmakeFlags = old.cmakeFlags ++ [
      # nixpkgs passes KOMPUTE_OPT_LOG_LEVEL_DISABLED, which 0.9.0 ignores:
      # without this every Vulkan call logs at info level.
      "-DKOMPUTE_OPT_LOG_LEVEL=Off"
      "-DKOMPUTE_OPT_USE_SPDLOG=OFF"
      "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    ];
  });

  kp = python.pkgs.toPythonModule (kompute.overrideAttrs (old: {
    pname = "kp";
    patches = (old.patches or [ ]) ++ [ ./kp-memory-barrier.patch ];
    nativeBuildInputs = old.nativeBuildInputs ++ [ python ];
    buildInputs = (old.buildInputs or [ ]) ++ [ python python.pkgs.pybind11 ];
    # Kompute's install rules re-export pybind11's CMake target, which nixpkgs'
    # pybind11 lacks; we only need the module, so skip them and copy it ourselves.
    cmakeFlags = old.cmakeFlags ++ [
      "-DKOMPUTE_OPT_BUILD_PYTHON=ON"
      "-DKOMPUTE_OPT_INSTALL=OFF"
    ];
    installPhase = ''
      runHook preInstall
      install -Dm755 -t $out/${python.sitePackages} lib/kp*.so
      runHook postInstall
    '';
  }));
}
