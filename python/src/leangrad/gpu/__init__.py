"""Running tapes on the GPU through Vulkan (chapters 11 to 15, docs/).

    plan       lower a tape to buffers and dispatches             (LeanGrad/Gpu/Plan.lean)
    fusion     find row-local regions, compile their row programs (LeanGrad/Gpu/Fusion.lean)
    backend    the backend interface; Compiled: record once, run  (LeanGrad/Gpu/Backend.lean)
    vulkan     direct Vulkan backend: the C runtime gpu/tape_vk.c  (LeanGrad/Gpu/Vulkan.lean)
    kompute    Kompute backend (`kp`)                             (LeanGrad/Gpu/Kompute.lean)

Backends are imported on demand: `vulkan` needs `lake build tape_vk`, `kompute`
needs `kp` from the Nix shell and the SPIR-V from `lake build spirv`.
"""
