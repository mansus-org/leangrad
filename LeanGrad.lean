module

-- LeanGrad: tensor autodiff on a tape, run on the CPU or (through Vulkan) the GPU.
-- The course: docs/README.md; the book: docs/book.md.

public import LeanGrad.Tape
public import LeanGrad.Autodiff
public import LeanGrad.Cpu
public import LeanGrad.GradCheck
public import LeanGrad.Transformer
public import LeanGrad.Gpu.Plan
public import LeanGrad.Gpu.Backend
public import LeanGrad.Gpu.Fusion
public import LeanGrad.Gpu.Vulkan
public import LeanGrad.Gpu.Kompute
