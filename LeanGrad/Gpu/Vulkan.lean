module

public import LeanGrad.Gpu.Backend

-- Chapter 11 (docs/11-a-vulkan-runtime.md): the direct Vulkan backend: gpu/tape_vk.c
-- through gpu/lean_vk.c, no framework.
--
-- Buffers are host-mapped (device-local when the GPU allows, as on integrated
-- GPUs), so there is nothing to upload or download: the host writes and reads
-- the very buffers the kernels use. Barriers go in only between dependency
-- levels of the plan.
--
-- HOW LEAN CALLS C (the FFI, "foreign function interface")
--
-- * `opaque DevicePointed : NonemptyType` + `def Device := DevicePointed.type`
--   declares a type Lean knows nothing about: a handle to a C object. (The
--   `Nonempty` instance is a technicality: Lean wants to know a value of the
--   type could exist.)
-- * `@[extern "lg_vk_device_open"] opaque Device.new ... : IO Device` declares
--   a function with no Lean body: calls jump to the C function
--   `lg_vk_device_open` in gpu/lean_vk.c, which Lake compiles and links into
--   the executable (lakefile.lean).
-- * `(d : @& Device)`: a *borrowed* argument. Lean objects are reference
--   counted; `@&` promises the C side won't keep the reference, so Lean need
--   not increment the count around the call.
-- * `IO α`: the call has side effects and can fail; the C side returns either
--   a value or an error message, which becomes an exception in Lean.

public section

namespace LeanGrad.Vulkan

opaque DevicePointed : NonemptyType
/-- A Vulkan device with one compute queue. -/
def Device : Type := DevicePointed.type
instance : Nonempty Device := DevicePointed.property

opaque ProgramPointed : NonemptyType
/-- Host-mapped buffers plus one recorded command buffer. -/
def Program : Type := ProgramPointed.type
instance : Nonempty Program := ProgramPointed.property

/-- Open a physical device by index (as listed by `vulkaninfo --summary`). -/
@[extern "lg_vk_device_open"]
opaque Device.new (index : UInt32) : IO Device

@[extern "lg_vk_device_name"]
opaque Device.name (d : @& Device) : IO String

/-- Zero-filled float32 buffers, one per entry of `sizes`, and an empty recording. -/
@[extern "lg_vk_program_new"]
opaque Program.new (d : @& Device) (sizes : @& Array UInt32) : IO Program

/-- Record: dispatch `kernel`, specialized with `spec`, over buffers `ids` (output first). -/
@[extern "lg_vk_program_dispatch"]
opaque Program.dispatch (p : @& Program) (kernel : @& String) (spec ids push : @& Array UInt32)
    (groups : UInt32) : IO Unit

/-- Submit the recording and wait (the first run ends the recording). -/
@[extern "lg_vk_program_run"]
opaque Program.run (p : @& Program) : IO Unit

/-- Copy values into a buffer (float64 → float32). -/
@[extern "lg_vk_program_write"]
opaque Program.write (p : @& Program) (id : UInt32) (data : @& FloatArray) : IO Unit

/-- Copy a buffer's values out (float32 → float64). -/
@[extern "lg_vk_program_read"]
opaque Program.read (p : @& Program) (id : UInt32) : IO FloatArray

/-- Dispatches and barriers recorded so far. -/
@[extern "lg_vk_program_stats"]
opaque Program.stats (p : @& Program) : IO (UInt32 × UInt32)

/-- Vulkan device `index`, driven directly: the `Backend` interface
(Backend.lean) implemented with the functions above. -/
def backend (index : Nat) : IO Gpu.Backend := do
  let dev ← Device.new index.toUInt32
  let program (sizes : Array Nat) (_perRun : Array Nat) : IO Gpu.Program := do
    let p ← Program.new dev (sizes.map (·.toUInt32))
    return {
      dispatch := fun d =>
        p.dispatch d.kernel d.spec (d.buffers.map (·.toUInt32)) d.push d.groups.toUInt32
      finish := fun _ => pure ()  -- host-mapped: nothing to download
      write := fun i x => p.write i.toUInt32 x
      read := fun i => p.read i.toUInt32
      run := p.run
      stats := do
        let (d, b) ← p.stats
        return (d.toNat, b.toNat)
    }
  return {
    name := "vulkan"
    device := (← dev.name)
    subgroupSize := (← Gpu.probeSubgroupSize program)
    program
  }

end LeanGrad.Vulkan

end
