module

public import LeanGrad.Gpu.Backend

-- Chapter 11 (docs/11-a-vulkan-runtime.md): the Kompute backend, for comparison with the
-- direct one (Vulkan.lean).
--
-- Kompute (github.com/KomputeProject/kompute) is a C++ library that wraps
-- Vulkan compute. In its terms every buffer is a kp::Tensor (device memory
-- plus a host "staging" copy that must be synced explicitly), a recording is
-- a kp::Sequence, and each dispatch is followed by a barrier. It is easier to
-- start with than raw Vulkan, and slower on small problems (docs/11-a-vulkan-runtime.md
-- has the numbers).
--
-- The FFI works as explained in Vulkan.lean; the C++ side is
-- gpu/lean_kompute.cpp, linked with Kompute into its own shared library
-- (lakefile.lean explains why it must be separate).

public section

namespace LeanGrad.Kompute

opaque ManagerPointed : NonemptyType
/-- A Vulkan device opened through Kompute. -/
def Manager : Type := ManagerPointed.type
instance : Nonempty Manager := ManagerPointed.property

opaque ProgramPointed : NonemptyType
/-- Tensors plus a recorded command sequence. -/
def Program : Type := ProgramPointed.type
instance : Nonempty Program := ProgramPointed.property

/-- Open a physical device by index (as listed by `vulkaninfo --summary`). -/
@[extern "lg_kp_manager_new"]
opaque Manager.new (device : UInt32) : IO Manager

@[extern "lg_kp_manager_device_name"]
opaque Manager.deviceName (m : @& Manager) : IO String

/-- Zero-filled float32 tensors, one per entry of `sizes`, and an empty sequence. -/
@[extern "lg_kp_program_new"]
opaque Program.new (m : @& Manager) (sizes : @& Array UInt32) : IO Program

/-- Record: copy these tensors from host to device. -/
@[extern "lg_kp_program_upload"]
opaque Program.upload (p : @& Program) (ids : @& Array UInt32) : IO Unit

/-- Copy these tensors from host to device now, outside the recording. -/
@[extern "lg_kp_program_sync"]
opaque Program.sync (p : @& Program) (ids : @& Array UInt32) : IO Unit

/-- Record: dispatch `kernel`, specialized with `spec`, over the tensors `ids`
(output first), then a barrier. -/
@[extern "lg_kp_program_dispatch"]
opaque Program.dispatch (p : @& Program) (kernel : @& String) (spec ids push : @& Array UInt32)
    (groups : UInt32) : IO Unit

/-- Record: copy these tensors from device to host. -/
@[extern "lg_kp_program_download"]
opaque Program.download (p : @& Program) (ids : @& Array UInt32) : IO Unit

/-- Submit everything recorded and wait for it to finish. -/
@[extern "lg_kp_program_run"]
opaque Program.run (p : @& Program) : IO Unit

/-- Set a tensor's host copy. -/
@[extern "lg_kp_program_write"]
opaque Program.write (p : @& Program) (id : UInt32) (data : @& FloatArray) : IO Unit

/-- Read a tensor's host copy (filled by the last `run`, if downloaded). -/
@[extern "lg_kp_program_read"]
opaque Program.read (p : @& Program) (id : UInt32) : IO FloatArray

private def ids (xs : Array Nat) : Array UInt32 := xs.map (·.toUInt32)

/-- Kompute on Vulkan device `index`. `perRun` buffers are uploaded at the start
of every run; the others are uploaded as soon as they are written. -/
def backend (index : Nat) : IO Gpu.Backend := do
  let mgr ← Manager.new index.toUInt32
  let program (sizes perRun : Array Nat) : IO Gpu.Program := do
    let p ← Program.new mgr (ids sizes)
    unless perRun.isEmpty do p.upload (ids perRun)  -- Kompute rejects an empty sync
    let recorded ← IO.mkRef 0
    return {
      dispatch := fun d => do
        p.dispatch d.kernel d.spec (ids d.buffers) d.push d.groups.toUInt32
        recorded.modify (· + 1)
      finish := fun outputs => p.download (ids outputs)
      write := fun i x => do
        p.write i.toUInt32 x
        unless perRun.contains i do p.sync #[i.toUInt32]
      read := fun i => p.read i.toUInt32
      run := p.run
      stats := do
        let n ← recorded.get
        return (n, n)
    }
  return {
    name := "kompute"
    device := (← mgr.deviceName)
    subgroupSize := (← Gpu.probeSubgroupSize program)
    program
  }

end LeanGrad.Kompute

end
