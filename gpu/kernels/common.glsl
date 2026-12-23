// common.glsl: what every kernel in this directory shares. Each kernel file
// starts with `#version 450` and then `#include "common.glsl"`.
//
// A KERNEL, FROM FIRST PRINCIPLES
//
// A kernel is a function the GPU runs many times in parallel, once per
// *thread* (also called an *invocation*). The host (CPU code) launches a
// grid of *workgroups*, each of `local_size_x` threads. Every thread runs the
// same `main()`, and finds out which piece of work is its own from built-in
// variables:
//
//   gl_GlobalInvocationID.x   this thread's index in the whole launch
//                             (= workgroup index * workgroup size + local index)
//   gl_LocalInvocationID.x    its index inside its workgroup
//   gl_WorkGroupID.x          its workgroup's index
//   gl_NumWorkGroups.x        how many workgroups were launched
//
// HOW THE HOST TALKS TO A KERNEL
//
// Buffers: arrays in GPU memory, attached to numbered *bindings*. Binding 0 is
// always the output, declared here as `o[]`. The inputs follow in the order
// the host lists them (`Dispatch.buffers` in LeanGrad/Gpu/Plan.lean); each
// kernel declares the ones it reads.
//
// Push constants: 16 bytes of small arguments recorded with each launch, read
// as `pc.m`, `pc.n`, `pc.k`, `pc.u`. Their meaning is up to each kernel (see
// each file's header). A float argument travels as the raw bits of `u`; read
// it with `C`. All kernels share this one layout so the C runtime
// (gpu/tape_vk.c) can launch any of them the same way.

layout(push_constant) uniform Push { uint m; uint n; uint k; uint u; } pc;
#define C uintBitsToFloat(pc.u)

// (A kernel that must also READ binding 0, like decode_block.comp, defines
// NO_OUTPUT_BINDING before the include and declares it itself.)
#ifndef NO_OUTPUT_BINDING
layout(set = 0, binding = 0) writeonly buffer Out { float o[]; };
#endif
