// tape_vk: run a tape's kernels on Vulkan directly, no framework.
// Chapter 11 (docs/11-a-vulkan-runtime.md).
//
// THE BIG PICTURE. A GPU is a separate processor with thousands of simple
// threads. The CPU doesn't call GPU functions directly: it *records* work
// (kernel launches, called dispatches) into a command buffer, *submits* the
// buffer to a queue, and waits for the GPU to signal that it is done. Vulkan
// is the standard, vendor-neutral API for doing exactly that; this file is
// the smallest runtime on top of it that can run our tapes.
//
// HOW TO USE IT
//
//     tvk_device* dev;   tvk_device_open(0, &dev);
//     tvk_program* p;    tvk_program_new(dev, count, sizes, &p);   // buffers
//     tvk_program_dispatch(p, "add", NULL, 0, ids, 3, push, groups);  // record ...
//     ... more dispatches ...
//     float* x = tvk_program_data(p, 0);  // write inputs straight into a buffer
//     tvk_program_run(p);                 // submit, wait; then read results the same way
//     ... write new inputs, run again: the recording is replayed ...
//     tvk_program_free(p);  tvk_device_close(dev);
//
// WHAT A PROGRAM OWNS. One float32 buffer per tape buffer, mapped into host
// memory (device-local when the GPU offers mappable device memory, as
// integrated GPUs do), and one command buffer: dispatches are recorded once,
// in the order given, and replayed by every run. A barrier goes in only where
// a dispatch touches a buffer written since the previous barrier, so a tape
// sorted by dependency level gets one barrier per level.
//
// The kernels are compiled in (gpu/kernels/, looked up by name; see
// lakefile.lean). Every int-returning function returns 0 on success; on
// failure, the message is in tvk_last_error(). Used by Lean (gpu/lean_vk.c)
// and Python (python/src/leangrad/gpu/vulkan.py, through ctypes).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tvk_device tvk_device;
typedef struct tvk_program tvk_program;

const char* tvk_last_error(void);

// Open physical device `index`, in vkEnumeratePhysicalDevices order.
int tvk_device_open(uint32_t index, tvk_device** out);
const char* tvk_device_name(const tvk_device* d);
// Free every program of the device first.
void tvk_device_close(tvk_device* d);

// Zero-filled buffers of `sizes[i]` floats, and an empty recording.
int tvk_program_new(tvk_device* d, uint32_t count, const uint32_t* sizes, tvk_program** out);
// Record a dispatch of `kernel`, specialized with constants spec[0..nspec)
// (constant_id i = spec[i]; nspec = 0 for none), over buffers ids[0..n)
// (output first, n <= 8), with push constants {m, n, k, u} and `groups`
// workgroups.
int tvk_program_dispatch(tvk_program* p, const char* kernel, const uint32_t* spec, uint32_t nspec,
                         const uint32_t* ids, uint32_t n, const uint32_t push[4], uint32_t groups);
// Submit the recording and wait for it (the first run ends recording).
int tvk_program_run(tvk_program* p);
// Host view of a buffer: write inputs before `run`, read results after it.
float* tvk_program_data(tvk_program* p, uint32_t id);
uint32_t tvk_program_size(const tvk_program* p, uint32_t id);
void tvk_program_stats(const tvk_program* p, uint32_t* dispatches, uint32_t* barriers);
void tvk_program_free(tvk_program* p);

#ifdef __cplusplus
}
#endif
