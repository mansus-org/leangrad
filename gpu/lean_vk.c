// Lean <-> tape_vk bridge (plain C: no C++ runtime involved). Chapter 11.
//
// The functions here are the C side of the `@[extern "lg_vk_..."]`
// declarations in LeanGrad/Gpu/Vulkan.lean. They translate between Lean's
// values and tape_vk's C API.
//
// LEAN'S C API IN FIVE POINTS (lean/lean.h)
//
//   * Every Lean value is a `lean_object*`, reference counted: lean_inc adds
//     a reference, lean_dec drops one (and frees the object at zero).
//   * `b_lean_obj_arg` is a *borrowed* argument (`@&` in Lean): we may use it
//     during the call but must not keep it or drop it. `lean_obj_arg` is
//     *owned*: the callee is responsible for it.
//   * A C object can be wrapped as an "external" Lean object, with a class
//     that says how to free it (`finalize`) when Lean's count reaches zero.
//     That is how Lean holds a tvk_device* or tvk_program*.
//   * An `IO α` function returns either lean_io_result_mk_ok(value) or
//     lean_io_result_mk_error(error); the error becomes a Lean exception.
//   * Scalars like UInt32 arrive unboxed (plain uint32_t); arrays are
//     lean_object* that we read with lean_array_size / lean_array_get_core.
//
// Lean sees two opaque handles, Device and Program. A Program keeps its
// Device alive (an owned reference in program_box), since its buffers and
// pipelines belong to that device.
#include <lean/lean.h>
#include <stdlib.h>

#include "tape_vk.h"

typedef struct {
    tvk_program* program;
    lean_object* device; // owned reference: the device outlives the program
} program_box;

// Our external objects hold no Lean objects that Lean's traversals need to visit.
static void no_foreach(void* p, b_lean_obj_arg f) {
    (void)p;
    (void)f;
}

static void device_finalize(void* d) { tvk_device_close(d); }

static void program_finalize(void* b) {
    program_box* box = b;
    tvk_program_free(box->program);
    lean_dec(box->device);
    free(box);
}

static lean_external_class* device_class(void) {
    static lean_external_class* c = NULL;
    if (!c) c = lean_register_external_class(device_finalize, no_foreach);
    return c;
}

static lean_external_class* program_class(void) {
    static lean_external_class* c = NULL;
    if (!c) c = lean_register_external_class(program_finalize, no_foreach);
    return c;
}

static tvk_program* program_of(b_lean_obj_arg p) {
    return ((program_box*)lean_get_external_data(p))->program;
}

static lean_obj_res io_error(const char* msg) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

static lean_obj_res io_unit(void) { return lean_io_result_mk_ok(lean_box(0)); }

// Copy an `Array UInt32` into `out` (at most `cap` entries); returns its size.
static size_t uint32s(b_lean_obj_arg xs, uint32_t* out, size_t cap) {
    size_t n = lean_array_size(xs);
    for (size_t i = 0; i < n && i < cap; i++) out[i] = lean_unbox_uint32(lean_array_get_core(xs, i));
    return n;
}

LEAN_EXPORT lean_obj_res lg_vk_device_open(uint32_t index, lean_obj_arg w) {
    (void)w;
    tvk_device* d;
    if (tvk_device_open(index, &d)) return io_error(tvk_last_error());
    return lean_io_result_mk_ok(lean_alloc_external(device_class(), d));
}

LEAN_EXPORT lean_obj_res lg_vk_device_name(b_lean_obj_arg d, lean_obj_arg w) {
    (void)w;
    return lean_io_result_mk_ok(lean_mk_string(tvk_device_name(lean_get_external_data(d))));
}

LEAN_EXPORT lean_obj_res lg_vk_program_new(b_lean_obj_arg d, b_lean_obj_arg sizes, lean_obj_arg w) {
    (void)w;
    size_t n = lean_array_size(sizes);
    uint32_t* s = malloc((n ? n : 1) * sizeof *s);
    program_box* box = malloc(sizeof *box);
    if (!s || !box) {
        free(s);
        free(box);
        return io_error("out of memory");
    }
    uint32s(sizes, s, n);
    int rc = tvk_program_new(lean_get_external_data(d), (uint32_t)n, s, &box->program);
    free(s);
    if (rc) {
        free(box);
        return io_error(tvk_last_error());
    }
    lean_inc(d);
    box->device = d;
    return lean_io_result_mk_ok(lean_alloc_external(program_class(), box));
}

LEAN_EXPORT lean_obj_res lg_vk_program_dispatch(b_lean_obj_arg p, b_lean_obj_arg kernel,
                                                b_lean_obj_arg spec, b_lean_obj_arg ids,
                                                b_lean_obj_arg push, uint32_t groups,
                                                lean_obj_arg w) {
    (void)w;
    uint32_t buffers[8], constants[4] = { 0, 0, 0, 0 }, specialization[64];
    size_t n = uint32s(ids, buffers, 8);
    if (n > 8) return io_error("a dispatch takes 1 to 8 buffers");
    size_t nspec = uint32s(spec, specialization, 64);
    if (nspec > 64) return io_error("at most 64 specialization constants");
    uint32s(push, constants, 4);
    if (tvk_program_dispatch(program_of(p), lean_string_cstr(kernel), specialization,
                             (uint32_t)nspec, buffers, (uint32_t)n, constants, groups))
        return io_error(tvk_last_error());
    return io_unit();
}

LEAN_EXPORT lean_obj_res lg_vk_program_run(b_lean_obj_arg p, lean_obj_arg w) {
    (void)w;
    if (tvk_program_run(program_of(p))) return io_error(tvk_last_error());
    return io_unit();
}

// Host side of a buffer: float64 in Lean, float32 on the device.
LEAN_EXPORT lean_obj_res lg_vk_program_write(b_lean_obj_arg p, uint32_t id, b_lean_obj_arg data,
                                             lean_obj_arg w) {
    (void)w;
    tvk_program* prog = program_of(p);
    float* dst = tvk_program_data(prog, id);
    size_t n = lean_sarray_size(data);
    if (!dst) return io_error("no such buffer");
    if (n != tvk_program_size(prog, id)) return io_error("write: size mismatch");
    const double* src = lean_float_array_cptr(data);
    for (size_t i = 0; i < n; i++) dst[i] = (float)src[i];
    return io_unit();
}

LEAN_EXPORT lean_obj_res lg_vk_program_read(b_lean_obj_arg p, uint32_t id, lean_obj_arg w) {
    (void)w;
    tvk_program* prog = program_of(p);
    const float* src = tvk_program_data(prog, id);
    if (!src) return io_error("no such buffer");
    size_t n = tvk_program_size(prog, id);
    lean_object* out = lean_alloc_sarray(sizeof(double), n, n);
    double* dst = lean_float_array_cptr(out);
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
    return lean_io_result_mk_ok(out);
}

LEAN_EXPORT lean_obj_res lg_vk_program_stats(b_lean_obj_arg p, lean_obj_arg w) {
    (void)w;
    uint32_t dispatches, barriers;
    tvk_program_stats(program_of(p), &dispatches, &barriers);
    lean_object* pair = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(pair, 0, lean_box_uint32(dispatches));
    lean_ctor_set(pair, 1, lean_box_uint32(barriers));
    return lean_io_result_mk_ok(pair);
}
