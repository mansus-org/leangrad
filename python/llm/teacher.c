// teacher: a GGUF model's next-token distributions, through llama.cpp's C API.
// Chapter 27 (docs/27-distilling-a-real-model.md).
//
// llama.cpp's tools print text or sample tokens; distillation needs the
// teacher's whole distribution at every position of a given text. This is
// the smallest program that gets it: load the model, run the text through it
// in one batch with an output requested at every position, and reduce each
// output row (one log-probability per vocabulary entry, ~248k for Qwen) to
// its top k entries before it reaches Python.
//
// Used from Python through ctypes (llm/teacher.py builds it). Functions that
// can fail return 0 on success; the message is in lgt_error().
#include <llama.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    struct llama_model* model;
    struct llama_context* ctx;
    const struct llama_vocab* vocab;
    int n_vocab, n_ctx;
} lgt_model;

static char error[512];

const char* lgt_error(void) { return error; }

static int fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, sizeof error, fmt, ap);
    va_end(ap);
    return -1;
}

static void quiet(enum ggml_log_level level, const char* text, void* user) {
    (void)user;
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

void lgt_close(lgt_model* t) {
    if (!t) return;
    if (t->ctx) llama_free(t->ctx);
    if (t->model) llama_model_free(t->model);
    free(t);
}

// Load `path` with every layer on the GPU and room for sequences of `n_ctx` tokens.
int lgt_open(const char* path, int n_ctx, lgt_model** out) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    lgt_model* t = calloc(1, sizeof *t);
    if (!t) return fail("out of memory");
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;  // all of them
    t->model = llama_model_load_from_file(path, mp);
    if (!t->model) {
        lgt_close(t);
        return fail("could not load %s", path);
    }
    struct llama_context_params cp = llama_context_default_params();
    // A whole sequence per llama_decode, in one micro-batch: big matrix
    // products keep the GPU busy (the default micro-batch is 512 tokens).
    cp.n_ctx = cp.n_batch = cp.n_ubatch = (uint32_t)n_ctx;
    cp.n_seq_max = 1;
    t->ctx = llama_init_from_model(t->model, cp);
    if (!t->ctx) {
        lgt_close(t);
        return fail("could not create a context of %d tokens", n_ctx);
    }
    t->vocab = llama_model_get_vocab(t->model);
    t->n_vocab = llama_vocab_n_tokens(t->vocab);
    t->n_ctx = n_ctx;
    *out = t;
    return 0;
}

int lgt_n_vocab(const lgt_model* t) { return t->n_vocab; }

// The text of token `id`, as the model's vocabulary spells it.
const char* lgt_token_text(const lgt_model* t, int id) { return llama_vocab_get_text(t->vocab, id); }

// Top k of one output row: ids and log-probabilities (log-softmax over the
// whole vocabulary), most likely first. Also the log-probability of `target`.
static void top_k(const float* logits, int n_vocab, int k, int target, int32_t* ids, float* logprobs,
                  float* target_logprob) {
    float max = logits[0];
    for (int v = 1; v < n_vocab; v++) max = logits[v] > max ? logits[v] : max;
    double total = 0;  // log-sum-exp, shifted by the max so exp never overflows
    for (int v = 0; v < n_vocab; v++) total += expf(logits[v] - max);
    float lse = max + (float)log(total);
    // Insertion into a sorted list of k: a candidate costs one comparison
    // unless it beats the current k-th best, which few do.
    int filled = 0;
    for (int v = 0; v < n_vocab; v++) {
        float x = logits[v];
        if (filled == k && x <= logprobs[k - 1]) continue;
        int i = filled < k ? filled++ : k - 1;
        while (i > 0 && logprobs[i - 1] < x) {
            logprobs[i] = logprobs[i - 1];
            ids[i] = ids[i - 1];
            i--;
        }
        logprobs[i] = x;
        ids[i] = v;
    }
    for (int i = 0; i < k; i++) logprobs[i] -= lse;
    *target_logprob = logits[target] - lse;
}

// Run tokens[0..n) from an empty context. For every position p in [first, n),
// the teacher's distribution over token p given tokens[0..p) (the output at
// position p - 1): its top k in ids/logprobs (row p - first, k entries each)
// and the log-probability of the actual token in target_logprobs.
int lgt_topk(lgt_model* t, const int32_t* tokens, int n, int first, int k, int32_t* ids,
             float* logprobs, float* target_logprobs) {
    if (n > t->n_ctx) return fail("sequence of %d tokens, context holds %d", n, t->n_ctx);
    if (first < 1 || first >= n) return fail("first = %d outside [1, %d)", first, n);
    if (k < 1 || k > t->n_vocab) return fail("k = %d", k);
    llama_memory_clear(llama_get_memory(t->ctx), true);
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int p = 0; p < n; p++) {
        batch.token[p] = tokens[p];
        batch.pos[p] = p;
        batch.n_seq_id[p] = 1;
        batch.seq_id[p][0] = 0;
        batch.logits[p] = p >= first - 1 && p < n - 1;  // outputs only where we need them
    }
    batch.n_tokens = n;
    int rc = llama_decode(t->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) return fail("llama_decode returned %d", rc);
    // Fetch the rows first (llama_get_logits_ith may reorder outputs: not for
    // threads), then reduce them in parallel: each is a pass over ~248k floats.
    int rows = n - first;
    const float** row = malloc((size_t)rows * sizeof *row);
    if (!row) return fail("out of memory");
    for (int r = 0; r < rows; r++) {
        row[r] = llama_get_logits_ith(t->ctx, first - 1 + r);
        if (!row[r]) {
            free(row);
            return fail("no logits for position %d", first - 1 + r);
        }
    }
#pragma omp parallel for schedule(dynamic, 8)
    for (int r = 0; r < rows; r++)
        top_k(row[r], t->n_vocab, k, tokens[first + r], ids + (size_t)r * k, logprobs + (size_t)r * k,
              target_logprobs + r);
    free(row);
    return 0;
}
