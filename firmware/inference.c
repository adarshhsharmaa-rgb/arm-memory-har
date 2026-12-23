#include "har.h"

#ifdef HAR_TRACE
#define TRACE(layer, i, v) har_trace(layer, i, v)
#else
#define TRACE(layer, i, v) ((void)0)
#endif

#define UNIT INT64_C(16777216)

typedef struct {
    const HarModel *model;
    HarResult *out;
} Call;

/* Byte loads also work with an unaligned blob. Decode signed values explicitly. */
static int32_t parameter(const uint8_t *p, unsigned k) {
    p += 4 * k;
    uint32_t u = p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return u <= INT32_MAX ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
}

static int finish(Call *call, HarLayerId id, unsigned t, unsigned channel, int32_t acc, int skip) {
    const HarLayer *op = &call->model->layer[id];
    call->out->macs += op->cols;
    const int64_t prod = (int64_t)acc * parameter(op->mult, channel) + skip * UNIT;
    const int64_t mag = ((prod < 0 ? -prod : prod) + UNIT / 2) >> 24;
    int64_t q = prod < 0 ? -mag : mag;
    if (id == OUT) {
        if (q < INT16_MIN || q > INT16_MAX) {
            ++call->out->saturations;
            q = q < 0 ? INT16_MIN : INT16_MAX;
        }
    } else {
        q = q < 0 ? 0 : q > 127 ? 127 : q;
    }
    (void)t;
    TRACE(id, t * op->rows + channel, (int)q);
    return (int)q;
}

/* One output channel of a pointwise convolution or a dense layer. */
static int dot(Call *call, HarLayerId id, unsigned t, unsigned k, const int8_t *src, int skip) {
    const HarLayer *op = &call->model->layer[id];
    int32_t acc = parameter(op->bias, k);
    for (unsigned c = 0; c < op->cols; ++c)
        acc += src[c] * har_field(op->weight, k * op->cols + c, op->bits);
    return finish(call, id, t, k, acc, skip);
}

static void point(Call *call, HarLayerId id, unsigned t, const int8_t *src, int8_t *dst) {
    for (unsigned k = 0; k < call->model->layer[id].rows; ++k)
        dst[k] = (int8_t)dot(call, id, t, k, src, id == RPW ? dst[k] : 0);
}

/* Padding is applied to the completed input of this specific operation. */
static void depth(Call *call, HarLayerId id, unsigned t, const int8_t *src, unsigned ring,
                  int8_t *dst) {
    const HarLayer *op = &call->model->layer[id];
    const int first = id == DW2 ? 2 * (int)t - 1 : (int)t - (int)op->cols / 2;
    const int limit = id == RDW ? 64 : 128;
    for (unsigned c = 0; c < op->rows; ++c) {
        int32_t acc = parameter(op->bias, c);
        for (unsigned k = 0; k < op->cols; ++k) {
            const int row = first + (int)k;
            int x = row < 0 || row >= limit ? 0 : src[((unsigned)row % ring) * op->rows + c];
            acc += x * har_field(op->weight, c * op->cols + k, op->bits);
        }
        dst[c] = (int8_t)finish(call, id, t, c, acc, 0);
    }
}

static int8_t average(unsigned sum, unsigned c) {
    int8_t q = (int8_t)((sum + 32) >> 6);
    (void)c;
    TRACE(POOL, c, q);
    return q;
}

static void classify(Call *call, const int8_t *pooled, int8_t *hidden) {
    point(call, FC1, 0, pooled, hidden);
    HarResult *r = call->out;
    r->label = 0;
    for (unsigned k = 0; k < HAR_CLASSES; ++k) {
        r->logits[k] = (int16_t)dot(call, OUT, 0, k, hidden, 0);
        if (r->logits[k] > r->logits[r->label]) r->label = (int)k;
    }
}

static void two_buffer(Call *call, const int8_t *x, int8_t *even) {
    const unsigned a = call->model->a, b = call->model->b;
    int8_t *odd = even + 128 * a;
    for (unsigned t = 0; t < 128; ++t) depth(call, DW1, t, x, 128, even + t * 6);
    for (unsigned t = 0; t < 128; ++t) point(call, PW1, t, even + t * 6, odd + t * a);
    for (unsigned t = 0; t < 64; ++t) depth(call, DW2, t, odd, 128, even + t * a);
    for (unsigned t = 0; t < 64; ++t) point(call, PW2, t, even + t * a, odd + t * b);
    for (unsigned t = 0; t < 64; ++t) depth(call, RDW, t, odd, 64, even + t * b);
    for (unsigned t = 0; t < 64; ++t) point(call, RPW, t, even + t * b, odd + t * b);
    for (unsigned k = 0; k < b; ++k) {
        unsigned sum = 0;
        for (unsigned t = 0; t < 64; ++t) sum += (unsigned)odd[t * b + k];
        even[k] = average(sum, k);
    }
    classify(call, even, odd);
}

unsigned har_required(const HarModel *m, HarSchedule schedule) {
    if (!m || !m->valid || schedule != HAR_TWO_BUFFER) return 0;
    return 256 * m->a;
}

HarStatus har_run(const HarModel *m, HarSchedule schedule, const int8_t *input,
                  size_t length, void *scratch, size_t bytes, HarResult *r) {
    if (!r) return HAR_BAD_INPUT;
    *r = (HarResult){.status = HAR_BAD_INPUT, .label = -1};
    if (!m || !m->valid) return r->status = HAR_BAD_MODEL;
    unsigned need = har_required(m, schedule);
    if (!need || !input || length != HAR_INPUT || !scratch || ((uintptr_t)scratch & 15))
        return HAR_BAD_INPUT;
    if (bytes < need) return r->status = HAR_NO_FIT;
    for (unsigned i = 0; i < HAR_INPUT; ++i)
        if (input[i] == INT8_MIN) return HAR_BAD_INPUT;
    Call call = {m, r};
    two_buffer(&call, input, scratch);
    r->used = need;
    return r->status = HAR_OK;
}
