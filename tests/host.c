#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "har.h"

static _Alignas(16) int8_t arena[HAR_POOL + 32];
static uint8_t blob[10241], record[24576];
static const uint8_t *expected[9];
static unsigned lengths[9], hits[9], example;
static size_t stride;

static void dimensions(unsigned a, unsigned b) {
    const unsigned sizes[9] = {768, 128*a, 64*a, 64*b, 64*b, 64*b, 32, 6, b};
    const unsigned order[9] = {OUT, DW1, PW1, DW2, PW2, RDW, RPW, POOL, FC1};
    stride = HAR_INPUT;
    for (unsigned i = 0; i < 9; ++i) {
        unsigned id = order[i];
        lengths[id] = sizes[id];
        expected[id] = record + stride;
        stride += (id == OUT ? 2 : 1) * sizes[id];
    }
    assert(stride <= sizeof record);
}

static int logit(unsigned k) {
    const uint8_t *p = expected[OUT] + 2 * k;
    return p[0] + (int)(int8_t)p[1] * 256;
}

void har_trace(HarLayerId id, unsigned index, int actual) {
    assert(id <= POOL && index < lengths[id]);
    int wanted = id == OUT ? logit(index) : expected[id][index];
    if (wanted != actual) {
        fprintf(stderr, "window %u layer %u index %u: expected %d, got %d\n",
                example, id, index, wanted, actual);
        abort();
    }
    ++hits[id];
}

static void fields(void) {
    for (unsigned bits = 4; bits <= 8; bits += 2) {
        unsigned sign = 1u << (bits - 1);
        for (unsigned i = 0; i < 4; ++i) {
            for (unsigned v = 0; v < 2 * sign; ++v) {
                /* Allocate exactly enough bytes, so a final off-by-one trips ASan. */
                size_t size = ((i + 1) * bits + 7) / 8;
                uint8_t *p = calloc(size, 1);
                assert(p);
                for (unsigned k = 0; k < bits; ++k)
                    p[(i * bits + k) >> 3] |= ((v >> k) & 1u) << ((i * bits + k) & 7);
                assert(har_field(p, i, bits) == (int)v - (v >= sign ? (int)(2 * sign) : 0));
                free(p);
            }
        }
    }
}

static void check(HarModel *m, HarSchedule schedule) {
    unsigned n = har_required(m, schedule);
    int8_t *work = arena + 16;
    HarResult r = {.label = 4, .logits = {7}};
    const int8_t *x = (int8_t *)record;
    memset(arena, 0x55, sizeof arena);
    assert(har_run(m,schedule,x,HAR_INPUT,work,n-1,&r) == HAR_NO_FIT);
    assert(r.status == HAR_NO_FIT && r.label == -1 && r.logits[0] == 0);
    assert(har_run(m,schedule,x,HAR_INPUT,work+1,n,&r) == HAR_BAD_INPUT);
    assert(har_run(m,schedule,x,HAR_INPUT-1,work,n,&r) == HAR_BAD_INPUT);
    for (unsigned i = 0; i < sizeof arena; ++i) assert(arena[i] == 0x55);
    memset(hits, 0, sizeof hits);
    assert(har_run(m,schedule,x,HAR_INPUT,work,n+(example%2),&r) == HAR_OK);
    for (unsigned i = 0; i < 9; ++i) assert(hits[i] == lengths[i]);
    assert(r.used == n);
    unsigned a = m->a, b = m->b;
    unsigned macs = 128*(30+6*a) + 64*(5*a+a*b+3*b+b*b) + 32*b + 192;
    assert(macs == r.macs);
    int label = 0;
    for (int k = 0; k < 6; ++k) {
        assert(r.logits[k] == logit(k));
        if (logit(k) > logit(label)) label = k;
    }
    assert(r.label == label);
    for (unsigned i = 0; i < sizeof arena; ++i)
        if (i < 16 || i >= n + 16) assert(arena[i] == 0x55);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    fields();
    FILE *f = fopen(argv[1], "rb");
    assert(f);
    uint8_t *data = blob + 1;  /* deliberately unaligned */
    size_t n = fread(data, 1, sizeof blob - 1, f);
    assert(feof(f) && fclose(f) == 0 && n > 144);
    HarModel m;
    assert(har_open(&m, data, n-1) == HAR_BAD_MODEL);
    data[144] ^= 1;
    assert(har_open(&m, data, n) == HAR_BAD_MODEL && !m.valid);
    data[144] ^= 1;
    assert(har_open(&m, data, n) == HAR_OK);
    dimensions(m.a,m.b);
    f = fopen(argv[2], "rb");
    assert(f);
    for (example = 0;; ++example) {
        size_t got = fread(record, 1, stride, f);
        if (!got && feof(f)) break;
        assert(got == stride);
        check(&m, HAR_TWO_BUFFER);
    }
    assert(example && fclose(f) == 0);
    printf("host PASS A=%u B=%u windows=%u model=%zu bytes\n",m.a,m.b,example,n);
    return 0;
}
