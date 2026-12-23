#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "har.h"
#include "lease.h"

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
    for (unsigned i = 0; i < 9; ++i) {
        unsigned wanted = lengths[i];
        if (schedule == HAR_RECOMPUTE && (i == DW1 || i == PW1)) wanted = 317 * (wanted / 128);
        assert(hits[i] == wanted);
    }
    assert(r.used == n);
    unsigned a = m->a, b = m->b;
    unsigned macs = 128*(30+6*a) + 64*(5*a+a*b+3*b+b*b) + 32*b + 192;
    if (schedule == HAR_RECOMPUTE) macs += 189 * (30 + 6 * a);
    assert(macs == r.macs);
    const unsigned sizes[4][4] = {
        {2048, 192, 160, 144}, {4096, 288, 240, 192},
        {6144, 384, 320, 224}, {8192, 544, 448, 320}
    };
    assert(n == sizes[a / 8 - 1][schedule]);
    int label = 0;
    for (int k = 0; k < 6; ++k) {
        assert(r.logits[k] == logit(k));
        if (logit(k) > logit(label)) label = k;
    }
    assert(r.label == label);
    for (unsigned i = 0; i < sizeof arena; ++i)
        if (i < 16 || i >= n + 16) assert(arena[i] == 0x55);
}

static void safety(HarModel *m) {
    static HarPool pool;
    har_init(&pool);
    HarLease lease, other;
    HarSchedule s;
    HarResult r;
    unsigned compact = har_required(m, HAR_COMPACT), low = har_required(m, HAR_RECOMPUTE);
    const unsigned limits[] = {0, low - 1, low, low + 1, compact - 1, compact, compact + 1};
    for (unsigned k = 0; k < sizeof limits / sizeof limits[0]; ++k) {
        unsigned grant = limits[k];
        assert(har_claim(&pool, 1, grant + 15, &lease) == HAR_OK);
        assert(lease.start == 16 && lease.size == grant);
        assert(har_claim(&pool, 0, 0, &other) == HAR_BUSY);
        other = lease;
        other.size++;
        assert(har_release(&other) == HAR_BAD_INPUT);
        other = lease;
        uint32_t prior = har_checksum(pool.bytes, HAR_POOL);
        HarStatus status = har_adaptive(m, &lease, (int8_t *)record, HAR_INPUT, &s, &r);
        if (grant < low) {
            assert(status == HAR_NO_FIT && r.label == -1);
            assert(prior == har_checksum(pool.bytes, HAR_POOL));
        } else {
            assert(status == HAR_OK && s == (grant < compact ? HAR_RECOMPUTE : HAR_COMPACT));
        }
        assert(har_release(&lease) == HAR_OK);
        assert(har_validate(&other) == HAR_BAD_INPUT);
        assert(har_claim(&pool, 1, grant + 15, &lease) == HAR_OK);
        assert(har_release(&other) == HAR_BAD_INPUT);
        assert(har_release(&lease) == HAR_OK);
    }
    assert(har_claim(&pool, 0, 256, &lease) == HAR_OK);
    pool.bytes[256] ^= 1;
    assert(har_release(&lease) == HAR_GUARD_FAIL);
    assert(har_claim(&pool, 0, 256, &lease) == HAR_GUARD_FAIL);
    har_init(&pool);
    pool.after[3] = 7;
    assert(har_claim(&pool, 0, 0, &lease) == HAR_GUARD_FAIL);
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
        if (!example) safety(&m);
        for (HarSchedule s = HAR_TWO_BUFFER; s <= HAR_RECOMPUTE; ++s) check(&m, s);
    }
    assert(example && fclose(f) == 0);
    printf("host PASS A=%u B=%u windows=%u model=%zu bytes\n",m.a,m.b,example,n);
    return 0;
}
