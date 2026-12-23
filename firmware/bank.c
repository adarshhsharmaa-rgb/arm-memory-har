#include "bank.h"

static unsigned u16(const uint8_t *p) {
    return p[0] | (unsigned)p[1] << 8;
}

static uint32_t u32(const uint8_t *p) {
    return u16(p) | (uint32_t)u16(p + 2) << 16;
}

static int decode_cell(const HarBank *b, unsigned value) {
    if (value == 255) return -1;
    return (int)(4 * b->ids[value / 4] + value % 4);
}

HarStatus har_bank_open(HarBank *b, const uint8_t *p, size_t bytes) {
    if (!b) return HAR_BAD_MODEL;
    *b = (HarBank){0};
    if (!p || bytes < 80 || bytes > 10240 || p[0] != 'B' || p[1] != 'N' || p[2] != 'K'
        || p[3] != '1' || p[7] || u32(p + 8) != bytes || u32(p + 12) != har_checksum(p+16, bytes-16))
        return HAR_BAD_MODEL;
    unsigned n = p[4], bins = p[5], levels = p[6];
    if (n < 1 || n > 3 || bins < 1 || bins > 3 || levels > n * 2 ||
        (n == 1 && (bins != 1 || levels)) || (n != 1 && !levels)) return HAR_BAD_MODEL;
    b->count = n;
    b->bins = bins;
    b->levels = levels;
    unsigned base = 64 + 16 * n;
    unsigned pos = (base + (bins > 1 ? 262 : 0) + levels * (2 + bins) + 15u) & ~15u;
    if (pos > bytes) return HAR_BAD_MODEL;
    if (bins > 1) {
        b->hist = p + base;
        if (u16(b->hist + 258) > u16(b->hist + 260) || u16(b->hist + 260) > 4096)
            return HAR_BAD_MODEL;
        base += 262;
    }
    b->limits = p + base;
    b->cells = b->limits + 2 * levels;
    const unsigned widths[4] = {8,16,24,32};
    for (unsigned i = 0; i < n; ++i) {
        const uint8_t *d = p + 64 + i * 16;
        unsigned length = u32(d+4), id = u16(d+8);
        HarModel *m = &b->models[i];
        if (u32(d) != pos || length > bytes-pos || id >= 12 || u16(d+14) ||
            har_open(m,p+pos,length) != HAR_OK || widths[id/3] != m->a ||
            har_required(m,HAR_COMPACT) != u16(d+10) || har_required(m,HAR_RECOMPUTE) != u16(d+12))
            return HAR_BAD_MODEL;
        for (unsigned j = 0; j < i; ++j)
            if (id/3 == b->ids[j]/3) return HAR_BAD_MODEL;
        b->ids[i] = id;
        pos += length;
    }
    if (pos != bytes) return HAR_BAD_MODEL;
    unsigned previous = 0;
    for (unsigned row = 0; row < levels; ++row) {
        unsigned g = u16(b->limits + 2*row);
        if (g <= previous || g > HAR_POOL) return HAR_BAD_MODEL;
        previous = g;
        for (unsigned k = 0; k < bins; ++k) {
            unsigned cell = b->cells[row*bins+k];
            if (cell == 255) continue;
            if (cell/4 >= n || cell%4 < 2 ||
                har_required(&b->models[cell/4],(HarSchedule)(cell%4)) > g) return HAR_BAD_MODEL;
        }
    }
    b->valid = 1;
    return HAR_OK;
}

unsigned har_entropy(const HarBank *b, const int8_t *x) {
    if (!b->hist) return 0;
    unsigned total = 0;
    uint8_t counts[16];
    for (unsigned axis = 0; axis < 6; ++axis) {
        for (unsigned k = 0; k < 16; ++k) counts[k] = 0;
        for (unsigned t = 0; t < 128; ++t) ++counts[(x[t*6+axis]+128)>>4];
        for (unsigned k = 0; k < 16; ++k) total += u16(b->hist + 2*counts[k]);
    }
    total = (total + 3)/6;
    return total > 4096 ? 4096 : total;
}

static unsigned group(const HarBank *b, unsigned h) {
    if (!b->hist) return 0;
    return (unsigned)(h > u16(b->hist+258)) + (b->bins == 3 && h > u16(b->hist+260));
}

int har_choose(const HarBank *b, unsigned grant, unsigned entropy) {
    if (!b || !b->valid) return -1;
    if (b->count == 1) {
        if (grant < har_required(b->models,HAR_RECOMPUTE)) return -1;
        return (int)(4*b->ids[0] + (grant >= har_required(b->models,HAR_COMPACT)
                                    ? HAR_COMPACT : HAR_RECOMPUTE));
    }
    unsigned row = 0;
    while (row < b->levels && grant >= u16(b->limits+2*row)) ++row;
    if (!row) return -1;
    return decode_cell(b,b->cells[(row-1)*b->bins+group(b,entropy)]);
}

static HarStatus reject(HarDecision *out, HarStatus status) {
    *out = (HarDecision){.code = -1,.result = {.status = status,.label = -1}};
    return status;
}

HarStatus har_predict(const HarBank *b, HarPool *pool, unsigned start, unsigned grant,
                      const int8_t *x, size_t length, HarDecision *out) {
    if (!out) return HAR_BAD_INPUT;
    if (!b || !b->valid) return reject(out,HAR_BAD_MODEL);
    if (!x || length != HAR_INPUT) return reject(out,HAR_BAD_INPUT);
    for (unsigned i = 0; i < length; ++i)
        if (x[i] == INT8_MIN) return reject(out,HAR_BAD_INPUT);
    HarLease l;
    HarStatus status = har_claim(pool,start,grant,&l);
    if (status) return reject(out,status);
    out->entropy = har_entropy(b,x);
    out->bin = group(b,out->entropy);
    out->code = har_choose(b,l.size,out->entropy);
    status = HAR_NO_FIT;
    if (out->code >= 0) {
        for (unsigned i = 0; i < b->count; ++i) {
            if (b->ids[i] != (unsigned)out->code/4) continue;
            status = har_run(&b->models[i],(HarSchedule)(out->code%4),x,length,
                             pool->bytes+l.start,l.size,&out->result);
            break;
        }
    }
    HarStatus release = har_release(&l);
    if (release) return reject(out,release);
    return status ? reject(out,status) : HAR_OK;
}
