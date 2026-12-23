#include "har.h"

static uint32_t u32(const uint8_t *p) {
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

uint32_t har_checksum(const uint8_t *p, size_t n) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

int har_field(const uint8_t *w, unsigned index, unsigned bits) {
    const unsigned bit = index * bits;
    const unsigned start = bit >> 3, offset = bit & 7, sign = 1u << (bits - 1);
    unsigned word = w[start];
    if (offset + bits > 8) word |= (unsigned)w[start + 1] << 8;
    const unsigned field = (word >> offset) & (2 * sign - 1);
    return (int)(field ^ sign) - (int)sign;
}

static unsigned rounded(unsigned n) { return (n + 15u) & ~15u; }

HarStatus har_open(HarModel *m, const uint8_t *p, size_t n) {
    if (!m) return HAR_BAD_MODEL;
    m->valid = 0;
    if (!p || n < 144 || p[0] != 'H' || p[1] != 'A' || p[2] != 'R' || p[3] != '1'
        || p[4] != 1 || p[7] != 8 || u32(p + 8) != n || u32(p + 12) != har_checksum(p + 16, n - 16))
        return HAR_BAD_MODEL;
    const unsigned a = p[5], b = p[6];
    if (!((a == 8 && b == 16) || (a == 16 && b == 24) ||
          (a == 24 && b == 32) || (a == 32 && b == 48))) return HAR_BAD_MODEL;
    const unsigned rows[8] = {6, a, a, b, b, b, 32, 6};
    const unsigned cols[8] = {5, 6, 5, a, 3, b, b, 32};
    unsigned pos = 144;
    for (unsigned i = 0; i < 8; ++i) {
        const uint8_t *d = p + 16 * (i + 1);
        unsigned bits = d[12], r = d[13], c = d[14];
        if (d[15] != 0 || r != rows[i] || c != cols[i] ||
            (bits != 8 && ((bits != 4 && bits != 6) ||
                           (i != PW2 && i != RPW && i != FC1)))) return HAR_BAD_MODEL;
        const unsigned size = (r * c * bits + 7) / 8;
        const unsigned bias = pos + rounded(size);
        const unsigned mult = bias + rounded(4 * r);
        const unsigned end = mult + rounded(4 * r);
        if (end > n || u32(d) != pos || u32(d + 4) != bias || u32(d + 8) != mult)
            return HAR_BAD_MODEL;
        for (unsigned j = 0; j < r; ++j) {
            uint32_t k = u32(p + mult + 4 * j), v = u32(p + bias + 4 * j);
            uint32_t magnitude = v > INT32_MAX ? 0u - v : v;
            if (!k || k > INT32_MAX || magnitude > INT32_MAX - c * 127u * 128u)
                return HAR_BAD_MODEL;
        }
        m->layer[i] = (HarLayer){p + pos, p + bias, p + mult, r, c, bits};
        pos = end;
    }
    if (pos != n) return HAR_BAD_MODEL;
    m->a = a;
    m->b = b;
    m->valid = 1;
    return HAR_OK;
}
