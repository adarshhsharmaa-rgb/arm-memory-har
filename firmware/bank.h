#ifndef HAR_BANK_H
#define HAR_BANK_H

#include "lease.h"

typedef struct {
    HarModel models[3];
    unsigned ids[3], count, bins, levels;
    const uint8_t *hist, *limits, *cells;
    unsigned valid;
} HarBank;

typedef struct {
    HarResult result;
    int code;
    unsigned entropy, bin;
} HarDecision;

HarStatus har_bank_open(HarBank *bank, const uint8_t *data, size_t bytes);
unsigned har_entropy(const HarBank *bank, const int8_t *x);
int har_choose(const HarBank *bank, unsigned grant, unsigned entropy);
HarStatus har_predict(const HarBank *bank, HarPool *pool, unsigned start, unsigned grant,
                      const int8_t *x, size_t length, HarDecision *out);

#endif
