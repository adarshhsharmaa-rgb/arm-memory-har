#ifndef HAR_H
#define HAR_H

#include <stddef.h>
#include <stdint.h>

enum { HAR_INPUT = 768, HAR_CLASSES = 6, HAR_POOL = 16384 };
typedef enum {
    HAR_OK, HAR_NO_FIT, HAR_BAD_MODEL, HAR_BAD_INPUT, HAR_BUSY, HAR_GUARD_FAIL
} HarStatus;
typedef enum { HAR_TWO_BUFFER, HAR_STREAM, HAR_COMPACT, HAR_RECOMPUTE } HarSchedule;
typedef enum { DW1, PW1, DW2, PW2, RDW, RPW, FC1, OUT, POOL } HarLayerId;

typedef struct {
    const uint8_t *weight, *bias, *mult;
    unsigned char rows, cols, bits;
} HarLayer;

typedef struct {
    HarLayer layer[8];
    unsigned a, b;
    uint32_t valid;
} HarModel;

typedef struct {
    HarStatus status;
    int label;
    int16_t logits[HAR_CLASSES];
    unsigned used, macs, saturations;
} HarResult;

/* The immutable blob must stay alive for the entire life of the open model. */
HarStatus har_open(HarModel *model, const uint8_t *blob, size_t length);
int har_field(const uint8_t *packed, unsigned index, unsigned bits);
uint32_t har_checksum(const uint8_t *bytes, size_t length);
unsigned har_required(const HarModel *model, HarSchedule schedule);
HarStatus har_run(const HarModel *model, HarSchedule schedule, const int8_t *input,
                  size_t length, void *scratch, size_t bytes, HarResult *result);

#ifdef HAR_TRACE
void har_trace(HarLayerId layer, unsigned index, int value);
#endif
#endif
