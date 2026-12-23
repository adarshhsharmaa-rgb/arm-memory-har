#ifndef HAR_LEASE_H
#define HAR_LEASE_H

#include <stdatomic.h>
#include "har.h"

typedef struct {
    _Alignas(16) uint8_t before[64], bytes[HAR_POOL], after[64];
    atomic_uint state;
    uint32_t epoch;
    unsigned start, size;
#ifdef HAR_DIAGNOSTIC
    uint32_t prefix, suffix;
#endif
} HarPool;

typedef struct {
    HarPool *pool;
    uint32_t token;
    unsigned start, size;
} HarLease;

/* Initialize once while idle. A guard failure permanently locks this pool. */
void har_init(HarPool *pool);
HarStatus har_claim(HarPool *pool, unsigned start, unsigned count, HarLease *lease);
HarStatus har_validate(const HarLease *lease);
HarStatus har_release(HarLease *lease);
HarStatus har_adaptive(const HarModel *m, const HarLease *lease, const int8_t *x,
                       size_t length, HarSchedule *schedule, HarResult *out);

#endif
