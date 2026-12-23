#include "lease.h"

enum { FREE, HELD, FAULTED };

void har_init(HarPool *pool) {
    atomic_init(&pool->state, FREE);
    pool->epoch = pool->start = pool->size = 0;
    for (unsigned i = 0; i < 64; ++i) pool->before[i] = pool->after[i] = 0xa5;
    for (unsigned i = 0; i < HAR_POOL; ++i) pool->bytes[i] = 0;
}

static int intact(const HarPool *pool) {
    for (unsigned i = 0; i < 64; ++i)
        if (pool->before[i] != 0xa5 || pool->after[i] != 0xa5) return 0;
    return 1;
}

HarStatus har_claim(HarPool *p, unsigned start, unsigned count, HarLease *lease) {
    if (!p || !lease || start > HAR_POOL || count > HAR_POOL - start) return HAR_BAD_INPUT;
    unsigned state = FREE;
    if (!atomic_compare_exchange_strong(&p->state, &state, HELD))
        return state == FAULTED ? HAR_GUARD_FAIL : HAR_BUSY;
    if (!intact(p)) {
        atomic_store(&p->state, FAULTED);
        return HAR_GUARD_FAIL;
    }
    /* Align within the supplied range. Never combine disjoint free spans. */
    unsigned aligned = (start + 15u) & ~15u;
    unsigned size = start + count > aligned ? start + count - aligned : 0;
    if (++p->epoch == 0) ++p->epoch;
    p->start = aligned;
    p->size = size;
#ifdef HAR_DIAGNOSTIC
    p->prefix = har_checksum(p->bytes, aligned);
    p->suffix = har_checksum(p->bytes + aligned + size, HAR_POOL - aligned - size);
#endif
    *lease = (HarLease){p, p->epoch, aligned, size};
    return HAR_OK;
}

HarStatus har_validate(const HarLease *l) {
    if (!l || !l->pool) return HAR_BAD_INPUT;
    const HarPool *p = l->pool;
    unsigned state = atomic_load(&p->state);
    if (state == FAULTED) return HAR_GUARD_FAIL;
    if (state != HELD || p->epoch != l->token || p->start != l->start || p->size != l->size)
        return HAR_BAD_INPUT;
    return HAR_OK;
}

HarStatus har_release(HarLease *l) {
    HarStatus status = har_validate(l);
    if (status != HAR_OK) return status;
    HarPool *p = l->pool;
    int ok = intact(p);
#ifdef HAR_DIAGNOSTIC
    unsigned end = l->start + l->size;
    ok = ok && p->prefix == har_checksum(p->bytes, l->start)
            && p->suffix == har_checksum(p->bytes + end, HAR_POOL - end);
#endif
    l->pool = NULL;
    atomic_store(&p->state, ok ? FREE : FAULTED);
    return ok ? HAR_OK : HAR_GUARD_FAIL;
}

HarStatus har_adaptive(const HarModel *m, const HarLease *l, const int8_t *x,
                       size_t length, HarSchedule *schedule, HarResult *r) {
    if (!r || !schedule) return HAR_BAD_INPUT;
    HarStatus status = har_validate(l);
    *r = (HarResult){.status = status, .label = -1};
    if (status != HAR_OK) return status;
    *schedule = l->size >= har_required(m, HAR_COMPACT) ? HAR_COMPACT : HAR_RECOMPUTE;
    return har_run(m, *schedule, x, length, l->pool->bytes + l->start, l->size, r);
}
