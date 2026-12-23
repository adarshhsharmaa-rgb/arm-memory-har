#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bank.h"

static HarPool pool;
static HarBank b;
static uint8_t bank[10241];
static uint32_t rng = 419;

static unsigned next(void) {
    rng = 1664525u * rng + 1013904223u;
    return rng;
}

static unsigned u16(const uint8_t *p) {
    return (unsigned)p[0] + 256u*p[1];
}

static void stress(void) {
    HarLease lease, stale;
    unsigned nofit = 0, compact = 0, recompute = 0;
    for (unsigned i = 0; i < 100000; ++i) {
        unsigned start = (next()>>11)%64, size = (next()>>8)%545;
        unsigned h = (next()>>5)%4097;
        assert(har_claim(&pool,start,size,&lease)==HAR_OK);
        assert(har_claim(&pool,0,1,&stale)==HAR_BUSY);
        stale = lease;
        assert(lease.start % 16 == 0 && lease.start >= start);
        assert(!lease.size || lease.start+lease.size == start+size);
        int code = har_choose(&b,lease.size,h);
        if (code >= 0) {
            unsigned k = 0;
            while (k < b.count && b.ids[k] != (unsigned)code/4) ++k;
            assert(k < b.count);
            unsigned n = har_required(&b.models[k],(HarSchedule)(code%4));
            assert(n && n<=lease.size);
            memset(pool.bytes+lease.start,0x44,n);
            if (code%4==HAR_COMPACT) ++compact;
            else ++recompute;
        } else {
            ++nofit;
        }
        assert(har_release(&lease)==HAR_OK);
        assert(har_release(&stale)==HAR_BAD_INPUT);
    }
    printf("allocation PASS cases=100000 compact=%u recompute=%u no_fit=%u\n",compact,recompute,nofit);
}

int main(int argc, char **argv) {
    assert(argc==3 || argc==4);
    FILE *f=fopen(argv[1],"rb");
    assert(f);
    size_t n=fread(bank,1,sizeof bank,f);
    assert(n>80 && n<=10240 && fclose(f)==0);
    assert(har_bank_open(&b,bank,n-1)==HAR_BAD_MODEL);
    bank[n-1]^=1;
    assert(har_bank_open(&b,bank,n)==HAR_BAD_MODEL);
    bank[n-1]^=1;
    assert(har_bank_open(&b,bank,n)==HAR_OK);
    f=fopen(argv[2],"rb");
    assert(f);
    har_init(&pool);
    unsigned windows=0, misses=0;
    uint8_t rec[785];
    HarDecision d;
    for (;;) {
        size_t got=fread(rec,1,sizeof rec,f);
        if (got==0 && feof(f)) break;
        assert(got==sizeof rec);
        unsigned g=u16(rec+768), h=u16(rec+770), target=rec[772];
        const int8_t *x=(const int8_t *)rec;
        if (b.hist) assert(har_entropy(&b,x)==h);
        int code=har_choose(&b,g,h);
        assert(code==(target==255?-1:(int)target));
        if (windows < 128 && g < HAR_POOL) {
            memset(pool.bytes+g,0xb7,HAR_POOL-g);
        }
        HarStatus status=har_predict(&b,&pool,0,g,x,HAR_INPUT,&d);
        if (code<0) {
            assert(status==HAR_NO_FIT && d.result.label==-1 && d.code==-1);
            ++misses;
        } else {
            assert(status==HAR_OK && d.code==code && d.result.used<=g);
        }
        int label=0;
        for (unsigned k=0;k<6;++k) {
            assert(d.result.logits[k]==(int16_t)u16(rec+773+2*k));
            if (d.result.logits[k]>d.result.logits[label]) label=(int)k;
        }
        if (code>=0) assert(d.result.label==label);
        if (windows<128)
            for (unsigned i=g;i<HAR_POOL;++i) assert(pool.bytes[i]==0xb7);
        ++windows;
    }
    assert(windows && fclose(f)==0);
    printf("dispatch PASS bank=%zu profiles=%u rows=%u rejected=%u\n",n,b.count,windows,misses);
    if (argc==4) stress();
    return 0;
}
