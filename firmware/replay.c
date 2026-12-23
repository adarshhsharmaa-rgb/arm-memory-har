#include "bank.h"
#include "platform.h"
#include "linked.h"

static HarBank bank;
static HarPool pool;
static int8_t x[HAR_INPUT];

static unsigned word(const uint8_t *p) {
    return p[0] + p[1] * 256u;
}

int application(void) {
    if (har_bank_open(&bank,data_bank,sizeof data_bank) || bank.count != NMODELS) return 3;
    har_init(&pool);
    unsigned done = 0, rejects = 0;
    for (unsigned i = 0; done < STEPS; ++i) {
        if (i > 4u*STEPS + RECORDS) return 8;
        const uint8_t *record = records[i % RECORDS];
        for (unsigned k = 0; k < HAR_INPUT; ++k) x[k] = (int8_t)record[k];
        unsigned grant = word(record+768);
        int code = record[772] == 255 ? -1 : record[772];
        HarDecision d;
        HarStatus status = har_predict(&bank,&pool,0,grant,x,sizeof x,&d);
        if (status != (code<0 ? HAR_NO_FIT : HAR_OK) || d.code != code) return 4;
        if (bank.hist && code >= 0 && d.entropy != word(record+770)) return 5;
        for (unsigned k = 0; k < 6; ++k)
            if (d.result.logits[k] != (int16_t)word(record+773+2*k)) return 6;
        if (code >= 0) ++done;
        else ++rejects;
    }
    if (!stack_safe()) return 7;
    report("ARM replay PASS valid="); number(done);
    report(" rejected="); number(rejects);
    report(" bank="); number(sizeof data_bank);
    report(" untouched_stack="); number(stack_free());
    report("\n");
    return 0;
}
