#include "har.h"
#include "platform.h"
#include "model_data.h"
#include "vectors.h"

static HarModel model;
static _Alignas(16) int8_t pool[HAR_POOL + 128];
static int8_t input[HAR_INPUT];

int application(void) {
    if (har_open(&model, har_model, sizeof har_model) != HAR_OK) return 3;
    for (unsigned i = 0; i < sizeof pool; ++i) pool[i] = 42;
    HarResult result;
    for (unsigned i = 0; i < CASES; ++i) {
        for (unsigned j = 0; j < HAR_INPUT; ++j) input[j] = windows[i][j];
        for (HarSchedule s = HAR_TWO_BUFFER; s <= HAR_RECOMPUTE; ++s) {
            unsigned n = har_required(&model, s);
            if (har_run(&model, s, input, sizeof input, pool + 64, n, &result)) return 4;
            for (unsigned k = 0; k < HAR_CLASSES; ++k)
                if (result.logits[k] != expected[i][k]) return 5;
            for (unsigned j = 0; j < sizeof pool; ++j) {
                if ((j < 64 || j >= 64 + n) && pool[j] != 42) return 6;
                pool[j] = 42;
            }
        }
    }
    if (!stack_safe()) return 7;
    report("ARM PASS windows="); number(CASES);
    report(" model="); number(sizeof har_model);
    report(" schedules=4 recompute_scratch="); number(result.used);
    report(" macs="); number(result.macs);
    report(" untouched_stack="); number(stack_free());
    report("\n");
    return 0;
}
