/* Minimal bare-metal application with a debugger-accessible request buffer.
   The producer fills x and grant, then increments request while request == done.
   The consumer publishes result and finally copies request to done. */
#include "bank.h"
#include "platform.h"
#include "linked.h"

typedef struct {
    uint32_t ready, request, done, grant;
    int8_t x[HAR_INPUT];
    HarDecision decision;
} Mailbox;

volatile Mailbox mailbox;
static HarBank bank;
static HarPool pool;
static int8_t prepared[HAR_INPUT];

void report(const char *text) { (void)text; }

_Noreturn void halt(unsigned status) {
    mailbox.ready = 0x80000000u | status;
    for (;;) __asm volatile("wfi");
}

int application(void) {
    if (har_bank_open(&bank, data_bank, sizeof data_bank) != HAR_OK) return 3;
    har_init(&pool);
    mailbox.ready = 1;
    for (;;) {
        unsigned seq = mailbox.request;
        if (seq == mailbox.done) continue;
        __asm volatile("dmb" ::: "memory");
        for (unsigned i = 0; i < HAR_INPUT; ++i) prepared[i] = mailbox.x[i];
        HarDecision d;
        HarStatus s = har_predict(&bank, &pool, 0, mailbox.grant, prepared, HAR_INPUT, &d);
        if (s == HAR_GUARD_FAIL || !stack_safe()) return 7;
        mailbox.decision = d;
        __asm volatile("dmb" ::: "memory");
        mailbox.done = seq;
    }
}
