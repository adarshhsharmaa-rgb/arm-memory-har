#include "platform.h"

static void semi(unsigned op, const void *data) {
    register unsigned r0 __asm("r0") = op;
    register const void *r1 __asm("r1") = data;
    __asm volatile("bkpt #0xab" : "+r"(r0) : "r"(r1) : "memory");
}

void report(const char *s) { semi(4, s); }

_Noreturn void halt(unsigned status) {
    const uint32_t args[2] = {0x20026u, status};
    semi(0x20, args);
    for (;;) __asm volatile("wfi");
}
