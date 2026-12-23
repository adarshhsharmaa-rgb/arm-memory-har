#include "platform.h"
#include <stddef.h>

extern uint32_t _sdata[], _edata[], _sidata[], _sbss[], _ebss[];
extern uint32_t _stack_start[], _stack_end[], _guard_start[], _guard_end[];

static void fault(void) {
    report("FAULT\n");
    halt(2);
}

unsigned stack_free(void) {
    unsigned i = 0;
    while (i < 2048 && _stack_start[i] == 0xa5a5a5a5u) ++i;
    return i * 4;
}

int stack_safe(void) {
    for (unsigned i = 0; i < 16; ++i)
        if (_guard_start[i] != 0xa5a5a5a5u || _stack_end[i] != 0xa5a5a5a5u) return 0;
    return stack_free() >= 2048;
}

__attribute__((used, noreturn)) void boot(void) {
    uint32_t *from = _sidata;
    for (uint32_t *p = _sdata; p < _edata; ++p) *p = *from++;
    for (uint32_t *p = _sbss; p < _ebss; ++p) *p = 0;
    halt((unsigned)application());
}

/* Paint the stack and both guards before a C prologue uses any stack space. */
__attribute__((naked, noreturn)) void reset(void) {
    __asm volatile(
        "ldr r0, =_guard_start\n"
        "ldr r1, =_guard_end\n"
        "ldr r2, =0xa5a5a5a5\n"
        "1: str r2, [r0], #4\n"
        "cmp r0, r1\n"
        "blo 1b\n"
        "b boot\n");
}

typedef void (*Handler)(void);
__attribute__((used,section(".vectors"))) const Handler vectors[16] = {
    (Handler)_stack_end, reset, fault, fault, fault, fault, fault, fault,
    fault, fault, fault, fault, fault, fault, fault, fault
};

void *memset(void *dst, int value, size_t n) {
    unsigned char *p = dst;
    while (n--) *p++ = (unsigned char)value;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    while (n--) *d++ = *s++;
    return dst;
}

void number(uint32_t n) {
    char digits[11];
    unsigned pos = sizeof digits;
    digits[--pos] = 0;
    do {
        digits[--pos] = '0' + n % 10;
        n /= 10;
    } while (n);
    report(digits + pos);
}
