#ifndef HAR_PLATFORM_H
#define HAR_PLATFORM_H

#include <stdint.h>

void report(const char *message);
void number(uint32_t n);
unsigned stack_free(void);
int stack_safe(void);
int application(void);
_Noreturn void halt(unsigned status);

#endif
