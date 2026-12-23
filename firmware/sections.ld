SECTIONS {
    .vectors : { KEEP(*(.vectors)) } > FLASH
    .bank : ALIGN(16) {
        _bank_start = .;
        KEEP(*(.rodata.har_model .bank .bank.*))
        . = ALIGN(16);
        _bank_end = .;
    } > FLASH
    .text : { *(.text*) *(.rodata*) . = ALIGN(4); } > FLASH
    .ARM.exidx : { *(.ARM.exidx*) } > FLASH
    .data : {
        _sdata = .;
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT> FLASH
    _sidata = LOADADDR(.data);
    .bss (NOLOAD) : ALIGN(16) {
        _sbss = .;
        *(.bss*) *(COMMON)
        . = ALIGN(16);
        _ebss = .;
    } > RAM
    .stack (NOLOAD) : ALIGN(16) {
        _guard_start = .;
        . += 64;
        _stack_start = .;
        . += 8192;
        _stack_end = .;
        . += 64;
        _guard_end = .;
    } > RAM
    /DISCARD/ : { *(.comment*) *(.note*) }
}
ASSERT(SIZEOF(.bank) <= 10240, "model bank exceeds 10 KiB")
ASSERT(SIZEOF(.bank) > 0, "missing model bank")
