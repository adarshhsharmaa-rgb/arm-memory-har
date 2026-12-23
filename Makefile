# Native tests and a freestanding ARMv7E-M binary, from the same C sources.
PYTHON ?= python3
MODEL ?= build/fixtures/XS-I8
CASES ?= 4
CORE := firmware/format.c firmware/inference.c firmware/lease.c
START := firmware/startup.c firmware/qemu.c
WARN := -std=c11 -Wall -Wextra -Werror -Ifirmware
SAN := -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie
ARM := arm-none-eabi-gcc
CPU := -mcpu=cortex-m4 -mthumb -mfloat-abi=soft
CFLAGS_ARM := $(WARN) $(CPU) -Os -ffreestanding -fno-builtin -ffunction-sections -fdata-sections -fstack-usage
LINK := -nostdlib -Wl,--gc-sections -Tfirmware/mps2.ld
QEMU := qemu-system-arm -M mps2-an386 -cpu cortex-m4 -nographic -monitor none -semihosting-config enable=on,target=native

.PHONY: host-test host-all arm-smoke qemu-smoke
build:
	mkdir -p build

build/host: tests/host.c $(CORE) firmware/har.h firmware/lease.h | build
	$(CC) $(WARN) -pedantic $(SAN) -DHAR_TRACE -DHAR_DIAGNOSTIC $(CORE) tests/host.c -o $@

host-test: build/host
	build/host "$(MODEL)/model.bin" "$(MODEL)/vectors.bin"

host-all: build/host
	@set -e; for dir in build/fixtures/*; do build/host "$$dir/model.bin" "$$dir/vectors.bin"; done

arm-smoke: | build
	python3 tools/arm_vectors.py "$(MODEL)" build/vectors.h --count $(CASES)
	$(ARM) $(CFLAGS_ARM) -Ibuild -I"$(MODEL)" $(CORE) $(START) firmware/smoke.c "$(MODEL)/model_data.c" $(LINK) -Wl,-Map=build/smoke.map -lgcc -o build/smoke.elf
	arm-none-eabi-size build/smoke.elf

qemu-smoke: arm-smoke
	timeout 30 $(QEMU) -kernel build/smoke.elf

.PHONY: simulate-logger
simulate-logger:
	PYTHONPATH=src $(PYTHON) -m armhar.logger

.PHONY: train-grid export-grid
train-grid export-grid:
	$(PYTHON) -m armhar.cli grid
