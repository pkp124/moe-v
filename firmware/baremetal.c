#include "baremetal.h"

#include "moev/kernel.h"
#include "moev/trace.h"
#include "moev_platform.h"

#include <stdbool.h>
#include <stddef.h>

/* Called from boot.S. */
void hart_start(uint32_t hart);
void hart_trap(uint64_t cause, uint64_t address, uint64_t value);

/* The compiler may emit calls to these. */
void *memset(void *dst, int value, size_t size);
void *memcpy(void *restrict dst, const void *restrict src, size_t size);

static _Atomic uint32_t harts_done;
static _Atomic uint32_t harts_failed;
static _Atomic uint32_t barrier_arrived;
static _Atomic uint32_t barrier_round;

static void put_char(char c)
{
    volatile uint8_t *uart = (volatile uint8_t *) 0x10000000;
    while (!(uart[5] & 0x20)) { /* until the transmit buffer is empty */
    }
    uart[0] = (uint8_t) c;
}

void print_text(const char *text)
{
    while (*text) {
        put_char(*text++);
    }
}

void print_number(uint64_t value)
{
    char digits[21];
    char *p = digits + sizeof digits - 1;
    *p = '\0';
    do {
        *--p = (char) ('0' + value % 10);
        value /= 10;
    } while (value);
    print_text(p);
}

/* gem5's m5_write_file instruction writes memory to a file in its output folder. */
static void save_trace(void)
{
    register uintptr_t from __asm__("a0") = (uintptr_t) moev_trace_begin;
    register uintptr_t bytes __asm__("a1") = (uintptr_t) moev_trace_end - from;
    register uintptr_t offset __asm__("a2") = 0;
    register const char *name __asm__("a3") = "moev_trace.bin";

    if (bytes > 0) {
        __asm__ volatile("fence\n\t.word 0x0000007b | (0x4f << 25)"
                         : "+r"(from)
                         : "r"(bytes), "r"(offset), "r"(name)
                         : "memory");
    }
}

/* gem5's m5_fail instruction: a0 is a delay, a1 the exit code. */
static _Noreturn void stop_simulation(bool passed)
{
    save_trace();
    print_text(passed ? "firmware: PASS\n" : "firmware: FAIL\n");
    register uint64_t delay __asm__("a0") = 0;
    register uint64_t code __asm__("a1") = passed ? 0 : 1;
    __asm__ volatile("fence\n\t.word 0x0000007b | (0x22 << 25)" ::"r"(delay), "r"(code));
    for (;;) {
    }
}

void hart_trap(uint64_t cause, uint64_t address, uint64_t value)
{
    print_text("\ntrap: cause ");
    print_number(cause);
    print_text(", address ");
    print_number(address);
    print_text(", value ");
    print_number(value);
    print_text("\n");
    stop_simulation(false);
}

void hart_barrier(void)
{
    uint32_t round = barrier_round;
    if (++barrier_arrived == MOEV_NUM_HARTS) {
        barrier_arrived = 0;
        barrier_round++;
    } else {
        while (barrier_round == round) {
        }
    }
}

moev_worker hart_worker(uint32_t hart)
{
    uint32_t class = moev_cores[hart].processor;
    uint64_t bytes = 0;
    for (size_t l = 0; l < MOEV_NUM_LEVELS && bytes == 0; l++) {
        const moev_mem_level *level = &moev_levels[l];
        if (level->kind == MOEV_MEM_CACHE) {
            uint32_t harts = level->scope == MOEV_PER_SYSTEM  ? MOEV_NUM_HARTS
                             : level->scope == MOEV_PER_CLASS ? moev_classes[class].num_harts
                                                              : 1;
            bytes = level->size[class] / harts / 2;
        }
    }
    return (moev_worker){.fast_bytes = bytes, .fetch = moev_fetch_to_cache};
}

/* No fence, so that recording slows the harts down as little as possible. All harts
 * of a system have one clock speed and start together, so their counters agree. */
static uint64_t cycles(void)
{
    uint64_t value;
    __asm__ volatile("csrr %0, mcycle" : "=r"(value));
    return value;
}

void hart_start(uint32_t hart)
{
    unsigned vlen = moev_hart_vlen();
    unsigned expected = moev_classes[moev_cores[hart].processor].vlen_bits;
    if (vlen != expected) {
        print_text("hart ");
        print_number(hart);
        print_text(" has VLEN ");
        print_number(vlen);
        print_text(", but the system description says ");
        print_number(expected);
        print_text("\n");
        stop_simulation(false);
    }

    /* The clock of every system in systems/. */
    static const moev_trace_clock clock = {.now = cycles, .ticks_per_second = 1000000000};
    moev_trace_start(&clock, hart, MOEV_NUM_HARTS, vlen);
    if (hart_main(hart) != 0) {
        harts_failed++;
    }
    harts_done++;
    if (hart == 0) {
        while (harts_done != MOEV_NUM_HARTS) {
        }
        stop_simulation(harts_failed == 0);
    }
}

void *memset(void *dst, int value, size_t size)
{
    volatile uint8_t *d = dst;
    while (size--) {
        *d++ = (uint8_t) value;
    }
    return dst;
}

void *memcpy(void *restrict dst, const void *restrict src, size_t size)
{
    volatile uint8_t *d = dst;
    const uint8_t *s = src;
    if ((uintptr_t) d % 8 == 0 && (uintptr_t) s % 8 == 0) {
        for (; size >= 8; size -= 8, d += 8, s += 8) {
            *(volatile uint64_t *) (volatile void *) d = *(const uint64_t *) (const void *) s;
        }
    }
    while (size--) {
        *d++ = *s++;
    }
    return dst;
}
