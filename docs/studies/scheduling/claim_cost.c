#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
/* Cycles to get one task: shared counter, locked queue, own deque (Chase-Lev), steal. */
#include "baremetal.h"
#include "moev_platform.h"

#include <stdatomic.h>
#include <stddef.h>
#define A64 __attribute__((aligned(64)))
enum { ROUNDS = 64 };
static A64 atomic_uint counter;
static struct {
    A64 atomic_uint lock;
    uint32_t next;
} locked;
typedef struct {
    A64 _Atomic int64_t top;
    A64 _Atomic int64_t bottom;
    uint32_t task[ROUNDS];
} deque;
static A64 deque dq[MOEV_NUM_HARTS];
static A64 uint64_t cost[MOEV_NUM_HARTS][8];
static A64 atomic_uint sink;

static int64_t take(deque *d)
{
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&d->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&d->top, memory_order_relaxed), x = -1;
    if (t <= b) {
        x = d->task[b % ROUNDS];
        if (t == b) {
            if (!atomic_compare_exchange_strong(&d->top, &t, t + 1))
                x = -1;
            atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
        }
    } else
        atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
    return x;
}
static int64_t steal(deque *d)
{
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_acquire), x = -1;
    if (t < b) {
        x = d->task[t % ROUNDS];
        if (!atomic_compare_exchange_strong(&d->top, &t, t + 1))
            return -2;
    }
    return x;
}
static void fill(uint32_t h)
{
    for (int i = 0; i < ROUNDS; i++)
        dq[h].task[i] = i;
    dq[h].top = 0;
    dq[h].bottom = ROUNDS;
}
static void work(uint32_t n)
{
    for (volatile uint32_t i = 0; i < n; i++) {
    }
}

static void one(uint32_t h, int m, uint32_t gap)
{
    uint64_t sum = 0, t0 = read_cycles();
    uint32_t s = 0;
    for (int i = 0; i < ROUNDS; i++) {
        if (gap)
            work(gap + (h * 7 + i * 13) % 32);
        uint64_t c = read_cycles();
        if (m == 0)
            s += atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);
        else if (m == 1) {
            while (atomic_exchange_explicit(&locked.lock, 1, memory_order_acquire))
                while (atomic_load_explicit(&locked.lock, memory_order_relaxed)) {
                }
            s += locked.next++;
            atomic_store_explicit(&locked.lock, 0, memory_order_release);
        } else if (m == 2)
            s += take(&dq[h]);
        else if (m == 3) {
            while (steal(&dq[(h + 1 + i % (MOEV_NUM_HARTS - 1)) % MOEV_NUM_HARTS]) == -2) {
            }
        }
        sum += read_cycles() - c;
    }
    sink += s;
    cost[h][0] = sum / ROUNDS;
    cost[h][1] = (read_cycles() - t0) / ROUNDS;
}
int hart_main(uint32_t h)
{
    static const char *const name[] = {"shared counter", "locked queue", "own deque",
                                       "steal, victim changes", "nothing (timer only)"};
    for (int g = 0; g < 2; g++)
        for (int m = 0; m < 5; m++) {
            fill(h);
            hart_barrier();
            one(h, m, g ? 200 : 0);
            hart_barrier();
            if (!h) {
                uint64_t n = 0, w = 0;
                for (int i = 0; i < MOEV_NUM_HARTS; i++) {
                    n += cost[i][0];
                    if (cost[i][0] > w)
                        w = cost[i][0];
                }
                print_text("CLAIM harts ");
                print_number(MOEV_NUM_HARTS);
                print_text(", ");
                print_text(name[m]);
                print_text(": mean ");
                print_number(n / MOEV_NUM_HARTS);
                print_text(", worst hart ");
                print_number(w);
                print_text(" cycles, one claim per ");
                print_number(cost[0][1]);
                print_text(" cycles\n");
            }
            hart_barrier();
        }
    return 0;
}
