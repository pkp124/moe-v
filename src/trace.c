#include "moev/trace.h"

#include <stdatomic.h>

/* The part of a hart is one packet of a CTF stream: this header, and then events
 * without gaps. tools/read_trace.py describes both to CTF tools. */
struct moev_trace_packet {
    uint32_t magic;
    uint32_t num_harts;    /* so that a reader sees if one is missing */
    uint64_t packet_bits;  /* the whole part */
    uint64_t content_bits; /* up to the end of the last event */
    uint64_t first_time;
    uint64_t last_time;
    uint64_t lost_events;
    uint64_t ticks_per_second;
    uint32_t hart;
    uint32_t vlen;
};
_Static_assert(sizeof(struct moev_trace_packet) == 64, "tools/read_trace.py expects 64 bytes");

/* Words of an event before its values: the time, low word first, and its number. */
enum { EVENT_WORDS = 3 };

/* Each hart writes only its own element. */
moev_trace_hart moev_trace_harts[MOEV_TRACE_MAX_HARTS];

void moev_trace_start(const moev_trace_clock *clock, uint32_t hart, uint32_t num_harts,
                      uint32_t vlen)
{
    if (num_harts > MOEV_TRACE_MAX_HARTS || hart >= num_harts) {
        return;
    }
    size_t buffer = (uintptr_t) moev_trace_end - (uintptr_t) moev_trace_begin;
    size_t bytes = buffer / num_harts / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN;
    if (bytes < sizeof(struct moev_trace_packet)) {
        return;
    }
    struct moev_trace_packet *packet = (void *) (moev_trace_begin + hart * bytes);
    uint64_t now = clock->now();
    *packet = (struct moev_trace_packet){
        .magic = 0xc1fc1fc1,
        .num_harts = num_harts,
        .packet_bits = (uint64_t) bytes * 8,
        .content_bits = sizeof *packet * 8,
        .first_time = now,
        .last_time = now,
        .ticks_per_second = clock->ticks_per_second,
        .hart = hart,
        .vlen = vlen,
    };
    moev_trace_harts[hart] = (moev_trace_hart){.packet = packet, .now = clock->now};
}

void moev_trace_event(uint32_t hart, uint32_t event, const uint64_t *values, uint32_t count)
{
    struct moev_trace_packet *packet = moev_trace_harts[hart].packet;
    uint64_t bits = (EVENT_WORDS + (uint64_t) count) * 32;
    /* Once an event is lost, all later ones are, so that none is missing in between. */
    if (packet->lost_events || bits > packet->packet_bits - packet->content_bits) {
        packet->lost_events++;
        return;
    }
    uint32_t *words = (uint32_t *) (void *) packet + packet->content_bits / 32;
    uint64_t now = moev_trace_harts[hart].now();
    words[0] = (uint32_t) now;
    words[1] = (uint32_t) (now >> 32);
    words[2] = event;
    for (uint32_t i = 0; i < count; i++) {
        words[EVENT_WORDS + i] = (uint32_t) values[i];
    }
    /* The header counts an event only once it is complete, for a debugger or a trap
     * that looks at the buffer in between. */
    atomic_signal_fence(memory_order_release);
    packet->last_time = now;
    packet->content_bits += bits;
}
