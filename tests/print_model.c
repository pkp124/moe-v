/* Loads a weights file and prints the sizes, and for every array its name and
 * CRC-32. test_load.py compares them with what the converter was given. */
#define _POSIX_C_SOURCE 200809L /* open, mmap */
#include "moev/model.h"
#include "test_support.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void print_array(const char *name, const void *data, size_t bytes)
{
    static uint32_t table[256];
    if (table[1] == 0) {
        for (uint32_t i = 0; i < 256; i++) {
            table[i] = i;
            for (int bit = 0; bit < 8; bit++) {
                table[i] = table[i] >> 1 ^ (table[i] & 1 ? 0xedb88320u : 0);
            }
        }
    }
    uint32_t crc = ~0u;
    for (size_t i = 0; i < bytes; i++) {
        crc = table[(crc ^ ((const uint8_t *) data)[i]) & 0xff] ^ crc >> 8;
    }
    printf("%s %zu %08x\n", name, bytes, ~crc);
}

static void print_floats(const char *name, const float *data, size_t count)
{
    print_array(name, data, count * sizeof *data);
}

static void print_matrix(const char *name, const moev_linear_i8 *matrix)
{
    char part[96];
    snprintf(part, sizeof part, "%s.scales", name);
    print_floats(part, matrix->scales, matrix->weights.cols);
    snprintf(part, sizeof part, "%s.panels", name);
    print_array(part, matrix->weights.data,
                moev_panels_i8_bytes(matrix->weights.cols, matrix->weights.depth));
}

static void print_layer(const moev_model_layer *layer, size_t number)
{
    const moev_attention *attention = &layer->attention;
    const moev_moe *moe = &layer->moe;
    const size_t pairs = attention->width / attention->heads / 2;
    char name[64];
#define NAME(...) (snprintf(name, sizeof name, __VA_ARGS__), name)
    print_floats(NAME("%zu.attention_norm", number), layer->attention_norm, attention->width);
    print_matrix(NAME("%zu.q", number), &attention->q);
    print_matrix(NAME("%zu.k", number), &attention->k);
    print_matrix(NAME("%zu.v", number), &attention->v);
    print_matrix(NAME("%zu.o", number), &attention->o);
    print_floats(NAME("%zu.q_norm", number), attention->q_norm, attention->width);
    print_floats(NAME("%zu.k_norm", number), attention->k_norm, attention->width);
    print_floats(NAME("%zu.cosines", number), attention->cosines, attention->positions * pairs);
    print_floats(NAME("%zu.sines", number), attention->sines, attention->positions * pairs);
    print_floats(NAME("%zu.moe_norm", number), layer->moe_norm, moe->width);
    print_floats(NAME("%zu.router", number), moe->router, moe->width * moe->num_experts);
    for (uint32_t e = 0; e < moe->num_experts; e++) {
        print_matrix(NAME("%zu.%u.gate", number, e), &moe->experts[e].gate);
        print_matrix(NAME("%zu.%u.up", number, e), &moe->experts[e].up);
        print_matrix(NAME("%zu.%u.down", number, e), &moe->experts[e].down);
    }
#undef NAME
}

int main(int argc, char **argv)
{
    CHECK(argc == 2, "usage: print_model FILE");
    int descriptor = open(argv[1], O_RDONLY);
    struct stat info;
    CHECK(descriptor >= 0 && fstat(descriptor, &info) == 0, "can't open %s", argv[1]);
    size_t size = (size_t) info.st_size;
    void *file = mmap(NULL, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    CHECK(file != MAP_FAILED, "can't map %s", argv[1]);

    size_t bytes = moev_model_memory_bytes(file, size);
    void *memory = malloc(bytes);
    moev_model m;
    moev_status status = moev_model_load(file, size, memory, &m);
    CHECK(status == MOEV_OK && bytes > 0, "status %d", (int) status);

    printf("sizes %zu %zu %u %u %u %u %u %u %u %.9g\n", m.width, m.hidden, m.num_layers, m.heads,
           m.num_experts, m.experts_per_token, m.words, m.positions, m.end_token, (double) m.eps);
    print_floats("embeddings", m.embeddings, m.words * m.width);
    for (uint32_t i = 0; i < m.num_layers; i++) {
        const moev_attention *attention = &m.layers[i].attention;
        const moev_moe *moe = &m.layers[i].moe;
        CHECK(attention->width == m.width && attention->heads == m.heads &&
                  attention->positions == m.positions && attention->eps == m.eps &&
                  moe->width == m.width && moe->hidden == m.hidden &&
                  moe->num_experts == m.num_experts &&
                  moe->experts_per_token == m.experts_per_token,
              "layer %u has other sizes", i);
        print_layer(&m.layers[i], i);
    }
    print_floats("norm", m.norm, m.width);
    print_matrix("output", &m.output);
    free(memory);
    return EXIT_SUCCESS;
}
