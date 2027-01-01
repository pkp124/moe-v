/* Loads weights files that were made here, whole and damaged, and runs the whole ones. The address
 * sanitizer sees every read outside a file. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign */
#include "moev/model.h"
#include "test_support.h"

#include <string.h>

enum { HEADER_BYTES = 72 };

/* The sizes, at their place in the header after the first 16 bytes. */
typedef struct {
    uint32_t width, hidden, layers, heads, experts, chosen, words, positions, end_token;
} sizes;

static const sizes shapes[] = {
    {2, 1, 1, 1, 1, 1, 1, 1, 0}, /* the smallest there is */
    {12, 70, 2, 3, 3, 2, 65, 5, 64},
    {128, 64, 1, 2, 2, 2, 128, 7, 3},
    {2, 1, 2, 1, 1, 1, 2000, 300, 0}, /* little but words and positions */
};
enum { SHAPES = sizeof shapes / sizeof shapes[0] };

static size_t aligned(size_t bytes)
{
    return (bytes + 63) / 64 * 64;
}

static size_t matrix_bytes(size_t outputs, size_t inputs)
{
    return aligned(4 * outputs) + (outputs + 63) / 64 * 64 * inputs;
}

/* From the tables in docs/weights-file.md. */
static size_t bytes_of(const sizes *s)
{
    size_t width = s->width;
    size_t expert = 2 * matrix_bytes(s->hidden, width) + matrix_bytes(width, s->hidden);
    size_t layer = 4 * aligned(4 * width) + 4 * matrix_bytes(width, width) +
                   aligned(4 * width * s->experts) + s->experts * expert;
    return aligned(HEADER_BYTES) + aligned(4 * s->words * width) +
           2 * aligned(4 * s->positions * (width / s->heads / 2)) + s->layers * layer +
           aligned(4 * width) + matrix_bytes(s->words, width);
}

static void put_u32(uint8_t *file, size_t at, uint32_t value)
{
    for (int i = 0; i < 4; i++) {
        file[at + (size_t) i] = (uint8_t) (value >> 8 * i);
    }
}

static void make_header(uint8_t *header, const sizes *s, uint64_t size)
{
    memset(header, 0, HEADER_BYTES);
    memcpy(header, "MOEVOLMO", 8);
    put_u32(header, 8, 1);
    put_u32(header, 12, 64);
    for (size_t i = 0; i < sizeof *s / 4; i++) {
        uint32_t value;
        memcpy(&value, (const char *) s + 4 * i, 4);
        put_u32(header, 16 + 4 * i, value);
    }
    put_u32(header, 56, 0x3727c5acu); /* 1e-5f */
    put_u32(header, 64, (uint32_t) size);
    put_u32(header, 68, (uint32_t) (size >> 32));
}

static uint8_t *allocate(size_t bytes)
{
    void *memory;
    CHECK(posix_memalign(&memory, 64, bytes ? bytes : 1) == 0, "out of memory");
    memset(memory, 0, bytes);
    return memory;
}

static const uint8_t *expected_at; /* where the next array must be */

/* Arrays must follow each other as in the documentation. */
static void check_array(const void *data, size_t bytes)
{
    CHECK(data == expected_at, "%td bytes off", (const uint8_t *) data - expected_at);
    expected_at += aligned(bytes);
}

static void check_matrix(const moev_linear_i8 *m, size_t outputs, size_t inputs)
{
    CHECK(m->weights.cols == outputs && m->weights.depth == inputs, "%zu x %zu", m->weights.cols,
          m->weights.depth);
    check_array(m->scales, 4 * outputs);
    check_array(m->weights.data, (outputs + 63) / 64 * 64 * inputs);
}

/* Every array of a loaded model is where the sizes in its header say. */
static void check_model(const moev_model *m, const uint8_t *file, size_t bytes)
{
    size_t width = m->width;
    expected_at = file + aligned(HEADER_BYTES);
    check_array(m->embeddings, 4 * m->words * width);
    size_t table = 4 * m->positions * (width / m->heads / 2);
    check_array(m->layers[0].attention.cosines, table);
    check_array(m->layers[0].attention.sines, table);
    for (uint32_t i = 0; i < m->num_layers; i++) {
        const moev_model_layer *layer = &m->layers[i];
        check_array(layer->attention_norm, 4 * width);
        check_matrix(&layer->attention.q, width, width);
        check_matrix(&layer->attention.k, width, width);
        check_matrix(&layer->attention.v, width, width);
        check_matrix(&layer->attention.o, width, width);
        check_array(layer->attention.q_norm, 4 * width);
        check_array(layer->attention.k_norm, 4 * width);
        check_array(layer->moe_norm, 4 * width);
        check_array(layer->moe.router, 4 * width * m->num_experts);
        for (uint32_t e = 0; e < m->num_experts; e++) {
            check_matrix(&layer->moe.experts[e].gate, m->hidden, width);
            check_matrix(&layer->moe.experts[e].up, m->hidden, width);
            check_matrix(&layer->moe.experts[e].down, width, m->hidden);
        }
    }
    check_array(m->norm, 4 * width);
    check_matrix(&m->output, m->words, width);
    CHECK(expected_at == file + bytes, "the model does not end where the file ends");
}

/* Loads a file, and checks the model if that works. */
static moev_status load(const uint8_t *file, size_t bytes)
{
    size_t memory_bytes = moev_model_memory_bytes(file, bytes);
    void *memory = malloc(memory_bytes ? memory_bytes : 1);
    moev_model model;
    memset(&model, 0x5a, sizeof model);
    moev_status status = moev_model_load(file, bytes, memory, &model);
    CHECK((status == MOEV_OK) == (memory_bytes > 0), "status %d with %zu bytes", (int) status,
          memory_bytes);
    if (status == MOEV_OK) {
        check_model(&model, file, bytes);
    } else {
        CHECK(status == MOEV_ERR_FILE || status == MOEV_ERR_SHAPE, "status %d", (int) status);
        for (size_t i = 0; i < sizeof model; i++) {
            CHECK(((const uint8_t *) &model)[i] == 0x5a, "a refused file changed the model");
        }
    }
    free(memory);
    return status;
}

static void no_wait(void *context)
{
    (void) context;
}

/* Every model that loads can also run, whatever its sizes are. All weights are zero,
 * and so are the scores. The address sanitizer sees whether the memory is enough. */
static void test_runs(const sizes *shape)
{
    size_t bytes = bytes_of(shape);
    uint8_t *file = allocate(bytes);
    make_header(file, shape, bytes);
    void *layers = malloc(moev_model_memory_bytes(file, bytes));
    moev_model model;
    CHECK(moev_model_load(file, bytes, layers, &model) == MOEV_OK, "%zu bytes", bytes);

    uint32_t *tokens = calloc(model.positions, sizeof *tokens);
    float *scores = malloc(model.words * sizeof *scores);
    moev_worker worker = {.fast_bytes = 1 << 14, .fetch = moev_fetch_to_cache};
    for (uint32_t capacity = 1; capacity <= model.positions; capacity = capacity * 3 / 2 + 1) {
        moev_attention_cache cache = {
            .memory = (float *) (void *) allocate(moev_model_cache_bytes(&model, capacity)),
            .capacity = capacity};
        moev_model_pass pass = {
            .model = &model,
            .cache = &cache,
            .tokens = tokens,
            .scores = scores,
            .moe_schedule = &moev_default_schedule,
            .matrix_schedule = &moev_default_schedule,
            .workers = &worker,
            .num_workers = 1,
            .barrier = no_wait,
        };
        const uint32_t parts[] = {(capacity + 1) / 2, capacity / 2};
        for (int i = 0; i < 2 && parts[i] > 0; i++) {
            pass.num_tokens = parts[i];
            pass.workspace = allocate(moev_model_workspace_bytes(&model, parts[i], capacity, 1));
            moev_status status = moev_model_forward(&pass, 0);
            CHECK(status == MOEV_OK, "width %zu, room for %u tokens: status %d", model.width,
                  capacity, (int) status);
            CHECK(pass.next == 0 && scores[0] == 0.0f, "token %u", pass.next);
            free(pass.workspace);
        }
        CHECK(cache.length == capacity, "length %u", cache.length);
        free(cache.memory);
    }
    free(scores);
    free(tokens);
    free(layers);
    free(file);
}

static void test_whole_and_cut(const sizes *shape)
{
    size_t bytes = bytes_of(shape);
    uint8_t *file = allocate(bytes + 64);
    make_header(file, shape, bytes);
    CHECK(load(file, bytes) == MOEV_OK, "%zu bytes", bytes);
    CHECK(load(file, bytes + 64) == MOEV_ERR_FILE, "a file with more at the end");
    memmove(file + 8, file, bytes);
    CHECK(load(file + 8, bytes) == MOEV_ERR_FILE, "a file that is not aligned");
    free(file);

    /* Cut off, once with the old size in the header and once with the new one. */
    for (size_t cut = 0; cut < bytes; cut += cut < 200 || bytes - cut < 200 ? 1 : 61) {
        uint8_t header[HEADER_BYTES];
        file = allocate(cut);
        for (int i = 0; i < 2; i++) {
            make_header(header, shape, i == 0 ? bytes : cut);
            memcpy(file, header, cut < HEADER_BYTES ? cut : HEADER_BYTES);
            CHECK(load(file, cut) == MOEV_ERR_FILE, "cut off after %zu bytes", cut);
        }
        free(file);
    }
}

static void test_damaged_header(const sizes *shape)
{
    size_t bytes = bytes_of(shape);
    uint8_t *file = allocate(bytes);
    for (size_t at = 0; at < HEADER_BYTES; at++) {
        for (uint32_t flip = 1; flip < 256; flip++) {
            make_header(file, shape, bytes);
            file[at] ^= (uint8_t) flip;
            moev_status status = load(file, bytes);
            if (at < 16 || (at >= 52 && at < 56) || at >= 60) {
                CHECK(status == MOEV_ERR_FILE, "byte %zu changed by %u", at, flip);
            }
        }
    }

    /* Sizes that overflow when they are multiplied. */
    static const uint32_t large[] = {0,         1,        2,        1u << 16,       132104,
                                     132105,    1u << 30, 1u << 31, (1u << 31) + 2, UINT32_MAX - 1,
                                     UINT32_MAX};
    enum { LARGE = sizeof large / sizeof large[0] };
    for (size_t a = 16; a < 52; a += 4) {
        for (size_t b = a; b < 52; b += 4) {
            for (size_t i = 0; i < LARGE * LARGE; i++) {
                make_header(file, shape, bytes);
                put_u32(file, a, large[i / LARGE]);
                put_u32(file, b, large[i % LARGE]);
                load(file, bytes);
            }
        }
    }
    free(file);
}

/* A file that ends before its first array, but has more layers and experts than
 * could ever be counted. Takes forever if the loops don't stop. */
static void test_endless(void)
{
    sizes shape = shapes[0];
    shape.layers = UINT32_MAX;
    shape.experts = UINT32_MAX;
    for (size_t bytes = HEADER_BYTES; bytes <= 192; bytes += 8) {
        uint8_t *file = allocate(bytes);
        make_header(file, &shape, bytes);
        CHECK(load(file, bytes) == MOEV_ERR_FILE, "%zu bytes", bytes);
        free(file);
    }
}

/* One wrong size at a time. */
static void test_refused_sizes(void)
{
    static const struct {
        size_t at;
        uint32_t value;
    } wrong[] = {
        {16, 0},          {16, 132108},     {20, 0}, {20, 132105},     {24, 0},
        {28, 0},          {28, 12},         {28, 5}, {32, 0},          {36, 0},
        {36, 4},          {40, 0},          {44, 0}, {48, 65},         {56, 0x80000000},
        {56, 0x7f800000}, {56, 0x7fc00000}, {56, 0}, {56, 0xb727c5ac}, /* eps: -0, infinite, not a
                                                                          number, 0, -1e-5 */
    };
    const sizes *shape = &shapes[1];
    size_t bytes = bytes_of(shape);
    uint8_t *file = allocate(bytes);
    for (size_t i = 0; i < sizeof wrong / sizeof wrong[0]; i++) {
        make_header(file, shape, bytes);
        put_u32(file, wrong[i].at, wrong[i].value);
        CHECK(load(file, bytes) == MOEV_ERR_SHAPE, "%u at %zu", wrong[i].value, wrong[i].at);
    }
    free(file);
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    for (size_t i = 0; i < SHAPES; i++) {
        test_whole_and_cut(&shapes[i]);
        test_damaged_header(&shapes[i]);
        test_runs(&shapes[i]);
    }
    test_endless();
    test_refused_sizes();
    return EXIT_SUCCESS;
}
