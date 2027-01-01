#include "moev/model.h"

#include <float.h>
#include <stdbool.h>

enum { HEADER_BYTES = 72, FILE_ALIGN = 64, FILE_VERSION = 1 };

static uint32_t read_u32(const uint8_t *bytes)
{
    return (uint32_t) bytes[0] | (uint32_t) bytes[1] << 8 | (uint32_t) bytes[2] << 16 |
           (uint32_t) bytes[3] << 24;
}

static float read_float(const uint8_t *bytes)
{
    union {
        uint32_t bits;
        float value;
    } number = {.bits = read_u32(bytes)};
    return number.value;
}

static moev_status read_header(const uint8_t *file, size_t file_bytes, moev_model *model)
{
    static const char magic[8] = {'M', 'O', 'E', 'V', 'O', 'L', 'M', 'O'};
    if ((uintptr_t) file % FILE_ALIGN != 0 || file_bytes < HEADER_BYTES) {
        return MOEV_ERR_FILE;
    }
    for (size_t i = 0; i < sizeof magic; i++) {
        if (file[i] != (uint8_t) magic[i]) {
            return MOEV_ERR_FILE;
        }
    }
    uint64_t size = read_u32(file + 64) | (uint64_t) read_u32(file + 68) << 32;
    if (read_u32(file + 8) != FILE_VERSION || read_u32(file + 12) != MOEV_PANEL_COLS ||
        read_u32(file + 52) != 0 || read_u32(file + 60) != 0 || size != file_bytes) {
        return MOEV_ERR_FILE;
    }

    *model = (moev_model){
        .width = read_u32(file + 16),
        .hidden = read_u32(file + 20),
        .num_layers = read_u32(file + 24),
        .heads = read_u32(file + 28),
        .num_experts = read_u32(file + 32),
        .experts_per_token = read_u32(file + 36),
        .words = read_u32(file + 40),
        .positions = read_u32(file + 44),
        .end_token = read_u32(file + 48),
        .eps = read_float(file + 56),
    };
    bool fits = model->width > 0 && model->width <= MOEV_MAX_DEPTH && model->hidden > 0 &&
                model->hidden <= MOEV_MAX_DEPTH && model->num_layers > 0 && model->heads > 0 &&
                model->width % (2 * (size_t) model->heads) == 0 && model->experts_per_token > 0 &&
                model->experts_per_token <= model->num_experts && model->positions > 0 &&
                model->end_token < model->words && model->eps > 0.0f && model->eps <= FLT_MAX;
    return fits ? MOEV_OK : MOEV_ERR_SHAPE;
}

/* Gives out the arrays of a file one after the other. */
typedef struct {
    const uint8_t *file;
    size_t size;
    size_t at;
    bool fits; /* false once an array doesn't fit */
} cursor;

/* The next array has rows * cols values. Both are at least 1. */
static const void *take(cursor *c, size_t rows, size_t cols, size_t value_bytes)
{
    size_t start = (c->at + FILE_ALIGN - 1) / FILE_ALIGN * FILE_ALIGN;
    if (!c->fits || start > c->size || cols > (c->size - start) / value_bytes / rows) {
        c->fits = false;
        return NULL;
    }
    c->at = start + rows * cols * value_bytes;
    return c->file + start;
}

static const float *take_floats(cursor *c, size_t rows, size_t cols)
{
    return take(c, rows, cols, sizeof(float));
}

static moev_linear_i8 take_matrix(cursor *c, size_t outputs, size_t inputs)
{
    moev_linear_i8 matrix = {.weights = {.cols = outputs, .depth = inputs}};
    matrix.scales = take_floats(c, 1, outputs);
    matrix.weights.data = take(c, moev_panel_count(outputs), inputs * MOEV_PANEL_COLS, 1);
    return matrix;
}

/* Goes through all arrays, and returns whether they fill the file exactly. Stores
 * the layers and experts, unless these are NULL. */
static bool walk(const uint8_t *file, size_t file_bytes, moev_model *model,
                 moev_model_layer *layers, moev_expert *experts)
{
    cursor c = {.file = file, .size = file_bytes, .at = HEADER_BYTES, .fits = true};
    const size_t width = model->width;
    const size_t half = width / model->heads / 2;

    model->embeddings = take_floats(&c, model->words, width);
    const float *cosines = take_floats(&c, model->positions, half);
    const float *sines = take_floats(&c, model->positions, half);
    /* Every array moves the cursor, so a wrong number of layers or experts ends
     * the loops when the file ends. */
    for (size_t i = 0; i < model->num_layers && c.fits; i++) {
        moev_model_layer layer;
        layer.attention_norm = take_floats(&c, 1, width);
        layer.attention = (moev_attention){.width = width,
                                           .heads = model->heads,
                                           .eps = model->eps,
                                           .cosines = cosines,
                                           .sines = sines,
                                           .positions = model->positions};
        layer.attention.q = take_matrix(&c, width, width);
        layer.attention.k = take_matrix(&c, width, width);
        layer.attention.v = take_matrix(&c, width, width);
        layer.attention.o = take_matrix(&c, width, width);
        layer.attention.q_norm = take_floats(&c, 1, width);
        layer.attention.k_norm = take_floats(&c, 1, width);
        layer.moe_norm = take_floats(&c, 1, width);
        layer.moe = (moev_moe){.width = width,
                               .hidden = model->hidden,
                               .num_experts = model->num_experts,
                               .experts_per_token = model->experts_per_token,
                               .experts = experts};
        layer.moe.router = take_floats(&c, width, model->num_experts);
        for (size_t e = 0; e < model->num_experts && c.fits; e++) {
            moev_expert expert;
            expert.gate = take_matrix(&c, model->hidden, width);
            expert.up = take_matrix(&c, model->hidden, width);
            expert.down = take_matrix(&c, width, model->hidden);
            if (experts) {
                *experts++ = expert;
            }
        }
        if (layers) {
            layers[i] = layer;
        }
    }
    model->layers = layers;
    model->norm = take_floats(&c, 1, width);
    model->output = take_matrix(&c, model->words, width);
    take(&c, 1, 0, 1); /* the end is aligned too */
    return c.fits && c.at == file_bytes;
}

/* Checks the whole file, and describes all but the layers. */
static moev_status check(const void *file, size_t file_bytes, moev_model *model)
{
    moev_status status = read_header(file, file_bytes, model);
    if (status != MOEV_OK) {
        return status;
    }
    return walk(file, file_bytes, model, NULL, NULL) ? MOEV_OK : MOEV_ERR_FILE;
}

/* The experts come after all layers. Can't overflow, because the file holds more
 * than this for each layer and expert. */
size_t moev_model_memory_bytes(const void *file, size_t file_bytes)
{
    moev_model model;
    if (check(file, file_bytes, &model) != MOEV_OK) {
        return 0;
    }
    return model.num_layers * (sizeof(moev_model_layer) + model.num_experts * sizeof(moev_expert));
}

moev_status moev_model_load(const void *file, size_t file_bytes, void *memory, moev_model *model)
{
    moev_model checked;
    moev_status status = check(file, file_bytes, &checked);
    if (status != MOEV_OK) {
        return status;
    }
    moev_model_layer *layers = memory;
    walk(file, file_bytes, &checked, layers,
         (moev_expert *) (void *) (layers + checked.num_layers));
    *model = checked;
    return MOEV_OK;
}
