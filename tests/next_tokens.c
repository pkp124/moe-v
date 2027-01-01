/* Runs a converted model on given texts, and prints what it would choose.
 *
 *   next_tokens FILE THREADS [VLEN] < texts
 *
 * Each line of the input is a text: the number of tokens in its prompt, then all its
 * tokens. The prompt is computed at once, and the others one by one. For each token
 * after the prompt, prints the token that the model chooses, and by how much the score
 * of the given one is above the best other.
 *
 * If MOEV_TRACE names a file, records what each thread does and writes it there. */
#define _POSIX_C_SOURCE 200809L /* open, mmap, getline, posix_memalign, pthread_barrier_t */
#include "moev/model.h"
#include "moev/trace.h"
#include "test_support.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MAX_THREADS = 64 };

static pthread_barrier_t barrier;
static moev_model_pass pass;

static void wait_for_all(void *context)
{
    (void) context;
    pthread_barrier_wait(&barrier);
}

static void *allocate(size_t bytes)
{
    void *memory;
    CHECK(posix_memalign(&memory, MOEV_WORKSPACE_ALIGN, bytes) == 0, "no memory for %zu bytes",
          bytes);
    return memory;
}

static void *thread_main(void *hart)
{
    moev_model_forward(&pass, *(const uint32_t *) hart);
    return NULL;
}

static void forward(void)
{
    pthread_t threads[MAX_THREADS];
    uint32_t harts[MAX_THREADS];
    for (uint32_t h = 0; h < pass.num_workers; h++) {
        harts[h] = h;
        CHECK(pthread_create(&threads[h], NULL, thread_main, &harts[h]) == 0, "thread %u", h);
    }
    for (uint32_t h = 0; h < pass.num_workers; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
    }
    CHECK(pass.status == MOEV_OK, "status %d", (int) pass.status);
}

static moev_model load(const char *path)
{
    int descriptor = open(path, O_RDONLY);
    struct stat info;
    CHECK(descriptor >= 0 && fstat(descriptor, &info) == 0, "can't open %s", path);
    size_t size = (size_t) info.st_size;
    void *file = mmap(NULL, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    CHECK(file != MAP_FAILED, "can't map %s", path);
    static void *memory; /* stays in use until the program ends */
    memory = allocate(moev_model_memory_bytes(file, size) + 1);
    moev_model model;
    moev_status status = moev_model_load(file, size, memory, &model);
    CHECK(status == MOEV_OK, "%s: status %d", path, (int) status);
    return model;
}

/* How far the score of a token is above the best other one. */
static double win(const float *scores, uint32_t words, uint32_t token)
{
    float best = -1e38f;
    for (uint32_t w = 0; w < words; w++) {
        best = w != token && scores[w] > best ? scores[w] : best;
    }
    return (double) scores[token] - (double) best;
}

static void run_text(const moev_model *model, const uint32_t *tokens, uint32_t count,
                     uint32_t prompt)
{
    moev_attention_cache cache = {.memory = allocate(moev_model_cache_bytes(model, count)),
                                  .capacity = count};
    pass.cache = &cache;
    pass.workspace = allocate(moev_model_workspace_bytes(model, prompt, count, pass.num_workers));
    for (uint32_t done = 0; done + 1 < count;) {
        pass.tokens = tokens + done;
        pass.num_tokens = done == 0 ? prompt : 1;
        forward();
        done += pass.num_tokens;
        if (done < count) {
            CHECK(tokens[done] < model->words, "token %u", tokens[done]);
            printf("%u %.6f\n", pass.next, win(pass.scores, model->words, tokens[done]));
            fflush(stdout);
        }
    }
    free(pass.workspace);
    free(cache.memory);
}

static uint64_t nanoseconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t) now.tv_sec * 1000000000 + (uint64_t) now.tv_nsec;
}

static void save_trace(const char *path)
{
    size_t bytes = (uintptr_t) moev_trace_end - (uintptr_t) moev_trace_begin;
    FILE *file = fopen(path, "wb");
    CHECK(file && fwrite(moev_trace_begin, 1, bytes, file) == bytes && fclose(file) == 0,
          "can't write %s", path);
}

int main(int argc, char **argv)
{
    CHECK(argc == 3 || argc == 4, "usage: next_tokens FILE THREADS [VLEN] < texts");
    if (argc == 4) {
        check_vlen(argv[3]);
    }
    moev_model model = load(argv[1]);
    uint32_t threads = (uint32_t) strtoul(argv[2], NULL, 10);
    CHECK(threads >= 1 && threads <= MAX_THREADS, "from 1 to %d threads", MAX_THREADS);

    moev_worker workers[MAX_THREADS];
    for (uint32_t h = 0; h < threads; h++) {
        workers[h] = (moev_worker){.fast_bytes = 16 << 10, .fetch = moev_fetch_to_cache};
    }
    float *scores = allocate(model.words * sizeof *scores);
    uint32_t *tokens = allocate(model.positions * sizeof *tokens);
    pass = (moev_model_pass){.model = &model,
                             .scores = scores,
                             .moe_schedule = &moev_default_schedule,
                             .matrix_schedule = &moev_default_schedule,
                             .workers = workers,
                             .num_workers = threads,
                             .barrier = wait_for_all};
    CHECK(pthread_barrier_init(&barrier, NULL, threads) == 0, "barrier");

    static const moev_trace_clock clock = {.now = nanoseconds, .ticks_per_second = 1000000000};
    const char *trace = getenv("MOEV_TRACE");
    for (uint32_t h = 0; trace && h < threads; h++) {
        moev_trace_start(&clock, h, threads, moev_hart_vlen());
    }

    char *line = NULL;
    size_t line_bytes = 0;
    while (getline(&line, &line_bytes, stdin) > 0) {
        char *at = line;
        uint32_t prompt = (uint32_t) strtoul(line, &at, 10);
        uint32_t count = 0;
        for (char *end;; at = end) {
            uint32_t token = (uint32_t) strtoul(at, &end, 10);
            if (end == at) {
                break;
            }
            CHECK(count < model.positions, "a text has more than %u tokens", model.positions);
            tokens[count++] = token;
        }
        CHECK(prompt >= 1 && prompt < count, "%u tokens with a prompt of %u", count, prompt);
        run_text(&model, tokens, count, prompt);
    }
    if (trace) {
        save_trace(trace);
    }
    free(line);
    free(tokens);
    free(scores);
    return EXIT_SUCCESS;
}
