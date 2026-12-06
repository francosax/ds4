#define DS4_NO_GPU
#ifndef __APPLE__
#include <pthread.h>
static int test_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
#define pthread_create test_pthread_create
#endif
#include "../ds4.c"
#ifndef __APPLE__
#undef pthread_create
static int thread_budget = -1;
static int test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                               void *(*start)(void *), void *arg) {
    if (!thread_budget) return EAGAIN;
    if (thread_budget > 0) thread_budget--;
    return pthread_create(thread,attr,start,arg);
}
#endif
#include <assert.h>
#include <sys/wait.h>

static void u32(FILE *f, uint32_t n) { assert(fwrite(&n, 4, 1, f) == 1); }
static void u64(FILE *f, uint64_t n) { assert(fwrite(&n, 8, 1, f) == 1); }
static void str(FILE *f, const char *s) { u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static uint16_t value(size_t row, size_t col) {
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f};
    return col < sizeof(edge)/sizeof(*edge) ? edge[col] : (uint16_t)(0x3000 + (row*17+col) % 4096);
}

static void fixture(const char *path, bool bad_alignment, uint32_t type) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, 1); u64(f, 1); u32(f, 0); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, 160); u64(f, 1000); u32(f, type);
    uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start + (bad_alignment ? 1 : 0));
    assert(!fseek(f, (long)start, SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fseek(f, 65536, SEEK_SET));
    for (size_t r = 0; r < 1000; r++) {
        for (size_t c = 0; c < 160; c++) {
            uint16_t v = value(r, c);
            uint8_t bytes[2] = {v & 255, v >> 8};
            assert(fwrite(bytes, 2, 1, f) == 1);
        }
    }
    if (bad_alignment) fputc(0, f);
    assert(!fclose(f));
}

int main(void) {
    char path[] = "/tmp/ds4-qwen-ngrams-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    fixture(path, false, 30);
    ds4_model m;
    model_open(&m, path, false, false);
    assert(m.size == 65536 && m.file_size == 65536 + 320000);
    assert(m.ngram_fd >= 0 && m.ngram_tensor && m.max_tensor_bytes == 4);
    assert(*(const float *)tensor_data(&m, model_find_tensor(&m, "token_embd.weight")) == 1.0f);
    enum { N = 9001 };
    uint32_t *rows = malloc(N * sizeof(*rows));
    float *out = malloc((size_t)N * 160 * sizeof(*out));
    assert(rows && out);
    for (size_t i = 0; i < N; i++) rows[i] = (i * 173u) % 1000;
    rows[1] = rows[0]; rows[N-1] = 999;
    const size_t sizes[] = {0,16,255,256,257,4095,4096,4097,N};
    for (size_t ni = 0; ni < sizeof(sizes)/sizeof(*sizes); ni++) {
        size_t n = sizes[ni];
        assert(qwen4_ngram_read(&m, rows, n, out));
        for (size_t i = 0; i < n; i++) {
            for (size_t c = 0; c < 160; c++) {
                uint32_t bits, expected = (uint32_t)value(rows[i], c) << 16;
                memcpy(&bits, out + i*160+c, 4);
                assert(bits == expected);
            }
        }
    }
#ifndef __APPLE__
    const int budgets[] = {0,1,7};
    for (size_t bi = 0; bi < sizeof(budgets)/sizeof(*budgets); bi++) {
        thread_budget = budgets[bi];
        memset(out,0xff,(size_t)N*160*sizeof(*out));
        assert(qwen4_ngram_read(&m,rows,N,out));
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 160; c++) {
            uint32_t bits;
            memcpy(&bits,out+i*160+c,4);
            assert(bits == (uint32_t)value(rows[i],c)<<16);
        }
    }
    thread_budget = -1;
#endif
    /* the resident view returns the same rows without touching the row descriptor */
    {
        ds4_model r;
        model_open(&r, path, false, false);
        double seconds = -1.0;
        assert(model_qwen_ngrams_make_resident(&r, false, &seconds));
        assert(r.ngram_map && r.ngram_map_bytes == 320000 && !r.ngram_locked && seconds >= 0.0);
        assert(!model_qwen_ngrams_make_resident(&r, false, NULL));      /* only once */
        const int row_fd = r.ngram_fd;
        r.ngram_fd = open("/dev/null", O_RDONLY);       /* a disk read would now come back short */
        assert(r.ngram_fd >= 0);
        memset(out, 0xff, (size_t)N * 160 * sizeof(*out));
        assert(qwen4_ngram_read(&r, rows, N, out));
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 160; c++) {
            uint32_t bits;
            memcpy(&bits, out + i*160+c, 4);
            assert(bits == (uint32_t)value(rows[i], c) << 16);
        }
        close(r.ngram_fd);
        r.ngram_fd = row_fd;
        model_close(&r);
        assert(!r.ngram_map && !r.ngram_map_bytes);
        /* the background loader ends in the same state; closing stops it */
        model_open(&r, path, false, false);
        assert(model_qwen_ngrams_make_resident_background(&r, false) && r.ngram_loader_started);
        assert(!model_qwen_ngrams_make_resident_background(&r, false));      /* only once */
        assert(!model_qwen_ngrams_make_resident(&r, false, NULL));
        for (int i = 0; i < 5000 && !model_ngram_map(&r); i++) usleep(1000);
        assert(model_ngram_map(&r) && r.ngram_map_bytes == 320000 && !r.ngram_locked);
        {
            const int fd0 = r.ngram_fd;
            r.ngram_fd = open("/dev/null", O_RDONLY);
            assert(r.ngram_fd >= 0);
            memset(out, 0xff, (size_t)N * 160 * sizeof(*out));
            assert(qwen4_ngram_read(&r, rows, N, out));
            for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 160; c++) {
                uint32_t bits;
                memcpy(&bits, out + i*160+c, 4);
                assert(bits == (uint32_t)value(rows[i], c) << 16);
            }
            close(r.ngram_fd);
            r.ngram_fd = fd0;
        }
        model_close(&r);
        assert(!r.ngram_map && !r.ngram_loader_started);
        /* a loader told to stop before it starts leaves the disk path */
        model_open(&r, path, false, false);
        r.ngram_loader_stop = 1;
        assert(!model_qwen_ngrams_load(&r, false, &r.ngram_loader_stop, NULL) && errno == ECANCELED);
        assert(!model_ngram_map(&r) && qwen4_ngram_read(&r, rows, 16, out));
        model_close(&r);
        /* pinning a table this small is within any RLIMIT_MEMLOCK */
        model_open(&r, path, false, false);
        assert(model_qwen_ngrams_make_resident(&r, true, NULL) && r.ngram_locked);
        assert(qwen4_ngram_read(&r, rows, 16, out));
        model_close(&r);
    }
#ifndef __APPLE__
    /* rows queued ahead of a decode read: the bookkeeping of the hints */
    {
        const ds4_shape saved_shape = g_ds4_shape;
        const ds4_qwen4_ple_hash saved_hash = g_ds4_qwen4_ple;
        g_ds4_shape.n_ple_ngram = 3;
        g_ds4_shape.n_ple_heads_per_ngram = 8;
        g_ds4_shape.ple_eos_id = 7;
        g_ds4_shape.n_vocab = 5000;
        memset(&g_ds4_qwen4_ple, 0, sizeof(g_ds4_qwen4_ple));
        g_ds4_qwen4_ple.multiplier[0] = 0x9e3779b1u;
        g_ds4_qwen4_ple.multiplier[1] = 0x85ebca77u;
        g_ds4_qwen4_ple.multiplier[2] = 0xc2b2ae3du;
        enum { H = 16 };
        assert(DS4_N_PLE_HEADS == H);
        for (uint32_t i = 0; i < H; i++) {
            g_ds4_qwen4_ple.head_vocab[i] = 59u + i % 3u;
            g_ds4_qwen4_ple.head_offset[i] = i * 62u;
        }
        g_ds4_qwen4_ple.n_heads = H;
        g_ds4_qwen4_ple.n_rows = 1000;
        int prev[DS4_MAX_PLE_NGRAM], walk[DS4_MAX_PLE_NGRAM];
        uint32_t ids[3 * H], scratch[DS4_MAX_PLE_HEADS];
        for (int i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev[i] = 7;
        qwen4_ple_step(11, prev, scratch);
        qwen4_ple_step(12, prev, scratch);
        const int toks[3] = {100, 200, 300};
        memcpy(walk, prev, sizeof(walk));
        for (int t = 0; t < 3; t++) qwen4_ple_step(toks[t], walk, ids + t * H);
        assert(memcmp(ids, ids + H, sizeof(uint32_t) * H) && memcmp(ids + H, ids + 2 * H, sizeof(uint32_t) * H));

        qwen4_ngram_hints h = {0};
        assert(qwen4_ngram_hint(&h, &m, prev, 40, 0, toks[0]));
        assert(!qwen4_ngram_hint(&h, &m, prev, 40, 0, toks[0]));       /* queued already */
        assert(!qwen4_ngram_hint(&h, &m, prev, 40, 2, toks[2]));       /* no hint for the token before */
        assert(qwen4_ngram_hint(&h, &m, prev, 40, 1, toks[1]));
        assert(qwen4_ngram_hint(&h, &m, prev, 40, 2, toks[2]) && h.tokens == 3);
        /* each hinted token carries the context of the ones before it */
        assert(qwen4_ngram_hints_take(&h, 40, ids, 3) == 3 && h.hit == 3 && h.miss == 0 && h.none == 0);
        assert(h.tokens == 0 && qwen4_ngram_hints_take(&h, 40, ids, 3) == 0 && h.none == 3);    /* consumed */
        /* a wrong second guess: the first token only */
        assert(qwen4_ngram_hint(&h, &m, prev, 40, 0, toks[0]) && qwen4_ngram_hint(&h, &m, prev, 40, 1, 201) &&
               qwen4_ngram_hint(&h, &m, prev, 40, 2, toks[2]));
        assert(qwen4_ngram_hints_take(&h, 40, ids, 3) == 1 && h.hit == 4 && h.miss == 2);
        /* hints for another position */
        assert(qwen4_ngram_hint(&h, &m, prev, 40, 0, toks[0]));
        assert(qwen4_ngram_hints_take(&h, 41, ids, 3) == 0 && h.hit == 4 && h.miss == 2);
        /* a new first token drops the later ones; a new position drops all */
        assert(qwen4_ngram_hint(&h, &m, prev, 50, 0, toks[0]) && qwen4_ngram_hint(&h, &m, prev, 50, 1, toks[1]));
        assert(qwen4_ngram_hint(&h, &m, prev, 50, 0, 101) && h.tokens == 1);
        assert(qwen4_ngram_hint(&h, &m, prev, 51, 0, toks[0]) && h.tokens == 1 && h.pos == 51);
        /* one decode token, and fewer tokens read than hinted */
        assert(qwen4_ngram_hints_take(&h, 51, ids, 1) == 1 && h.hit == 5);
        assert(qwen4_ngram_hint(&h, &m, prev, 52, 0, toks[0]) && qwen4_ngram_hint(&h, &m, prev, 52, 1, toks[1]));
        assert(qwen4_ngram_hints_take(&h, 52, ids, 1) == 1 && h.hit == 6 && h.miss == 2);
        /* refused: index, token id, a resident table */
        assert(!qwen4_ngram_hint(&h, &m, prev, 60, QWEN4_NGRAM_HINT_TOKENS, toks[0]));
        assert(!qwen4_ngram_hint(&h, &m, prev, 60, 0, -1) && !qwen4_ngram_hint(&h, &m, prev, 60, 0, 5000));
        {
            ds4_model r;
            model_open(&r, path, false, false);
            assert(model_qwen_ngrams_make_resident(&r, false, NULL));
            assert(!qwen4_ngram_hint(&h, &r, prev, 61, 0, toks[0]));
            model_close(&r);
        }
        /* a slow decode read opens the guessing window, fast ones close it */
        const uint64_t slow0 = h.slow_reads;
        qwen4_ngram_hints_read_time(&h, 1, 1e-3);
        assert(h.cold_credit == 64 && h.slow_reads == slow0 + 1);
        qwen4_ngram_hints_read_time(&h, 3, 1e-5);
        assert(h.cold_credit == 63);
        qwen4_ngram_hints_read_time(&h, 4096, 1.0);        /* a prefill batch says nothing */
        assert(h.cold_credit == 63 && h.slow_reads == slow0 + 1);
        /* the hinted read returns the rows of the plain read */
        float *plain = malloc(3 * H * 160 * sizeof(float)), *hinted = malloc(3 * H * 160 * sizeof(float));
        assert(plain && hinted && qwen4_ngram_read(&m, ids, 3 * H, plain));
        for (uint32_t k = 0; k <= 3; k++) {
            memset(hinted, 0xff, 3 * H * 160 * sizeof(float));
            assert(qwen4_ngram_read_hinted(&m, ids, 3, k, hinted));
            assert(!memcmp(plain, hinted, 3 * H * 160 * sizeof(float)));
        }
        uint32_t bad[3 * H];
        memcpy(bad, ids, sizeof(bad));
        bad[2 * H + 3] = 1000;
        assert(!qwen4_ngram_read_hinted(&m, bad, 3, 1, hinted) && errno == EINVAL);
        free(plain); free(hinted);
        g_ds4_shape = saved_shape;
        g_ds4_qwen4_ple = saved_hash;
    }
#endif
    uint32_t invalid = 1000;
    assert(!qwen4_ngram_read(&m, &invalid, 1, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, rows, SIZE_MAX, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, NULL, 1, out) && errno == EINVAL);
    fd = open(path, O_WRONLY);
    assert(fd >= 0);
    uint8_t nan[2] = {0xc0, 0x7f};
    assert(pwrite(fd, nan, 2, 65536) == 2);
    uint32_t first = 0;
    assert(!qwen4_ngram_read(&m, &first, 1, out) && errno == EDOM);
    assert(!qwen4_ngram_read(&m, rows, N, out) && errno == EDOM);
    uint16_t zero = 0;
    assert(pwrite(fd,&zero,2,65536) == 2);
    assert(qwen4_ngram_read(&m,rows,N,out));
    assert(!ftruncate(fd, 65536 + 320000 - 1));
    uint32_t last = 999;
    assert(!qwen4_ngram_read(&m, &last, 1, out) && errno == EIO);
    assert(!qwen4_ngram_read(&m,rows,N,out) && errno == EIO);
    close(fd);
    model_close(&m);
    assert(m.ngram_fd == -1 && !m.ngram_tensor);
    for (int bad = 0; bad < 4; bad++) {
        fixture(path, bad == 0, bad == 1 ? 1 : bad == 2 ? 3 : 30);
        if (bad == 3) assert(!truncate(path, 65536 + 320000 - 1));
        pid_t pid = fork();
        assert(pid >= 0);
        if (!pid) { model_open(&m, path, false, false); _exit(0); }
        int status;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) != 0);
    }
    free(rows); free(out); unlink(path);
    puts("Qwen BF16 n-grams: disk-only mapping, exact reads, batches, hints and errors OK");
    return 0;
}
