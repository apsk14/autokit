/* Fold counter shared by every process of an agent run.
 *
 * A memory-mapped file holds atomic 64-bit counters: CHARGED slots (judge folds that count against the
 * fold budget), LOGGED slots (calls that are only recorded), and the budget's limit. Callers:
 *   - this library, preloaded into every process of the sandbox: it defines `fold`, which libRNA's own
 *     code (RNAinverse's walk, for one) reaches through the PLT, so folds made inside the library are
 *     counted without touching libRNA;
 *   - the Python wrapper (sitecustomize.py), through ctypes, for calls that go straight to the library
 *     from Python (those bypass the preload) and for the free functions it only logs;
 *   - the harness, for submission checks.
 * It changes no result: `fold` counts and forwards to libRNA's own function.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC 0x52494230434e5430ULL
#define NCHARGED 8
#define NLOGGED 32
#define SLOT_INTERNAL 1   /* folds made inside libRNA (RNAinverse's walk, ...) */

struct hdr {
    uint64_t magic;
    uint64_t limit;                 /* 0: no cap */
    uint64_t charged[NCHARGED];
    uint64_t logged[NLOGGED];
};

static struct hdr *H;

int ribo_attach(const char *path, int create) {
    int fd = open(path, O_RDWR | (create ? O_CREAT : 0), 0600);
    if (fd < 0) return -1;
    if (create && ftruncate(fd, 4096) != 0) { close(fd); return -2; }
    void *m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -3;
    H = (struct hdr *)m;
    if (create) {
        memset(H, 0, sizeof *H);
        __atomic_store_n(&H->magic, MAGIC, __ATOMIC_SEQ_CST);
    } else if (H->magic != MAGIC) {
        H = NULL;
        return -4;
    }
    return 0;
}

__attribute__((constructor)) static void autoattach(void) {
    const char *p = getenv("RIBO_COUNTER");
    if (p && *p) ribo_attach(p, 0);
}

uint64_t ribo_total(void) {
    uint64_t s = 0;
    if (!H) return 0;
    for (int i = 0; i < NCHARGED; i++) s += __atomic_load_n(&H->charged[i], __ATOMIC_RELAXED);
    return s;
}
uint64_t ribo_get(int slot) { return H && slot >= 0 && slot < NCHARGED ? __atomic_load_n(&H->charged[slot], __ATOMIC_RELAXED) : 0; }
uint64_t ribo_get_logged(int slot) { return H && slot >= 0 && slot < NLOGGED ? __atomic_load_n(&H->logged[slot], __ATOMIC_RELAXED) : 0; }
void ribo_set_limit(uint64_t n) { if (H) __atomic_store_n(&H->limit, n, __ATOMIC_SEQ_CST); }
uint64_t ribo_limit(void) { return H ? __atomic_load_n(&H->limit, __ATOMIC_RELAXED) : 0; }
int ribo_over(void) {
    if (!H) return 0;
    uint64_t lim = __atomic_load_n(&H->limit, __ATOMIC_RELAXED);
    return lim && ribo_total() >= lim;
}
int ribo_active(void) { return H != NULL; }
void ribo_add(int slot, uint64_t n) { if (H && slot >= 0 && slot < NCHARGED) __atomic_fetch_add(&H->charged[slot], n, __ATOMIC_RELAXED); }
void ribo_log(int slot) { if (H && slot >= 0 && slot < NLOGGED) __atomic_fetch_add(&H->logged[slot], 1, __ATOMIC_RELAXED); }

/* ---- interposed fold ---------------------------------------------------------------------------- */

typedef float (*fold_fn)(const char *, char *);
static fold_fn real_fold;

static int find_librna(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    if (info->dlpi_name && strstr(info->dlpi_name, "libRNA.so")) {
        *(const char **)data = info->dlpi_name;
        return 1;
    }
    return 0;
}

static void say(const char *msg) { ssize_t r = write(2, msg, strlen(msg)); (void)r; }

float fold(const char *seq, char *structure) {
    if (!real_fold) {
        const char *name = NULL;
        dl_iterate_phdr(find_librna, &name);
        void *h = name ? dlopen(name, RTLD_NOLOAD | RTLD_LAZY) : NULL;
        if (h) real_fold = (fold_fn)dlsym(h, "fold");
        if (!real_fold) { say("ribo_count: cannot find libRNA's fold\n"); _exit(70); }
    }
    if (H) {
        if (ribo_over()) {
            say("fold budget used up: this process was ended inside a library call\n");
            _exit(75);
        }
        __atomic_fetch_add(&H->charged[SLOT_INTERNAL], 1, __ATOMIC_RELAXED);
    }
    return real_fold(seq, structure);
}
