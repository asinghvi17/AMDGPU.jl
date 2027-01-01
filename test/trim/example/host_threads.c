#include <julia.h>
#include <julia_threads.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

static int (*check)(void);

static void *worker(void *unused) {
    (void)unused;
    jl_adopt_thread();
    int result = check();
    /* A C thread waiting or exiting must not block Julia's garbage collector. */
    jl_gc_safe_enter((jl_ptls_t)jl_get_ptls_states());
    return (void *)(intptr_t)result;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s <library> [ROCm root for emulator]\n", argv[0]);
        return 2;
    }
    if (argc == 3) {
        const char *names[] = {"libhsa-runtime64.so", "libamd_comgr.so", "libamdhip64.so"};
        for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            char path[4096];
            int length = snprintf(path, sizeof(path), "%s/lib/%s", argv[2], names[i]);
            if (length < 0 || (size_t)length >= sizeof(path) ||
                !dlopen(path, RTLD_LAZY | RTLD_GLOBAL)) {
                fprintf(stderr, "Cannot preload ROCm library %s\n", names[i]);
                return 2;
            }
        }
    }
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    int (*count_threads)(void) = (int (*)(void))dlsym(library, "runtime_threads");
    check = (int (*)(void))dlsym(library, "check_increment");
    if (!check || !count_threads || count_threads() < 4) {
        fprintf(stderr, "Build the example with four Julia threads\n");
        return 2;
    }

    pthread_t threads[4];
    unsigned started = 0;
    int result = 0;
    jl_ptls_t ptls = (jl_ptls_t)jl_get_ptls_states();
    int8_t state = jl_gc_safe_enter(ptls);
    for (; started < 4; ++started) {
        if (pthread_create(&threads[started], NULL, worker, NULL)) {
            result = 2;
            break;
        }
    }
    for (unsigned i = 0; i < started; ++i) {
        void *status;
        if (pthread_join(threads[i], &status) || (intptr_t)status != 0) result = 1;
    }
    jl_gc_safe_leave(ptls, state);
    printf("Four foreign threads: %s\n", result == 0 ? "PASS" : "FAIL");
    return result;
}
