#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s <library> [ROCm root for emulator]\n", argv[0]);
        return 2;
    }
    /* Load before Julia can open these libraries with RTLD_DEEPBIND, which
       would bypass rocjitsu's libc interposition. No Julia preload is needed. */
    if (argc == 3) {
        const char *names[] = {"libhsa-runtime64.so", "libamd_comgr.so", "libamdhip64.so"};
        for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            char path[4096];
            int length = snprintf(path, sizeof(path), "%s/lib/%s", argv[2], names[i]);
            if (length < 0 || (size_t)length >= sizeof(path)) {
                fprintf(stderr, "ROCm path too long\n");
                return 2;
            }
            if (!dlopen(path, RTLD_LAZY | RTLD_GLOBAL)) {
                fprintf(stderr, "%s\n", dlerror());
                return 2;
            }
        }
    }
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    const char *symbol = getenv("TRIM_CHECK");
    if (!symbol) symbol = "check_increment";
    int (*check)(void) = (int (*)(void))dlsym(library, symbol);
    if (!check) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    int result = check();
    printf("CPU comparison: %s\n", result == 0 ? "PASS" : "FAIL");
    return result;
}
