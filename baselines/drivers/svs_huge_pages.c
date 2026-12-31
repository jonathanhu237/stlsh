// SVS maps its memory itself, so malloc's setting for 2 MB pages does not reach it. Loaded with LD_PRELOAD, this asks for 2 MB pages for
// every private anonymous mapping of 2 MB or more, as malloc does for the other methods. SVS maps with MAP_POPULATE, which fills the
// mapping with 4 KB pages before anyone can ask, so the mapping is made without it and filled after the request.
//   gcc -O2 -shared -fPIC baselines/drivers/svs_huge_pages.c -o svs_huge_pages.so -ldl
//   LD_PRELOAD=$PWD/svs_huge_pages.so python3 baselines/libraries.py ...
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/types.h>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    static void *(*real)(void *, size_t, int, int, int, off_t);
    if (!real) real = (void *(*)(void *, size_t, int, int, int, off_t))dlsym(RTLD_NEXT, "mmap");
    const int big = (flags & MAP_ANONYMOUS) && (flags & MAP_PRIVATE) && !(flags & MAP_HUGETLB) && (prot & PROT_WRITE) && length >= (2u << 20);
    void *p = real(addr, length, prot, big ? flags & ~MAP_POPULATE : flags, fd, offset);
    if (big && p != MAP_FAILED) {
        madvise(p, length, MADV_HUGEPAGE);
        if (flags & MAP_POPULATE) madvise(p, length, MADV_POPULATE_WRITE);
    }
    return p;
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off_t offset) { return mmap(addr, length, prot, flags, fd, offset); }
