#pragma once
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>

static int bench_core(int i) {
    const char *p = getenv("BENCH_CPUS");
    while (i-- > 0) {
        p = strchr(p, ',');
        if (!p) abort();
        ++p;
    }
    return atoi(p);
}

static void bench_worker(int i, pthread_t *thread, void *(*start)(void *), void *arg) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(bench_core(i), &one);
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) ||
        pthread_attr_setaffinity_np(&attr, sizeof(one), &one) ||
        pthread_create(thread, &attr, start, arg)) abort();
    pthread_attr_destroy(&attr);
}
