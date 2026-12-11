// Raw memory-pattern calibration mimicking BH add/sub/copy on 9,012,004 doubles.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 9012004
#define T 4

static double *A[T], *B[T], *C[T];

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

struct arg { int i; int op; double dt; };

static void *worker(void *p) {
    struct arg *a = (struct arg *)p;
    int i = a->i;
    double t0 = now_s();
    if (a->op == 0) {  // in-place add C += A (traffic 2r + 1w, matches BH iadd)
        for (long k = 0; k < N; ++k) C[i][k] += A[i][k];
    } else if (a->op == 1) {  // in-place sub C -= A (matches BH isub)
        for (long k = 0; k < N; ++k) C[i][k] -= A[i][k];
    } else if (a->op == 2) {  // copy A -> C
        memcpy(C[i], A[i], N * sizeof(double));
    } else {  // memset C
        memset(C[i], 0, N * sizeof(double));
    }
    a->dt = now_s() - t0;
    return NULL;
}

static double run_single(int op, int reps) {
    struct arg a = {0, op, 0};
    worker(&a);  // warm
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        struct arg x = {0, op, 0};
        worker(&x);
        if (x.dt < best) best = x.dt;
    }
    return best;
}

static double run_parallel(int op, int rounds) {
    double best_wall = 1e9;
    for (int r = 0; r < rounds; ++r) {
        pthread_t th[T];
        struct arg args[T];
        double t0 = now_s();
        for (int i = 0; i < T; ++i) {
            args[i] = (struct arg){i, op, 0};
            pthread_create(&th[i], NULL, worker, &args[i]);
        }
        for (int i = 0; i < T; ++i) pthread_join(th[i], NULL);
        double wall = now_s() - t0;
        if (wall < best_wall) best_wall = wall;
        if (r == rounds - 1) {
            double mx = 0;
            for (int i = 0; i < T; ++i) if (args[i].dt > mx) mx = args[i].dt;
            printf("    last round per-thread max %.2fms\n", mx * 1e3);
        }
    }
    return best_wall;
}

int main(void) {
    for (int i = 0; i < T; ++i) {
        A[i] = aligned_alloc(64, N * sizeof(double));
        B[i] = aligned_alloc(64, N * sizeof(double));
        C[i] = aligned_alloc(64, N * sizeof(double));
        for (long k = 0; k < N; ++k) { A[i][k] = (double)k * 1e-12; B[i][k] = 1.0; C[i][k] = 0.5; }
    }
    const char *names[] = {"add C=A+B", "sub C=A-B", "copy memcpy", "reset memset"};
    for (int op = 0; op < 4; ++op) {
        double s = run_single(op, 11);
        double p = run_parallel(op, 9);
        printf("%-14s single min %7.2fms | par4 wall min %7.2fms | ratio %.2f\n",
               names[op], s * 1e3, p * 1e3, p / s);
    }
    // prevent optimization
    double sink = 0;
    for (int i = 0; i < T; ++i) sink += C[i][N - 1];
    printf("sink=%g\n", sink);
    return 0;
}
