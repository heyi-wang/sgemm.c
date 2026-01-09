#include "kernel.h"

#define min(x, y) ((x) < (y) ? (x) : (y))

#ifndef NTHREADS
    #define NTHREADS 8
#endif

#define MC (16 * (32 / NTHREADS) * NTHREADS)
#define NC (6 * (320 / NTHREADS) * NTHREADS)
#define KC 256

#ifndef OMP_SCHEDULE
    #define OMP_SCHEDULE auto
#endif

#define PRAGMA_OMP_PARALLEL_FOR \
    _Pragma("omp parallel for schedule(OMP_SCHEDULE) num_threads(NTHREADS)")

#define min(x, y) ((x) < (y) ? (x) : (y))

static float blockA_packed[MC * KC] __attribute__((aligned(64)));
static float blockB_packed[NC * KC] __attribute__((aligned(64)));

void pack_panelB(float* B, float* blockB_packed, int nr, int kc, int N) {
    for (int p = 0; p < kc; p++) {
        for (int j = 0; j < nr; j++) {
            *blockB_packed++ = B[p * N + j];
        }
        // for (int j = nr; j < 6; j++) {
        //     *blockB_packed++ = 0;
        // }
    }
}

void pack_blockB(float* B, float* blockB_packed, int nc, int kc, int N) {
    // PRAGMA_OMP_PARALLEL_FOR
#pragma omp parallel for schedule(dynamic) num_threads(NTHREADS)

    for (int j = 0; j < nc; j += 6) {
        int nr = min(6, nc - j);
        pack_panelB(&B[j], &blockB_packed[j * kc], nr, kc, N);
    }
}

void pack_panelA(float* A, float* blockA_packed, int mr, int kc, int K) {
    for (int p = 0; p < kc; p++) {
        for (int i = 0; i < mr; i++) {
            *blockA_packed++ = A[i * K + p];
        }
        // for (int i = mr; i < 16; i++) {
        //     *blockA_packed++ = 0;
        // }
    }
}

void pack_blockA(float* A, float* blockA_packed, int mc, int kc, int K) {
    // PRAGMA_OMP_PARALLEL_FOR
#pragma omp parallel for schedule(dynamic) num_threads(NTHREADS)

    for (int i = 0; i < mc; i += 16) {
        int mr = min(16, mc - i);
        pack_panelA(&A[i * K], &blockA_packed[i * kc], mr, kc, K);
    }
}
void kernel_init_accum(float* blockA_packed,
                       float* blockB_packed,
                       float* C,
                       int mr,
                       int nr,
                       int kc,
                       int N) {
    for (int i = 0; i < mr; i++) {
        for (int j = 0; j < nr; j++) {
            // C[(row_start + i) * N + (j + column_start)] = 0.0f;
            C[i * N + j] = 0.0f;
        }
    }

    for (int k = 0; k < kc; k++) {
        for (int jk = 0; jk < nr; jk++) {
            for (int ik = 0; ik < mr; ik++) {

                C[ik * N + jk] += blockA_packed[k * mr + ik] * blockB_packed[k * nr + jk];
            }
        }
    }
}
void kernel_accum(float* blockA_packed,
                  float* blockB_packed,
                  float* C,
                  int mr,
                  int nr,
                  int kc,
                  int N) {
    for (int k = 0; k < kc; k++) {
        for (int ik = 0; ik < mr; ik++) {
            for (int jk = 0; jk < nr; jk++) {

                C[ik * N + jk] += blockA_packed[k * mr + ik] * blockB_packed[k * nr + jk];
            }
        }
    }
}

void matmul(float* A, float* B, float* C, int M, int N, int K) {

    // The function computes C[M x N] = A[M x K] @ B[K x N]
    // All operands are stored in column-major format, with lda=M, ldb=K, ldc=M

    for (int j = 0; j < N; j += NC) {
        int nc = min(NC, N - j);
        int kc = min(KC, K);
        pack_blockB(&B[j], blockB_packed, nc, kc, N);
        for (int i = 0; i < M; i += MC) {
            int mc = min(MC, M - i);
            pack_blockA(&A[i * K], blockA_packed, mc, kc, K);
            // PRAGMA_OMP_PARALLEL_FOR
#pragma omp parallel for schedule(dynamic) num_threads(NTHREADS)

            for (int jr = 0; jr < nc; jr += 6) {
                int nr = min(6, nc - jr);
                for (int ir = 0; ir < mc; ir += 16) {
                    int mr = min(16, mc - ir);
                    // kernel_16x6_zero_init_accum(&blockA_packed[ir * kc],
                    //                             &blockB_packed[jr * kc],
                    //                             &C[(i + ir) * N + (j + jr)],
                    //                             mr,
                    //                             nr,
                    //                             kc,
                    //                             N);
                    kernel_init_accum(&blockA_packed[ir * kc],
                                      &blockB_packed[jr * kc],
                                      &C[(i + ir) * N + (j + jr)],
                                      mr,
                                      nr,
                                      kc,
                                      N);
                }
            }
        }
        for (int p = kc; p < K; p += KC) {
            int kc = min(KC, K - p);
            pack_blockB(&B[p * N + j], blockB_packed, nc, kc, N);
            for (int i = 0; i < M; i += MC) {
                int mc = min(MC, M - i);
                pack_blockA(&A[i * K + p], blockA_packed, mc, kc, K);
                // PRAGMA_OMP_PARALLEL_FOR
#pragma omp parallel for schedule(dynamic) num_threads(NTHREADS)

                for (int jr = 0; jr < nc; jr += 6) {
                    int nr = min(6, nc - jr);
                    for (int ir = 0; ir < mc; ir += 16) {
                        int mr = min(16, mc - ir);
                        // kernel_16x6_load_accum(&blockA_packed[ir * kc],
                        //                        &blockB_packed[jr * kc],
                        //                        &C[(i + ir) * N + (j + jr)],
                        //                        mr,
                        //                        nr,
                        //                        kc,
                        //                        N);
                        kernel_accum(&blockA_packed[ir * kc],
                                     &blockB_packed[jr * kc],
                                     &C[(i + ir) * N + (j + jr)],
                                     mr,
                                     nr,
                                     kc,
                                     N);
                    }
                }
            }
        }
    }
}

void matmul_naive(float* A, float* B, float* C, int m, int n, int k) {
#pragma omp parallel for collapse(2) num_threads(NTHREADS)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float accumulator = 0;
            for (int p = 0; p < k; p++) {
                accumulator += A[i * k + p] * B[p * n + j];
            }
            C[i * n + j] = accumulator;
        }
    }
}
