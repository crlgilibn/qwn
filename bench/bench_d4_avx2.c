/*
 * bench_d4_avx2.c — Bit-exact C/AVX2 benchmark:
 *   Shifted-D4-256 (exact 256/256 pts of D4+(0.5)^4, 2.00 bpw, 1 byte/4 weights, 0 mults)
 *   vs.
 *   INT4 (Q4_0-style AVX2 vpmaddubsw + vpmaddwd, 4.00 bpw, 2 bytes/4 weights)
 *
 * Build:
 *   gcc -O3 -march=native -mavx2 -mfma -fopenmp bench_d4_avx2.c -o bench_d4_avx2 -lm
 */

#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* -------------------------------------------------------------------------
 * 1. Exact 256-point Shifted-D4 codebook: 2 * (D4 + (0.5)^4), ||2z+1||^2 <= 36
 *    Index 0..127: first coord > 0; Index 128..255: exact negation (-cb[0..127])
 * ------------------------------------------------------------------------- */
static int8_t SD4_CB2X[256][4];
static uint8_t SD4_CB_IDX[128][4]; /* maps {-5,-3,-1,1,3,5} -> {0,1,2,3,4,5} */

static void init_sd4_codebook(void) {
    int cnt = 0;
    for (int z0 = -3; z0 <= 3; z0++) {
        for (int z1 = -3; z1 <= 3; z1++) {
            for (int z2 = -3; z2 <= 3; z2++) {
                for (int z3 = -3; z3 <= 3; z3++) {
                    if (((z0 + z1 + z2 + z3) & 1) != 0) continue;
                    int u0 = 2 * z0 + 1;
                    int u1 = 2 * z1 + 1;
                    int u2 = 2 * z2 + 1;
                    int u3 = 2 * z3 + 1;
                    int n2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3;
                    if (n2 <= 36 && u0 > 0) {
                        SD4_CB2X[cnt][0] = (int8_t)u0;
                        SD4_CB2X[cnt][1] = (int8_t)u1;
                        SD4_CB2X[cnt][2] = (int8_t)u2;
                        SD4_CB2X[cnt][3] = (int8_t)u3;
                        SD4_CB_IDX[cnt][0] = (uint8_t)((u0 + 5) >> 1);
                        SD4_CB_IDX[cnt][1] = (uint8_t)((u1 + 5) >> 1);
                        SD4_CB_IDX[cnt][2] = (uint8_t)((u2 + 5) >> 1);
                        SD4_CB_IDX[cnt][3] = (uint8_t)((u3 + 5) >> 1);
                        cnt++;
                    }
                }
            }
        }
    }
    if (cnt != 128) {
        fprintf(stderr, "FATAL: expected 128 half-codewords, got %d\n", cnt);
        exit(1);
    }
    for (int i = 0; i < 128; i++) {
        for (int d = 0; d < 4; d++) {
            SD4_CB2X[i + 128][d] = (int8_t)(-SD4_CB2X[i][d]);
        }
    }
}

/* Build 256-entry int16 LUT for one 4D int8 activation chunk (0 multipliers!) */
static inline void build_sd4_lut_16(const int8_t x[4], int16_t lut[256]) {
    int16_t m[4][6];
    for (int d = 0; d < 4; d++) {
        int16_t x1 = (int16_t)x[d];
        int16_t x3 = (int16_t)((x1 << 1) + x1);
        int16_t x5 = (int16_t)((x1 << 2) + x1);
        m[d][0] = (int16_t)(-x5);
        m[d][1] = (int16_t)(-x3);
        m[d][2] = (int16_t)(-x1);
        m[d][3] = x1;
        m[d][4] = x3;
        m[d][5] = x5;
    }
    for (int i = 0; i < 128; i++) {
        int16_t v = (int16_t)(
            m[0][SD4_CB_IDX[i][0]] +
            m[1][SD4_CB_IDX[i][1]] +
            m[2][SD4_CB_IDX[i][2]] +
            m[3][SD4_CB_IDX[i][3]]
        );
        lut[i]       = v;
        lut[i + 128] = (int16_t)(-v);
    }
}

/* -------------------------------------------------------------------------
 * 2. Shifted-D4-256 Kernels (L1d-tiled LUT, 0 multipliers!)
 *    Group size G = 128 weights (= 32 4D chunks = 32 bytes per row/group)
 * ------------------------------------------------------------------------- */

/* Scalar reference for bit-exact verification */
static void sd4_gemv_ref(
    int M, int K,
    const uint8_t *codes,   /* (M, K/4) */
    const int8_t  *x,       /* (K,) */
    int32_t       *y        /* (M,) exact 2 * (W_hat @ x) */
) {
    int K4 = K >> 2;
    for (int r = 0; r < M; r++) {
        int32_t acc = 0;
        const uint8_t *row = codes + (size_t)r * K4;
        for (int k = 0; k < K4; k++) {
            const int8_t *w = SD4_CB2X[row[k]];
            const int8_t *xk = x + (k << 2);
            acc += (int32_t)w[0] * xk[0] + (int32_t)w[1] * xk[1]
                 + (int32_t)w[2] * xk[2] + (int32_t)w[3] * xk[3];
        }
        y[r] = acc;
    }
}

/* Kernel A: L1d-tiled 4-row unrolled LUT-GEMV (0 multipliers, 16 KiB LUT tile in L1d) */
static void sd4_gemv_lut_tiled(
    int M, int K,
    const uint8_t * restrict codes, /* (M, K/4) */
    const int8_t  * restrict x,     /* (K,) */
    int32_t       * restrict y      /* (M,) */
) {
    int K4 = K >> 2;
    const int BK = 32;
    memset(y, 0, (size_t)M * sizeof(int32_t));

    /* True L1d-pinned tiling: build ONLY BK=32 LUTs (16 KiB) and sweep all M rows! */
    int16_t tile_lut[32][256] __attribute__((aligned(64)));

    for (int k0 = 0; k0 < K4; k0 += BK) {
        int kend = (k0 + BK < K4) ? (k0 + BK) : K4;
        int len  = kend - k0;
        for (int j = 0; j < len; j++) {
            build_sd4_lut_16(x + ((k0 + j) << 2), tile_lut[j]);
        }

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r += 4) {
            int32_t a0 = y[r + 0], a1 = y[r + 1], a2 = y[r + 2], a3 = y[r + 3];
            const uint8_t *p0 = codes + (size_t)(r + 0) * K4 + k0;
            const uint8_t *p1 = codes + (size_t)(r + 1) * K4 + k0;
            const uint8_t *p2 = codes + (size_t)(r + 2) * K4 + k0;
            const uint8_t *p3 = codes + (size_t)(r + 3) * K4 + k0;
            for (int j = 0; j < len; j++) {
                const int16_t *lut = tile_lut[j];
                a0 += lut[p0[j]];
                a1 += lut[p1[j]];
                a2 += lut[p2[j]];
                a3 += lut[p3[j]];
            }
            y[r + 0] = a0; y[r + 1] = a1; y[r + 2] = a2; y[r + 3] = a3;
        }
    }
}

/* Kernel B: AVX2 vpgatherdd 8-row LUT-GEMV (0 multipliers, 8 rows in parallel per vector) */
static void sd4_gemv_lut_avx2_gather(
    int M, int K,
    const uint8_t * restrict codes, /* (M, K/4) */
    const int8_t  * restrict x,     /* (K,) */
    int32_t       * restrict y      /* (M,) */
) {
    int K4 = K >> 2;
    /* int32 LUT for direct 32-bit vpgatherdd (32 KiB per 32 chunks) */
    int32_t *all_luts = (int32_t *)aligned_alloc(64, (size_t)K4 * 256 * sizeof(int32_t));
    for (int k = 0; k < K4; k++) {
        int16_t tmp[256];
        build_sd4_lut_16(x + (k << 2), tmp);
        int32_t *dst = all_luts + (size_t)k * 256;
        for (int i = 0; i < 256; i++) dst[i] = (int32_t)tmp[i];
    }

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r += 8) {
        __m256i acc = _mm256_setzero_si256();
        const uint8_t *p0 = codes + (size_t)(r + 0) * K4;
        const uint8_t *p1 = codes + (size_t)(r + 1) * K4;
        const uint8_t *p2 = codes + (size_t)(r + 2) * K4;
        const uint8_t *p3 = codes + (size_t)(r + 3) * K4;
        const uint8_t *p4 = codes + (size_t)(r + 4) * K4;
        const uint8_t *p5 = codes + (size_t)(r + 5) * K4;
        const uint8_t *p6 = codes + (size_t)(r + 6) * K4;
        const uint8_t *p7 = codes + (size_t)(r + 7) * K4;

        const int32_t *lut = all_luts;
        for (int k = 0; k < K4; k++, lut += 256) {
            __m256i idx = _mm256_setr_epi32(
                p0[k], p1[k], p2[k], p3[k], p4[k], p5[k], p6[k], p7[k]
            );
            __m256i vals = _mm256_i32gather_epi32(lut, idx, 4);
            acc = _mm256_add_epi32(acc, vals);
        }
        _mm256_storeu_si256((__m256i *)(y + r), acc);
    }

    free(all_luts);
}

/* -------------------------------------------------------------------------
 * 3. Production-style AVX2 INT4 GEMV (Q4_0 layout: 2 nibbles/byte, 32 weights/iter)
 *    Packed: low nibble = w[0..15] + 8 (unsigned 0..15), high nibble = w[16..31] + 8
 *    Computes exact sum((q - 8) * x) using vpmaddubsw + vpmaddwd!
 * ------------------------------------------------------------------------- */
static void int4_gemv_ref(
    int M, int K,
    const uint8_t *packed, /* (M, K/2), blocks of 32 weights = 16 bytes */
    const int8_t  *x,      /* (K,) */
    int32_t       *y       /* (M,) */
) {
    int nb = K / 32;
    for (int r = 0; r < M; r++) {
        int32_t acc = 0;
        const uint8_t *row = packed + (size_t)r * (K / 2);
        for (int b = 0; b < nb; b++) {
            const uint8_t *pb = row + b * 16;
            const int8_t  *xb = x + b * 32;
            for (int i = 0; i < 16; i++) {
                int q0 = (int)(pb[i] & 0x0F) - 8;
                int q1 = (int)(pb[i] >> 4)   - 8;
                acc += q0 * (int)xb[i] + q1 * (int)xb[i + 16];
            }
        }
        y[r] = acc;
    }
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static void int4_gemv_avx2(
    int M, int K,
    const uint8_t * restrict packed, /* (M, K/2) */
    const int8_t  * restrict x,      /* (K,) */
    int32_t       * restrict y       /* (M,) */
) {
    int nb = K / 32;
    /* Precompute sum of x once: sum((q-8)*x) = sum(q*x) - 8*sum(x) */
    int32_t x_sum = 0;
    for (int k = 0; k < K; k++) x_sum += (int32_t)x[k];
    int32_t bias = 8 * x_sum;

    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        __m256i acc = _mm256_setzero_si256();
        const uint8_t *row = packed + (size_t)r * (K / 2);
        for (int b = 0; b < nb; b++) {
            __m128i bytes = _mm_loadu_si128((const __m128i *)(row + b * 16));
            __m128i lo = _mm_and_si128(bytes, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            __m256i q_u8 = _mm256_set_m128i(hi, lo); /* 32 unsigned nibbles in 0..15 */
            __m256i x_s8 = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i prod16 = _mm256_maddubs_epi16(q_u8, x_s8); /* u8 * s8 -> 16x int16 */
            __m256i prod32 = _mm256_madd_epi16(prod16, ones16); /* -> 8x int32 */
            acc = _mm256_add_epi32(acc, prod32);
        }
        y[r] = hsum_epi32_avx2(acc) - bias;
    }
}

/* -------------------------------------------------------------------------
 * Timing & Benchmark Harness
 * ------------------------------------------------------------------------- */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void run_bench(int M, int K, int threads, int iters) {
    omp_set_num_threads(threads);
    size_t sd4_bytes  = (size_t)M * (K / 4);
    size_t int4_bytes = (size_t)M * (K / 2);

    uint8_t *codes  = (uint8_t *)aligned_alloc(64, sd4_bytes);
    uint8_t *packed = (uint8_t *)aligned_alloc(64, int4_bytes);
    int8_t  *x      = (int8_t  *)aligned_alloc(64, (size_t)K);
    int32_t *y0     = (int32_t *)aligned_alloc(64, (size_t)M * sizeof(int32_t));
    int32_t *y1     = (int32_t *)aligned_alloc(64, (size_t)M * sizeof(int32_t));

    /* Deterministic pseudo-random fill */
    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < sd4_bytes; i++) { s = s * 1664525u + 1013904223u; codes[i] = (uint8_t)(s >> 24); }
    for (size_t i = 0; i < int4_bytes; i++) { s = s * 1664525u + 1013904223u; packed[i] = (uint8_t)(s >> 24); }
    for (int i = 0; i < K; i++) { s = s * 1664525u + 1013904223u; x[i] = (int8_t)(s >> 24); }

    double gops_per_call = 2.0 * (double)M * (double)K / 1e9;

    /* 1. INT4 AVX2 */
    int4_gemv_avx2(M, K, packed, x, y0);
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) int4_gemv_avx2(M, K, packed, x, y0);
    double dt_int4 = (now_sec() - t0) / iters;

    /* 2. Shifted-D4-256 L1-Tiled LUT (0 mults) */
    sd4_gemv_lut_tiled(M, K, codes, x, y1);
    t0 = now_sec();
    for (int it = 0; it < iters; it++) sd4_gemv_lut_tiled(M, K, codes, x, y1);
    double dt_sd4 = (now_sec() - t0) / iters;

    /* 3. Shifted-D4-256 AVX2 Gather LUT (0 mults) */
    sd4_gemv_lut_avx2_gather(M, K, codes, x, y1);
    t0 = now_sec();
    for (int it = 0; it < iters; it++) sd4_gemv_lut_avx2_gather(M, K, codes, x, y1);
    double dt_gath = (now_sec() - t0) / iters;

    printf("\n=== GEMV %d x %d | %d Thread(s) (INT4=%.1f MB, SD4=%.1f MB) ===\n",
           M, K, threads, int4_bytes / (1024.0 * 1024.0), sd4_bytes / (1024.0 * 1024.0));
    printf("%-28s | %8s | %8s | %9s | %7s\n", "Kernel", "Time(ms)", "GOPS/s", "BW (GB/s)", "Speedup");
    printf("-------------------------------------------------------------------------\n");
    printf("%-28s | %8.3f | %8.2f | %9.2f | %6.2fx\n",
           "INT4 (AVX2 vpmaddubsw)", dt_int4 * 1e3, gops_per_call / dt_int4,
           (int4_bytes / 1e9) / dt_int4, 1.0);
    printf("%-28s | %8.3f | %8.2f | %9.2f | %6.2fx\n",
           "Shifted-D4-256 (LUT 4-row)", dt_sd4 * 1e3, gops_per_call / dt_sd4,
           (sd4_bytes / 1e9) / dt_sd4, dt_int4 / dt_sd4);
    printf("%-28s | %8.3f | %8.2f | %9.2f | %6.2fx\n",
           "Shifted-D4-256 (AVX2 gather)", dt_gath * 1e3, gops_per_call / dt_gath,
           (sd4_bytes / 1e9) / dt_gath, dt_int4 / dt_gath);

    free(codes); free(packed); free(x); free(y0); free(y1);
}

int main(void) {
    init_sd4_codebook();

    /* Bit-exact verification on 256 x 512 */
    const int VM = 256, VK = 512;
    uint8_t *vcodes  = (uint8_t *)aligned_alloc(64, (size_t)VM * (VK / 4));
    uint8_t *vpacked = (uint8_t *)aligned_alloc(64, (size_t)VM * (VK / 2));
    int8_t  *vx      = (int8_t  *)aligned_alloc(64, (size_t)VK);
    int32_t *vref    = (int32_t *)aligned_alloc(64, (size_t)VM * sizeof(int32_t));
    int32_t *vout    = (int32_t *)aligned_alloc(64, (size_t)VM * sizeof(int32_t));

    uint32_t s = 0xCAFEBABEu;
    for (size_t i = 0; i < (size_t)VM * (VK / 4); i++) { s = s * 1664525u + 1013904223u; vcodes[i] = (uint8_t)(s >> 24); }
    for (size_t i = 0; i < (size_t)VM * (VK / 2); i++) { s = s * 1664525u + 1013904223u; vpacked[i] = (uint8_t)(s >> 24); }
    for (int i = 0; i < VK; i++) { s = s * 1664525u + 1013904223u; vx[i] = (int8_t)(s >> 24); }

    sd4_gemv_ref(VM, VK, vcodes, vx, vref);
    sd4_gemv_lut_tiled(VM, VK, vcodes, vx, vout);
    int max_d1 = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > max_d1) max_d1 = d; }

    sd4_gemv_lut_avx2_gather(VM, VK, vcodes, vx, vout);
    int max_d2 = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > max_d2) max_d2 = d; }

    int4_gemv_ref(VM, VK, vpacked, vx, vref);
    int4_gemv_avx2(VM, VK, vpacked, vx, vout);
    int max_d3 = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > max_d3) max_d3 = d; }

    printf("[VERIFY] Bit-exact max_diff: SD4-LUT=%d | SD4-AVX2-Gather=%d | INT4-AVX2=%d\n",
           max_d1, max_d2, max_d3);
    if (max_d1 != 0 || max_d2 != 0 || max_d3 != 0) {
        fprintf(stderr, "VERIFICATION FAILED!\n");
        return 1;
    }
    free(vcodes); free(vpacked); free(vx); free(vref); free(vout);

    /* Benchmarks: 4096x4096 (attn) and 4096x12288 (ffn_down) on 1 and 4 threads */
    run_bench(4096, 4096, 1, 20);
    run_bench(4096, 4096, 4, 40);
    run_bench(4096, 12288, 1, 10);
    run_bench(4096, 12288, 4, 20);
    return 0;
}
