/*
 * bench_d4_cuda.cu — Bit-exact CUDA benchmark for Shifted-D4-256 (2.00 bpw, 1B/4 weights)
 *                    vs. INT4 (4.00 bpw, 2B/4 weights, __dp4a)
 *
 * Kernels:
 *   1. int4_gemv_dp4a     : Coalesced INT4 GEMV (16 weights/thread/step via __dp4a)
 *   2. sd4_gemv_smem_lut  : Shifted-D4-256 SMEM-LUT GEMV (0 multipliers! 32 KiB SMEM LUT)
 *   3. sd4_gemv_dp4a      : Shifted-D4-256 1 KiB SMEM codebook + __dp4a (same 2.00 bpw format)
 *
 * Build (RTX 4070 sm_89 + PTX):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_89,code=sm_89 \
 *        -gencode arch=compute_89,code=compute_89 \
 *        --ptxas-options=-v bench_d4_cuda.cu -o bench_d4_cuda
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* -------------------------------------------------------------------------
 * 1. Exact 256-point Shifted-D4 codebook: 2 * (D4 + (0.5)^4), ||2z+1||^2 <= 36
 *    Index 0..127: u0 > 0; Index 128..255: exact negation (-cb[0..127])
 * ------------------------------------------------------------------------- */
static int8_t  h_sd4_cb2x[256][4];
static int32_t h_sd4_cb_packed[256];
static uint8_t h_sd4_cb_idx[128][4]; /* maps {-5,-3,-1,1,3,5} -> {0..5} */

__constant__ uint8_t d_sd4_cb_idx[128][4];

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
                        h_sd4_cb2x[cnt][0] = (int8_t)u0;
                        h_sd4_cb2x[cnt][1] = (int8_t)u1;
                        h_sd4_cb2x[cnt][2] = (int8_t)u2;
                        h_sd4_cb2x[cnt][3] = (int8_t)u3;
                        h_sd4_cb_idx[cnt][0] = (uint8_t)((u0 + 5) >> 1);
                        h_sd4_cb_idx[cnt][1] = (uint8_t)((u1 + 5) >> 1);
                        h_sd4_cb_idx[cnt][2] = (uint8_t)((u2 + 5) >> 1);
                        h_sd4_cb_idx[cnt][3] = (uint8_t)((u3 + 5) >> 1);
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
            h_sd4_cb2x[i + 128][d] = (int8_t)(-h_sd4_cb2x[i][d]);
        }
    }
    for (int i = 0; i < 256; i++) {
        uint32_t b0 = (uint8_t)h_sd4_cb2x[i][0];
        uint32_t b1 = (uint8_t)h_sd4_cb2x[i][1];
        uint32_t b2 = (uint8_t)h_sd4_cb2x[i][2];
        uint32_t b3 = (uint8_t)h_sd4_cb2x[i][3];
        h_sd4_cb_packed[i] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

__device__ __forceinline__ int32_t warp_reduce_sum(int32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

/* -------------------------------------------------------------------------
 * Kernel 1: INT4 GEMV (__dp4a baseline, 4.00 bpw, 16 weights/thread/iter)
 * Layout: 8 bytes (uint2) = 16 unsigned nibbles [0..15]:
 *   word0 low nibbles  -> x[0..3],  word0 high nibbles -> x[4..7]
 *   word1 low nibbles  -> x[8..11], word1 high nibbles -> x[12..15]
 * Computes exact sum((q - 8) * x) = sum(q * x) - bias.
 * ------------------------------------------------------------------------- */
__global__ void int4_gemv_dp4a(
    int M, int K,
    const uint2 * __restrict__ packed, /* (M, K/16) -> 8 bytes per 16 weights */
    const int4  * __restrict__ x_vec,  /* (K/16,)   -> 16 int8 per int4 */
    int32_t bias,
    int32_t     * __restrict__ y
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int K16 = K >> 4;
    const uint2 *row_ptr = packed + (size_t)row * K16;
    int32_t acc = 0;

    for (int j = lane; j < K16; j += 32) {
        uint2 p = row_ptr[j];
        int4  x = x_vec[j];
        uint32_t q0_lo =  p.x       & 0x0F0F0F0Fu;
        uint32_t q0_hi = (p.x >> 4) & 0x0F0F0F0Fu;
        uint32_t q1_lo =  p.y       & 0x0F0F0F0Fu;
        uint32_t q1_hi = (p.y >> 4) & 0x0F0F0F0Fu;
        acc = __dp4a((int32_t)q0_lo, x.x, acc);
        acc = __dp4a((int32_t)q0_hi, x.y, acc);
        acc = __dp4a((int32_t)q1_lo, x.z, acc);
        acc = __dp4a((int32_t)q1_hi, x.w, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc - bias;
    }
}

/* -------------------------------------------------------------------------
 * Kernel 2: Shifted-D4-256 Amortized LUT GEMV (0 MULTIPLIERS! 2.00 bpw)
 *   2a. sd4_build_lut : builds int16_t lut[K/4][128] ONCE per token (256 KiB
 *       for K=4096 -> 100% L2-resident!), purely with shifts & adds.
 *   2b. sd4_gemv_prelut: all M rows stream 128-byte coalesced codes and read
 *       directly from the L2-cached LUT with sign bit 7 (0 multipliers!).
 * ------------------------------------------------------------------------- */
__global__ void sd4_build_lut(
    int K,
    const int8_t * __restrict__ x,
    int16_t      * __restrict__ lut /* (K/4, 128) */
) {
    int chunk = blockIdx.x; /* 0 .. K/4 - 1 */
    int i     = threadIdx.x; /* 0 .. 127 */
    if (chunk >= (K >> 2)) return;

    const int8_t *xk = x + (chunk << 2);
    int16_t x0 = (int16_t)xk[0], x1 = (int16_t)xk[1];
    int16_t x2 = (int16_t)xk[2], x3 = (int16_t)xk[3];

    auto mul_odd = [](int16_t v, uint8_t idx) -> int16_t {
        /* idx in 0..5 -> {-5,-3,-1,+1,+3,+5}, purely shifts & adds */
        int16_t v3 = (int16_t)((v << 1) + v);
        int16_t v5 = (int16_t)((v << 2) + v);
        switch (idx) {
            case 0: return (int16_t)(-v5);
            case 1: return (int16_t)(-v3);
            case 2: return (int16_t)(-v);
            case 3: return v;
            case 4: return v3;
            default: return v5;
        }
    };

    lut[(size_t)chunk * 128 + i] = (int16_t)(
        mul_odd(x0, d_sd4_cb_idx[i][0]) +
        mul_odd(x1, d_sd4_cb_idx[i][1]) +
        mul_odd(x2, d_sd4_cb_idx[i][2]) +
        mul_odd(x3, d_sd4_cb_idx[i][3])
    );
}

__global__ void sd4_gemv_prelut(
    int M, int K,
    const uint32_t * __restrict__ codes4, /* (M, K/16) */
    const int16_t  * __restrict__ lut,    /* (K/4, 128) */
    int32_t        * __restrict__ y
) {
    constexpr int WARPS = 8;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * WARPS + warp_id;
    if (row >= M) return;

    int K16 = K >> 4;
    const uint32_t *row_ptr = codes4 + (size_t)row * K16;
    int32_t acc = 0;

    for (int j = lane; j < K16; j += 32) {
        uint32_t c4 = row_ptr[j];
        int base_c  = j << 2;

        uint32_t c0 =  c4        & 0xFFu;
        uint32_t c1 = (c4 >>  8) & 0xFFu;
        uint32_t c2 = (c4 >> 16) & 0xFFu;
        uint32_t c3 = (c4 >> 24) & 0xFFu;

        int32_t v0 = __ldg(&lut[(size_t)(base_c + 0) * 128 + (c0 & 0x7Fu)]);
        int32_t v1 = __ldg(&lut[(size_t)(base_c + 1) * 128 + (c1 & 0x7Fu)]);
        int32_t v2 = __ldg(&lut[(size_t)(base_c + 2) * 128 + (c2 & 0x7Fu)]);
        int32_t v3 = __ldg(&lut[(size_t)(base_c + 3) * 128 + (c3 & 0x7Fu)]);

        acc += (c0 & 0x80u) ? -v0 : v0;
        acc += (c1 & 0x80u) ? -v1 : v1;
        acc += (c2 & 0x80u) ? -v2 : v2;
        acc += (c3 & 0x80u) ? -v3 : v3;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

/* -------------------------------------------------------------------------
 * Kernel 3: Shifted-D4-256 1 KiB SMEM-Codebook + __dp4a (same 2.00 bpw format!)
 * Zero LUT-build overhead; unpacks 1 byte -> 4x int8 in 1 SMEM read + 1 __dp4a!
 * ------------------------------------------------------------------------- */
__global__ void sd4_gemv_dp4a(
    int M, int K,
    const uint32_t * __restrict__ codes4,    /* (M, K/16) -> 4 bytes = 16 weights */
    const int4     * __restrict__ x_vec,     /* (K/16,)   -> 16 int8 */
    const int32_t  * __restrict__ cb_packed, /* 256 entries */
    int32_t        * __restrict__ y
) {
    constexpr int WARPS = 8;
    __shared__ int32_t smem_cb[256];

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = blockIdx.x * WARPS + warp_id;

    smem_cb[tid] = cb_packed[tid];
    __syncthreads();

    if (row >= M) return;

    int K16 = K >> 4;
    const uint32_t *row_ptr = codes4 + (size_t)row * K16;
    int32_t acc = 0;

    for (int j = lane; j < K16; j += 32) {
        uint32_t c4 = row_ptr[j];
        int4     x  = x_vec[j];
        int32_t w0 = smem_cb[ c4        & 0xFFu];
        int32_t w1 = smem_cb[(c4 >>  8) & 0xFFu];
        int32_t w2 = smem_cb[(c4 >> 16) & 0xFFu];
        int32_t w3 = smem_cb[(c4 >> 24) & 0xFFu];
        acc = __dp4a(w0, x.x, acc);
        acc = __dp4a(w1, x.y, acc);
        acc = __dp4a(w2, x.z, acc);
        acc = __dp4a(w3, x.w, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

/* -------------------------------------------------------------------------
 * CPU References for Bit-Exact Verification
 * ------------------------------------------------------------------------- */
static void sd4_cpu_ref(int M, int K, const uint8_t *codes, const int8_t *x, int32_t *y) {
    int K4 = K >> 2;
    for (int r = 0; r < M; r++) {
        int32_t acc = 0;
        const uint8_t *row = codes + (size_t)r * K4;
        for (int k = 0; k < K4; k++) {
            const int8_t *w  = h_sd4_cb2x[row[k]];
            const int8_t *xk = x + (k << 2);
            acc += (int32_t)w[0] * xk[0] + (int32_t)w[1] * xk[1]
                 + (int32_t)w[2] * xk[2] + (int32_t)w[3] * xk[3];
        }
        y[r] = acc;
    }
}

static void int4_cpu_ref(int M, int K, const uint2 *packed, const int8_t *x, int32_t *y) {
    int K16 = K >> 4;
    for (int r = 0; r < M; r++) {
        int32_t acc = 0;
        const uint2 *row = packed + (size_t)r * K16;
        for (int j = 0; j < K16; j++) {
            uint32_t words[2] = {row[j].x, row[j].y};
            const int8_t *xj = x + (j << 4);
            for (int w = 0; w < 2; w++) {
                uint32_t lo =  words[w]       & 0x0F0F0F0Fu;
                uint32_t hi = (words[w] >> 4) & 0x0F0F0F0Fu;
                for (int b = 0; b < 4; b++) {
                    int q_lo = (int)((lo >> (8 * b)) & 0xFFu) - 8;
                    int q_hi = (int)((hi >> (8 * b)) & 0xFFu) - 8;
                    acc += q_lo * (int)xj[w * 8 + b] + q_hi * (int)xj[w * 8 + 4 + b];
                }
            }
        }
        y[r] = acc;
    }
}

static void run_bench(int M, int K, int pool_n, int iters, const int32_t *d_cb_packed) {
    size_t sd4_bytes  = (size_t)M * (K / 4);
    size_t int4_bytes = (size_t)M * (K / 2);
    size_t lut_bytes  = (size_t)(K / 4) * 128 * sizeof(int16_t);

    /* Allocate pool_n distinct weight matrices (>256 MB) so every pass is L2-COLD GDDR6X! */
    uint8_t *h_codes  = (uint8_t *)malloc(sd4_bytes);
    uint8_t *h_packed = (uint8_t *)malloc(int4_bytes);
    int8_t  *h_x      = (int8_t  *)malloc((size_t)K);

    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < sd4_bytes; i++)  { s = s * 1664525u + 1013904223u; h_codes[i]  = (uint8_t)(s >> 24); }
    for (size_t i = 0; i < int4_bytes; i++) { s = s * 1664525u + 1013904223u; h_packed[i] = (uint8_t)(s >> 24); }
    int32_t x_sum = 0;
    for (int i = 0; i < K; i++) { s = s * 1664525u + 1013904223u; h_x[i] = (int8_t)(s >> 24); x_sum += h_x[i]; }
    int32_t bias = 8 * x_sum;

    uint8_t *d_codes = nullptr, *d_packed = nullptr;
    int8_t  *d_x = nullptr;
    int16_t *d_lut = nullptr;
    int32_t *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_codes,  sd4_bytes  * (size_t)pool_n));
    CUDA_CHECK(cudaMalloc(&d_packed, int4_bytes * (size_t)pool_n));
    CUDA_CHECK(cudaMalloc(&d_x,      (size_t)K));
    CUDA_CHECK(cudaMalloc(&d_lut,    lut_bytes));
    CUDA_CHECK(cudaMalloc(&d_y,      (size_t)M * sizeof(int32_t)));

    for (int p = 0; p < pool_n; p++) {
        CUDA_CHECK(cudaMemcpy(d_codes  + (size_t)p * sd4_bytes,  h_codes,  sd4_bytes,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_packed + (size_t)p * int4_bytes, h_packed, int4_bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)K, cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((M + 7) / 8);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_kernel = [&](auto launch_idx) -> float {
        for (int p = 0; p < pool_n; p++) launch_idx(p); /* warmup */
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; i++) launch_idx(i % pool_n);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / (float)iters;
    };

    float ms_int4 = time_kernel([&](int p) {
        int4_gemv_dp4a<<<grid, block>>>(
            M, K, (const uint2 *)(d_packed + (size_t)p * int4_bytes), (const int4 *)d_x, bias, d_y);
    });
    float ms_lut = time_kernel([&](int p) {
        sd4_build_lut<<<K >> 2, 128>>>(K, d_x, d_lut);
        sd4_gemv_prelut<<<grid, block>>>(
            M, K, (const uint32_t *)(d_codes + (size_t)p * sd4_bytes), d_lut, d_y);
    });
    float ms_dp4a = time_kernel([&](int p) {
        sd4_gemv_dp4a<<<grid, block>>>(
            M, K, (const uint32_t *)(d_codes + (size_t)p * sd4_bytes), (const int4 *)d_x, d_cb_packed, d_y);
    });

    double gops = 2.0 * (double)M * (double)K / 1e9;
    const char *regime = (pool_n == 1) ? "L2-WARM" : "L2-COLD GDDR6X";
    printf("\n=== GPU GEMV %d x %d [%s, pool=%d: INT4=%.0f MB, SD4=%.0f MB] ===\n",
           M, K, regime, pool_n,
           (int4_bytes * (double)pool_n) / (1024.0 * 1024.0),
           (sd4_bytes  * (double)pool_n) / (1024.0 * 1024.0));
    printf("%-32s | %8s | %9s | %9s | %7s\n", "Kernel", "Time(ms)", "GOPS/s", "BW (GB/s)", "Speedup");
    printf("-------------------------------------------------------------------------------\n");
    printf("%-32s | %8.4f | %9.1f | %9.1f | %6.2fx\n",
           "INT4 (__dp4a baseline)", ms_int4, gops / (ms_int4 * 1e-3),
           (int4_bytes / 1e9) / (ms_int4 * 1e-3), 1.0);
    printf("%-32s | %8.4f | %9.1f | %9.1f | %6.2fx\n",
           "Shifted-D4-256 (Amort. LUT 0M)", ms_lut, gops / (ms_lut * 1e-3),
           (sd4_bytes / 1e9) / (ms_lut * 1e-3), ms_int4 / ms_lut);
    printf("%-32s | %8.4f | %9.1f | %9.1f | %6.2fx\n",
           "Shifted-D4-256 (1K CB + dp4a)", ms_dp4a, gops / (ms_dp4a * 1e-3),
           (sd4_bytes / 1e9) / (ms_dp4a * 1e-3), ms_int4 / ms_dp4a);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_packed));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_y));
    free(h_codes); free(h_packed); free(h_x);
}

int main(void) {
    init_sd4_codebook();

    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) {
        fprintf(stderr, "No CUDA GPU detected (%s). Attach eGPU and re-run ./bench_d4_cuda\n",
                cudaGetErrorString(e));
        return 2;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, %.1f GiB VRAM, %.0f MiB L2)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.l2CacheSize / (1024.0 * 1024.0));

    CUDA_CHECK(cudaMemcpyToSymbol(d_sd4_cb_idx, h_sd4_cb_idx, sizeof(h_sd4_cb_idx)));
    int32_t *d_cb_packed = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cb_packed, sizeof(h_sd4_cb_packed)));
    CUDA_CHECK(cudaMemcpy(d_cb_packed, h_sd4_cb_packed, sizeof(h_sd4_cb_packed), cudaMemcpyHostToDevice));

    /* Bit-exact verification on 256 x 1024 */
    const int VM = 256, VK = 1024;
    size_t vsd4 = (size_t)VM * (VK / 4);
    size_t vint4 = (size_t)VM * (VK / 2);
    uint8_t *vcodes  = (uint8_t *)malloc(vsd4);
    uint8_t *vpacked = (uint8_t *)malloc(vint4);
    int8_t  *vx      = (int8_t  *)malloc(VK);
    int32_t *vref    = (int32_t *)malloc(VM * sizeof(int32_t));
    int32_t *vout    = (int32_t *)malloc(VM * sizeof(int32_t));

    uint32_t s = 0xCAFEBABEu;
    for (size_t i = 0; i < vsd4; i++)  { s = s * 1664525u + 1013904223u; vcodes[i]  = (uint8_t)(s >> 24); }
    for (size_t i = 0; i < vint4; i++) { s = s * 1664525u + 1013904223u; vpacked[i] = (uint8_t)(s >> 24); }
    int32_t vx_sum = 0;
    for (int i = 0; i < VK; i++) { s = s * 1664525u + 1013904223u; vx[i] = (int8_t)(s >> 24); vx_sum += vx[i]; }

    uint8_t *d_vc, *d_vp;
    int8_t  *d_vx;
    int32_t *d_vy;
    CUDA_CHECK(cudaMalloc(&d_vc, vsd4));
    CUDA_CHECK(cudaMalloc(&d_vp, vint4));
    CUDA_CHECK(cudaMalloc(&d_vx, VK));
    CUDA_CHECK(cudaMalloc(&d_vy, VM * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_vc, vcodes, vsd4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, vpacked, vint4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vx, vx, VK, cudaMemcpyHostToDevice));

    dim3 vblock(256), vgrid((VM + 7) / 8);

    int16_t *d_vlut = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vlut, (size_t)(VK / 4) * 128 * sizeof(int16_t)));
    sd4_cpu_ref(VM, VK, vcodes, vx, vref);
    sd4_build_lut<<<VK >> 2, 128>>>(VK, d_vx, d_vlut);
    sd4_gemv_prelut<<<vgrid, vblock>>>(VM, VK, (const uint32_t *)d_vc, d_vlut, d_vy);
    CUDA_CHECK(cudaMemcpy(vout, d_vy, VM * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int d_lut = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > d_lut) d_lut = d; }
    CUDA_CHECK(cudaFree(d_vlut));
    sd4_gemv_dp4a<<<vgrid, vblock>>>(VM, VK, (const uint32_t *)d_vc, (const int4 *)d_vx, d_cb_packed, d_vy);
    CUDA_CHECK(cudaMemcpy(vout, d_vy, VM * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int d_dp4a = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > d_dp4a) d_dp4a = d; }

    int4_cpu_ref(VM, VK, (const uint2 *)vpacked, vx, vref);
    int4_gemv_dp4a<<<vgrid, vblock>>>(VM, VK, (const uint2 *)d_vp, (const int4 *)d_vx, 8 * vx_sum, d_vy);
    CUDA_CHECK(cudaMemcpy(vout, d_vy, VM * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int d_int4 = 0;
    for (int i = 0; i < VM; i++) { int d = abs(vref[i] - vout[i]); if (d > d_int4) d_int4 = d; }

    printf("[VERIFY] Bit-exact max_diff: SD4-Amort-LUT=%d | SD4-1K-dp4a=%d | INT4-dp4a=%d\n",
           d_lut, d_dp4a, d_int4);
    if (d_lut != 0 || d_dp4a != 0 || d_int4 != 0) {
        fprintf(stderr, "VERIFICATION FAILED!\n");
        return 1;
    }

    CUDA_CHECK(cudaFree(d_vc)); CUDA_CHECK(cudaFree(d_vp));
    CUDA_CHECK(cudaFree(d_vx)); CUDA_CHECK(cudaFree(d_vy));
    free(vcodes); free(vpacked); free(vx); free(vref); free(vout);

    /* L2-COLD real LLM streaming benchmarks (total pool >> 36 MiB L2!) */
    run_bench(4096,  4096, 32, 128, d_cb_packed); /* INT4=256 MB, SD4=128 MB */
    run_bench(4096, 12288, 16,  64, d_cb_packed); /* INT4=384 MB, SD4=192 MB */
    run_bench(12288, 4096, 16,  64, d_cb_packed); /* INT4=384 MB, SD4=192 MB */
    run_bench(8192,  8192, 16,  64, d_cb_packed); /* INT4=512 MB, SD4=256 MB */
    CUDA_CHECK(cudaFree(d_cb_packed));
    return 0;
}
