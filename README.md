# SD4-256 Lattice Quantization

*2.125 bpw Shifted-D4-256 + FWHT-128 quantization and CUDA kernel for llama.cpp (Qwen3.5-9B & Qwen4-35B-A3B on 12 GB VRAM)*

---

## Overview

`GGML_TYPE_SD4_256` packs 4D weight blocks into the first 5 spherical shells of the shifted checkerboard lattice $D _ 4 + (1/2)^4$, combined with an orthogonal block-wise Fast Walsh-Hadamard Transform (`FWHT-128`):

$$
\mathcal{C} _ {256} = \lbrace 2z + \mathbf{1} : z \in D _ 4, \ \Vert 2z + \mathbf{1} \Vert ^ 2 \le 36 \rbrace, \qquad \lvert \mathcal{C} _ {256} \rvert = 8 + 32 + 48 + 64 + 104 = 256
$$

- **100 % byte utilization:** 256 exact antipodal codewords per 4D chunk = **1 byte per 4 weights** (`2.00` bpw payload + `0.125` bpw FP16 scale per 128-weight block = **2.125 bpw**, 34 bytes per 128 weights).
- **Conway-Sloane $O(1)$ encoder:** 4 roundings + 1 parity flip + $6^4$ reverse lookup table during quantization.
- **CUDA decode (`sm_89`):** 1 KiB packed `int8x4` codebook read via `__ldg()` feeding 1-cycle `__dp4a`, plus warp-register-only `FWHT-128` (`__shfl_xor_sync`, zero shared memory).

---

## Standalone CUDA Benchmark

*RTX 4070 (`sm_89`, 11.6 GiB GDDR6X, 36 MiB L2), L2-cold multi-layer streaming (`256-512` MB pool, `bench/bench_d4_cuda.cu`):*

| Shape (L2-Cold) | Kernel | Pool (MB) | Time (ms) | GOPS/s | BW (GB/s) | Speedup vs INT4 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | `INT4 (__dp4a)` | 256 | 0.0194 | 1728.9 | 432.2 | 1.00x |
| 4096 x 4096 | `SD4_256 (1K CB + dp4a)` | 128 | 0.0110 | 3063.8 | 383.0 | 1.77x |
| 4096 x 12288 | `INT4 (__dp4a)` | 384 | 0.0547 | 1841.8 | 460.4 | 1.00x |
| 4096 x 12288 | `SD4_256 (1K CB + dp4a)` | 192 | 0.0285 | 3528.6 | 441.1 | 1.92x |
| 8192 x 8192 | `INT4 (__dp4a)` | 512 | 0.0724 | 1854.2 | 463.6 | 1.00x |
| 8192 x 8192 | `SD4_256 (1K CB + dp4a)` | 256 | 0.0372 | 3606.5 | 450.8 | 1.94x |

---

## End-to-End Models on RTX 4070

*Real `llama.cpp` inference (`-ngl 99 -fa on`) on a 12 GB RTX 4070 without imatrix:*

| Model | Quant | Size | `pp512` (t/s) | `tg128` / Gen (t/s) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Qwen3.5-9B (8.95B) | `Q8_0` | 8.86 GiB | 4572 | 50.74 | Reference |
| Qwen3.5-9B (8.95B) | `Q4_0` | 4.94 GiB | 4545 | 84.29 | Baseline |
| Qwen3.5-9B (8.95B) | `SD4_256 + FWHT-128` | 3.03 GiB | 3057 | 121.96 | 1.45x vs `Q4_0` |
| **Qwen4-35B-A3B (56B total)** | **`SD4_256-mix` (v1)** | **9.9 GiB** | **195.7** | **60.6-96.1** | Full GPU in 12 GB VRAM + SSD `--ple` (`scripts/q4`, WikiText-2 PPL `9.15`) |
| **Qwen4-35B-A3B abliterated** | **`SD4_256-imatrix`** | **10.8 GiB** | **133.4** | **62-78** | 632-entry `imatrix` + 2-step FWHT-PGD, `blk.0..3`/`36..39` `Q4_K` (`scripts/q4a`, **WikiText-2 PPL `8.38`**) |
| **Qwen4-35B-A3B (Stock)** | **`SD4_256-RCO`** | **10.55 GiB** | **90.6** | **60-71** | ISTA-DASLab RCO (18 `ffn_down` `IQ3_S`, `shexp`/`hc_*`/`attn_k,v` `Q8_0`, rest `SD4_256` + `imatrix`), `-c 106496 -b 128 -ub 64` `q4_0` KV (`scripts/q4b`, **WikiText-2 PPL `8.38`**) |

---

## Build and Run

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git apply /path/to/patches/llama-cpp-sd4-256.patch

cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-server -j4
```

Quantizing `Qwen4-35B-A3B` (35B main shard, keeping attention / hyper-connections / shared down-proj in `Q4_K`):

```bash
./build/bin/llama-quantize --allow-requantize \
  --tensor-type 'ple_conv1d=f32' \
  --tensor-type 'attn_v=q4_K' --tensor-type 'attn_q=q4_K' \
  --tensor-type 'attn_k=q4_K' --tensor-type 'attn_output=q4_K' \
  --tensor-type 'ssm_out=q4_K' --tensor-type 'ffn_down_shexp=q4_K' \
  --tensor-type 'hc_=q4_K' \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-SD4_256-mix.gguf SD4_256 4
```

Running on a 12 GB GPU with the SSD n-gram table (`--ple`):

```bash
./build/bin/llama-server \
  -m Qwen4-35B-A3B-SD4_256-mix.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  -ot per_layer_token_embd=CPU -c 32768 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on --jinja \
  --temp 0.7 --top-p 0.80 --top-k 20 --min-p 0.01 \
  --presence-penalty 1.5 --repeat-penalty 1.0 --repeat-last-n 256 --n-predict 8192
```

---

## Repository Layout

- `patches/llama-cpp-sd4-256.patch` — complete `GGML_TYPE_SD4_256` + `FWHT-128` CPU & CUDA patch for `llama.cpp`
- `bench/bench_d4_cuda.cu` — standalone RTX 4070 L2-cold GDDR6X benchmark (`INT4` vs `SD4_256`)
- `bench/bench_d4_avx2.c` — standalone x86 AVX2 benchmark
- `bench/hurwitz_proto.py` — bit-exact Python prototype & SQNR verification
- `bench/bench_gguf_d4.py` — direct `mmap` GGUF `Q8_0` layer benchmark
- `scripts/q4` — `llama-server` launch script for `Qwen4-35B-A3B-SD4_256-mix` (`-c 65536`)
- `scripts/q4a` — `llama-server` launch script for `Qwen4-35B-A3B-abliterated-SD4_256-imatrix` (`-c 32768`)
- `scripts/q4b` — `llama-server` launch script for Stock `Qwen4-35B-A3B-SD4_256-RCO` (`-c 106496 -b 128 -ub 64`, `q4_0` KV)
- `scripts/q4bm` — `q4b` bound to `127.0.0.1` with native stdio MCP tools (`scripts/lrb-mcp.json`)
- `scripts/lrb_rag.py` — SQLite-FTS5 BM25 RAG + `bwrap` Python/JS sandbox (CLI & `--mcp` stdio server for Llama Chat Web UI)
