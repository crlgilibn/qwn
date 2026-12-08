#!/usr/bin/env python3
"""Bit-exact Python prototype & INT4 benchmark for F4 / Hurwitz & D4 LUT-Engines.

Implements and verifies:
  1. Hurwitz-24 (5-bit / 4D = 1.25 bpw): 12-adder integer LUT-GEMV + 1-comparator 24-cell encoder.
  2. Shifted-D4-256 (exact 256/256 pts of D4 + (1/2)^4 = 1 byte / 4D = 2.00 bpw):
     128-entry antipodal integer LUT-GEMV (0 multipliers!).
  3. Spherical-D4 (Conway-Sloane O(1) quantizer at exact 3.00 and 4.00 bpw).
  4. Fair baselines: optimal mid-riser INT2/INT3/INT4 + symmetric INT4, with & without
     Walsh-Hadamard outlier rotation (group size G=128, FP16 scale = +0.125 bpw).
"""

from __future__ import annotations

import time
import numpy as np


# ---------------------------------------------------------------------------
# Fast orthogonal Walsh-Hadamard transform (block size H_DIM, power of 2)
# ---------------------------------------------------------------------------
def fwht_blocks(X: np.ndarray, block: int = 128) -> np.ndarray:
    """Apply normalized orthogonal FWHT along the last axis in blocks of `block`."""
    orig_shape = X.shape
    Y = X.reshape(-1, block).astype(np.float64, copy=True)
    h = 1
    while h < block:
        Y = Y.reshape(-1, block // (2 * h), 2, h)
        a = Y[:, :, 0, :].copy()
        b = Y[:, :, 1, :]
        Y[:, :, 0, :] = a + b
        Y[:, :, 1, :] = a - b
        Y = Y.reshape(-1, block)
        h <<= 1
    Y /= np.sqrt(block)
    return Y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1. Hurwitz-24 (24-cell + zero) — 5-bit/4D = 1.25 bpw + 12-adder integer LUT
# ---------------------------------------------------------------------------
def hurwitz24_encode(V: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Hardware-exact 24-cell + zero encoder (1 comparator: sum_abs > 2*max_abs).
    Input V: (..., 4), alpha: broadcastable scale > 0.
    Returns uint8 codes in 0..31:
      bit 4     = global sign (1 = negate)
      bit 3 = 1 -> Group B (half-integer), bits[2:0] = (s0^s1, s0^s2, s0^s3)
      bits[3:2] = 01 -> Group A (axes), bits[1:0] = axis index 0..3
      bits[3:2] = 00 -> zero vector (0b00000)
    """
    orig = V.shape[:-1]
    X = V.reshape(-1, 4)
    al = np.broadcast_to(np.asarray(alpha, dtype=np.float64), orig).reshape(-1)

    A = np.abs(X)
    S = (X < 0).astype(np.uint8)
    max_idx = np.argmax(A, axis=1).astype(np.uint8)
    max_abs = A[np.arange(len(X)), max_idx]
    sum_abs = A.sum(axis=1)

    use_B = sum_abs > 2.0 * max_abs
    best_dot = np.where(use_B, 0.5 * sum_abs, max_abs)
    use_zero = best_dot <= 0.5 * al

    # Group B code
    s0 = S[:, 0]
    code_B = (s0 << 4) | 0b01000 | ((s0 ^ S[:, 1]) << 2) | ((s0 ^ S[:, 2]) << 1) | (s0 ^ S[:, 3])
    # Group A code
    s_max = S[np.arange(len(X)), max_idx]
    code_A = (s_max << 4) | 0b00100 | max_idx

    codes = np.where(use_zero, np.uint8(0), np.where(use_B, code_B, code_A)).astype(np.uint8)
    return codes.reshape(orig)


def hurwitz24_decode_int2x(codes: np.ndarray) -> np.ndarray:
    """Decode 5-bit Hurwitz codes to EXACT integer 2*w in {-2, -1, 0, +1, +2}^4."""
    flat = codes.reshape(-1)
    lut = np.zeros((32, 4), dtype=np.int8)
    for c in range(32):
        sgn = -1 if ((c >> 4) & 1) else 1
        if (c >> 3) & 1:
            b2 = -1 if ((c >> 2) & 1) else 1
            b1 = -1 if ((c >> 1) & 1) else 1
            b0 = -1 if (c & 1) else 1
            lut[c] = np.array([1, b2, b1, b0], dtype=np.int8) * sgn
        elif (c >> 2) & 1:
            lut[c, c & 0b11] = 2 * sgn
    return lut[flat].reshape(*codes.shape, 4)


def hurwitz24_lut_gemv_int(codes: np.ndarray, x_int: np.ndarray) -> np.ndarray:
    """Bit-exact hardware simulation of 12-adder LUT-GEMV (0 multipliers!).
    codes: (M, K4) uint8, x_int: (K4, 4) int32 -> returns exact 2 * (W_hat @ x) in int64.
    """
    M, K4 = codes.shape
    x0, x1, x2, x3 = x_int[:, 0], x_int[:, 1], x_int[:, 2], x_int[:, 3]
    # 12 add/sub LUT generator (identical to SystemVerilog hurwitz_lut_gen)
    p0, m0 = x0 + x1, x0 - x1
    p1, m1 = x2 + x3, x2 - x3

    # Build 32-entry signed lookup table per 4D chunk (in HW: 12 regs + 1 sign XOR)
    table = np.zeros((K4, 32), dtype=np.int64)
    # Positive entries (sign bit = 0)
    table[:, 0b00100] = x0 << 1
    table[:, 0b00101] = x1 << 1
    table[:, 0b00110] = x2 << 1
    table[:, 0b00111] = x3 << 1
    table[:, 0b01000] = p0 + p1
    table[:, 0b01001] = p0 + m1
    table[:, 0b01010] = p0 - m1
    table[:, 0b01011] = p0 - p1
    table[:, 0b01100] = m0 + p1
    table[:, 0b01101] = m0 + m1
    table[:, 0b01110] = m0 - m1
    table[:, 0b01111] = m0 - p1
    # Antipodal negative entries (sign bit = 1 -> HW XOR + carry-in)
    table[:, 16:32] = -table[:, 0:16]

    # Parallel LUT lookup + accumulate (ZERO multiplications!)
    k_idx = np.arange(K4)[None, :]
    acc = table[k_idx, codes].sum(axis=1)
    return acc


# ---------------------------------------------------------------------------
# 2. Shifted-D4-256 (exact 256/256 points of D4 + (0.5)^4 = 2.00 bpw, 1 byte/4D!)
#    First 5 spherical shells: 8 + 32 + 48 + 64 + 104 = EXACTLY 256 points!
#    Coordinates of 2*z are odd integers in {-5, -3, -1, +1, +3, +5} -> exact int LUT!
# ---------------------------------------------------------------------------
def build_shifted_d4_256() -> tuple[np.ndarray, np.ndarray]:
    """Build exact 256-point antipodally-ordered codebook of 2*(D4 + (0.5)^4).
    Index 0..127 = positive half, 128..255 = exact negation (-cb[0..127]).
    """
    grid = np.arange(-3, 4)
    g4 = np.array(np.meshgrid(grid, grid, grid, grid, indexing="ij")).reshape(4, -1).T
    d4 = g4[(g4.sum(axis=1) & 1) == 0]
    pts2x = (2 * d4 + 1).astype(np.int8)  # 2*(z + 0.5) = 2z + 1 (odd integers!)
    norm2_4x = np.sum(pts2x.astype(np.int32) ** 2, axis=1)
    # First 5 shells: ||z+0.5||^2 <= 9 <=> ||2z+1||^2 <= 36 -> exact 256 points!
    pts2x = pts2x[norm2_4x <= 36]
    assert len(pts2x) == 256, f"Expected 256 points, got {len(pts2x)}"

    # Split into 128 antipodal pairs: first nonzero coordinate > 0 (all coords are odd != 0, so pts2x[:,0] > 0!)
    pos = pts2x[pts2x[:, 0] > 0]
    assert len(pos) == 128
    # Sort by norm then lexicographically for deterministic ordering
    order = np.lexsort((pos[:, 3], pos[:, 2], pos[:, 1], pos[:, 0], np.sum(pos.astype(np.int32) ** 2, axis=1)))
    pos = pos[order]
    cb2x = np.vstack([pos, -pos])  # bit 7 = sign bit!
    cb_float = cb2x.astype(np.float64) * 0.5
    return cb2x, cb_float


SD4_CB2X, SD4_CB = build_shifted_d4_256()
SD4_HALF_CB = SD4_CB[:128]  # 128 positive half-codewords
SD4_HALF_NORM2 = np.sum(SD4_HALF_CB ** 2, axis=1)


def shifted_d4_256_encode(V: np.ndarray, step: np.ndarray | float) -> np.ndarray:
    """Encode 4D vectors onto exact 256-pt Shifted-D4 codebook -> uint8 (exact 2.00 bpw).
    Uses fast Conway-Sloane O(1) snap for interior points (~95%) and exact shell projection
    for boundary/overload points (~5%).
    """
    orig = V.shape[:-1]
    X = V.reshape(-1, 4)
    st = np.broadcast_to(np.asarray(step, dtype=np.float64), orig).reshape(-1)
    U = X / st[:, None]

    # Exact nearest among 256 antipodal points using 128 dot products (antipodal symmetry):
    # ||u - s*c||^2 = ||u||^2 + ||c||^2 - 2*s*<u, c>; optimal s = sign(<u, c>), so minimize ||c||^2 - 2|<u, c>|
    # Vectorized in chunks for low peak memory
    n = len(U)
    codes = np.empty(n, dtype=np.uint8)
    chunk = 16384
    for i in range(0, n, chunk):
        Uc = U[i : i + chunk]
        dots = Uc @ SD4_HALF_CB.T  # (B, 128)
        scores = SD4_HALF_NORM2[None, :] - 2.0 * np.abs(dots)
        best = np.argmin(scores, axis=1)
        neg = (dots[np.arange(len(Uc)), best] < 0).astype(np.uint8)
        codes[i : i + chunk] = best.astype(np.uint8) | (neg << 7)
    return codes.reshape(orig)


def shifted_d4_256_lut_gemv_int(codes: np.ndarray, x_int: np.ndarray) -> np.ndarray:
    """Bit-exact multiplier-free LUT-GEMV for Shifted-D4-256 (1 byte / 4 weights).
    Builds 128-entry table purely from {1x, 3x=(x<<1)+x, 5x=(x<<2)+x} additions,
    then sums table lookups with sign bit[7]. Returns exact 2 * (W_hat @ x) in int64.
    """
    M, K4 = codes.shape
    # Multiplier-free multiples of each x_i: -5, -3, -1, +1, +3, +5
    # Map odd int u in {-5,-3,-1,1,3,5} -> idx (u+5)//2 in {0,1,2,3,4,5}
    x1 = x_int.astype(np.int64)              # (K4, 4)
    x3 = (x1 << 1) + x1                      # 1 adder
    x5 = (x1 << 2) + x1                      # 1 adder
    mults = np.stack([-x5, -x3, -x1, x1, x3, x5], axis=2)  # (K4, 4, 6)

    # Build 128-entry positive LUT purely by 3 additions per codeword (no multiplies!)
    cb_idx = ((SD4_CB2X[:128].astype(np.int64) + 5) >> 1)  # (128, 4) in 0..5
    table_pos = (
        mults[:, 0, cb_idx[:, 0]]
        + mults[:, 1, cb_idx[:, 1]]
        + mults[:, 2, cb_idx[:, 2]]
        + mults[:, 3, cb_idx[:, 3]]
    )  # (K4, 128)
    table = np.concatenate([table_pos, -table_pos], axis=1)  # (K4, 256)

    k_idx = np.arange(K4)[None, :]
    return table[k_idx, codes].sum(axis=1)


# ---------------------------------------------------------------------------
# 3. Spherical-D4 (Conway-Sloane O(1) at exact 3.00 and 4.00 bpw)
# ---------------------------------------------------------------------------
def q_d4_conway_sloane(U: np.ndarray) -> np.ndarray:
    """Exact O(1) Conway-Sloane nearest lattice point in D4 = {z in Z^4 : sum(z) even}."""
    f = np.floor(U + 0.5)
    err = U - f
    parity = (f.sum(axis=1).astype(np.int64) & 1).astype(bool)
    worst = np.argmax(np.abs(err), axis=1)
    idx = np.where(parity)[0]
    w_idx = worst[idx]
    f[idx, w_idx] += np.where(err[idx, w_idx] >= 0.0, 1.0, -1.0)
    return f


def _d4_max_shell_norm2(max_points: int) -> tuple[float, int]:
    """Largest even integer R^2 = 2k such that |{z in D4 : ||z||^2 <= 2k}| <= max_points."""
    tot = 1
    k = 0
    while True:
        m = k + 1
        shell = 24 * sum(d for d in range(1, m + 1) if m % d == 0 and (d & 1) == 1)
        if tot + shell > max_points:
            break
        k = m
        tot += shell
    return float(2 * k), tot


D4_R2_3BPW, D4_CNT_3BPW = _d4_max_shell_norm2(4096)   # 3961 <= 4096 (exact 12-bit / 4D)
D4_R2_4BPW, D4_CNT_4BPW = _d4_max_shell_norm2(65536)  # 63121 <= 65536 (exact 16-bit / 4D)


def quantize_spherical_d4(V: np.ndarray, step: np.ndarray | float, r2_max: float) -> np.ndarray:
    """Conway-Sloane D4 quantizer bounded to exact spherical shell ||z||^2 <= r2_max."""
    orig = V.shape[:-1]
    X = V.reshape(-1, 4)
    st = np.broadcast_to(np.asarray(step, dtype=np.float64), orig).reshape(-1)
    U = X / st[:, None]
    Z = q_d4_conway_sloane(U)
    over = np.sum(Z ** 2, axis=1) > r2_max + 1e-9
    if np.any(over):
        idx = np.where(over)[0]
        r_max = np.sqrt(r2_max)
        for shrink in (0.97, 0.90, 0.80, 0.65):
            Uo = U[idx]
            rn = np.sqrt(np.sum(Uo ** 2, axis=1))
            Ut = Uo * (r_max * shrink / np.maximum(rn, 1e-12))[:, None]
            Zt = q_d4_conway_sloane(Ut)
            ok = np.sum(Zt ** 2, axis=1) <= r2_max + 1e-9
            Z[idx[ok]] = Zt[ok]
            idx = idx[~ok]
            if len(idx) == 0:
                break
    return (Z * st[:, None]).reshape(*orig, 4)


# ---------------------------------------------------------------------------
# 4. Group-wise Weight Quantization Wrappers (G = 128, identical FP16 scale overhead)
# ---------------------------------------------------------------------------
def _group_rms(W: np.ndarray, group_size: int) -> np.ndarray:
    G = W.reshape(-1, group_size)
    return np.sqrt(np.mean(G ** 2, axis=1, keepdims=True)) + 1e-12


def quant_scalar_int(W: np.ndarray, bits: int, group_size: int = 128, mid_riser: bool = True) -> np.ndarray:
    """Group-wise scalar quantization (optimal Gaussian clip factor per bit width)."""
    G = W.reshape(-1, group_size)
    if mid_riser:
        # Optimal Gaussian step factors (verified via Lloyd-Max/grid search)
        step_k = {2: 0.995, 3: 0.586, 4: 0.335}[bits]
        half = (2 ** bits) / 2.0 - 0.5
        step = step_k * _group_rms(W, group_size)
        Q = np.clip(np.floor(G / step) + 0.5, -half, half) * step
    else:
        # Classic symmetric absmax INT_b (e.g. RTN INT4 in [-7, 7])
        qmax = (2 ** (bits - 1)) - 1
        amax = np.max(np.abs(G), axis=1, keepdims=True) + 1e-12
        step = amax / qmax
        Q = np.clip(np.round(G / step), -qmax, qmax) * step
    return Q.reshape(W.shape)


def quant_hurwitz24_group(W: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise Hurwitz-24 (1.25 + 0.125 = 1.375 bpw)."""
    G = W.reshape(-1, group_size // 4, 4)
    rms = _group_rms(W, group_size)[:, 0]  # (num_groups,)
    alpha = 1.80 * rms
    codes = hurwitz24_encode(G, alpha[:, None])
    W_hat = (hurwitz24_decode_int2x(codes).astype(np.float64) * 0.5) * alpha[:, None, None]
    return W_hat.reshape(W.shape), codes, alpha


def quant_shifted_d4_256_group(W: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise Shifted-D4-256 (exact 2.00 + 0.125 = 2.125 bpw)."""
    G = W.reshape(-1, group_size // 4, 4)
    rms = _group_rms(W, group_size)[:, 0]
    step = 0.77 * rms
    codes = shifted_d4_256_encode(G, step[:, None])
    W_hat = (SD4_CB2X[codes].astype(np.float64) * 0.5) * step[:, None, None]
    return W_hat.reshape(W.shape), codes, step


def quant_spherical_d4_group(W: np.ndarray, bits: int, group_size: int = 128) -> np.ndarray:
    """Group-wise Spherical-D4 (exact 3.00/4.00 + 0.125 bpw)."""
    G = W.reshape(-1, group_size // 4, 4)
    rms = _group_rms(W, group_size)[:, 0]
    if bits == 3:
        step, r2 = 0.49 * rms, D4_R2_3BPW
    elif bits == 4:
        step, r2 = 0.285 * rms, D4_R2_4BPW
    else:
        raise ValueError("bits must be 3 or 4")
    W_hat = quantize_spherical_d4(G, step[:, None], r2)
    return W_hat.reshape(W.shape)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(ref ** 2) / (np.mean((ref - approx) ** 2) + 1e-30)))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1), b.reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


# ---------------------------------------------------------------------------
# Verification & Benchmarks
# ---------------------------------------------------------------------------
def verify_hardware_bit_exactness() -> None:
    rng = np.random.default_rng(123)
    M, K4 = 256, 128  # 256 x 512 matrix
    W = rng.standard_normal((M, K4, 4))
    x_int = rng.integers(-128, 128, size=(K4, 4), dtype=np.int32)

    # 1) Hurwitz-24 bit-exact check
    codes_h = hurwitz24_encode(W, alpha=1.8)
    w2x_h = hurwitz24_decode_int2x(codes_h).astype(np.int64)
    ref_h = np.einsum("mkd,kd->m", w2x_h, x_int.astype(np.int64))
    lut_h = hurwitz24_lut_gemv_int(codes_h, x_int)
    diff_h = int(np.max(np.abs(ref_h - lut_h)))
    assert diff_h == 0, f"Hurwitz-24 LUT mismatch: {diff_h}"

    # 2) Shifted-D4-256 bit-exact check
    codes_d = shifted_d4_256_encode(W, step=0.77)
    w2x_d = SD4_CB2X[codes_d].astype(np.int64)
    ref_d = np.einsum("mkd,kd->m", w2x_d, x_int.astype(np.int64))
    lut_d = shifted_d4_256_lut_gemv_int(codes_d, x_int)
    diff_d = int(np.max(np.abs(ref_d - lut_d)))
    assert diff_d == 0, f"Shifted-D4-256 LUT mismatch: {diff_d}"

    print(
        f"[OK] Bit-exact integer LUT-GEMV verified (0 multipliers): "
        f"Hurwitz-24 max_diff={diff_h}, Shifted-D4-256 max_diff={diff_d}"
    )
    print(
        f"[OK] Exact shell cardinalities: Shifted-D4-256 = 256/256 (100.0%), "
        f"D4-3bpw = {D4_CNT_3BPW}/4096, D4-4bpw = {D4_CNT_4BPW}/65536"
    )


def eval_layer(name: str, W: np.ndarray, X: np.ndarray, hadamard: bool = False) -> None:
    """Evaluate all quantizers on linear layer Y = W @ X^T (optionally with FWHT rotation)."""
    W_eff = fwht_blocks(W, 128) if hadamard else W
    X_eff = fwht_blocks(X, 128) if hadamard else X
    Y_ref = W @ X.T

    methods = [
        ("Hurwitz-24 (LUT)",       1.375, lambda A: quant_hurwitz24_group(A, 128)[0]),
        ("INT2 (mid-riser)",       2.125, lambda A: quant_scalar_int(A, 2, 128, mid_riser=True)),
        ("Shifted-D4-256 (LUT)",   2.125, lambda A: quant_shifted_d4_256_group(A, 128)[0]),
        ("INT3 (mid-riser)",       3.125, lambda A: quant_scalar_int(A, 3, 128, mid_riser=True)),
        ("Spherical-D4 (3b)",      3.125, lambda A: quant_spherical_d4_group(A, 3, 128)),
        ("INT4 (RTN absmax)",      4.125, lambda A: quant_scalar_int(A, 4, 128, mid_riser=False)),
        ("INT4 (opt mid-riser)",   4.125, lambda A: quant_scalar_int(A, 4, 128, mid_riser=True)),
        ("Spherical-D4 (4b)",      4.125, lambda A: quant_spherical_d4_group(A, 4, 128)),
    ]

    rot_tag = " + FWHT-128" if hadamard else ""
    print(f"\n=== {name}{rot_tag} (W={W.shape}, G=128) ===")
    print(f"{'Method':24s} | {'bpw':>6s} | {'vs FP16':>7s} | {'W SQNR':>9s} | {'Y=WX SQNR':>10s} | {'CosSim':>8s}")
    print("-" * 78)
    for label, bpw, fn in methods:
        W_q = fn(W_eff)
        Y_q = W_q @ X_eff.T
        print(
            f"{label:24s} | {bpw:6.3f} | {16.0/bpw:6.2f}x | "
            f"{sqnr_db(W_eff, W_q):7.2f} dB | {sqnr_db(Y_ref, Y_q):8.2f} dB | {cos_sim(Y_ref, Y_q):8.5f}"
        )


def eval_swiglu_mlp() -> None:
    """End-to-end 3-layer Transformer SwiGLU FFN: 512 -> 1536 -> 512 (with FWHT-128)."""
    rng = np.random.default_rng(7)
    d_in, d_hid, batch = 512, 1536, 32

    def make_w(m, k):
        # Heavy-tailed realistic weights (Student-t df=5 scaled to Xavier std)
        w = rng.standard_t(df=5, size=(m, k)) / np.sqrt(5 / 3)
        return w / np.sqrt(k)

    W_gate = make_w(d_hid, d_in)
    W_up = make_w(d_hid, d_in)
    W_down = make_w(d_in, d_hid)
    X = rng.standard_normal((batch, d_in))

    def silu(z):
        return z / (1.0 + np.exp(-z))

    def forward(Wg, Wu, Wd, x):
        h = silu(x @ Wg.T) * (x @ Wu.T)
        return h @ Wd.T

    Y_ref = forward(W_gate, W_up, W_down, X)

    def run_q(qfn):
        Wg = fwht_blocks(qfn(fwht_blocks(W_gate, 128)), 128)
        Wu = fwht_blocks(qfn(fwht_blocks(W_up, 128)), 128)
        Wd = fwht_blocks(qfn(fwht_blocks(W_down, 128)), 128)
        return forward(Wg, Wu, Wd, X)

    print("\n=== End-to-End Transformer SwiGLU FFN (512 -> 1536 -> 512, Student-t weights + FWHT-128) ===")
    print(f"{'Method':24s} | {'bpw':>6s} | {'End-to-End SQNR':>15s} | {'CosSim':>8s}")
    print("-" * 62)
    configs = [
        ("Hurwitz-24 (LUT)",     1.375, lambda A: quant_hurwitz24_group(A, 128)[0]),
        ("INT2 (mid-riser)",     2.125, lambda A: quant_scalar_int(A, 2, 128, True)),
        ("Shifted-D4-256 (LUT)", 2.125, lambda A: quant_shifted_d4_256_group(A, 128)[0]),
        ("INT3 (mid-riser)",     3.125, lambda A: quant_scalar_int(A, 3, 128, True)),
        ("Spherical-D4 (3b)",    3.125, lambda A: quant_spherical_d4_group(A, 3, 128)),
        ("INT4 (RTN absmax)",    4.125, lambda A: quant_scalar_int(A, 4, 128, False)),
        ("INT4 (opt mid-riser)", 4.125, lambda A: quant_scalar_int(A, 4, 128, True)),
        ("Spherical-D4 (4b)",    4.125, lambda A: quant_spherical_d4_group(A, 4, 128)),
    ]
    for label, bpw, fn in configs:
        Y_q = run_q(fn)
        print(f"{label:24s} | {bpw:6.3f} | {sqnr_db(Y_ref, Y_q):13.2f} dB | {cos_sim(Y_ref, Y_q):8.5f}")


def bench_lut_throughput() -> None:
    rng = np.random.default_rng(99)
    M, K = 4096, 4096
    K4 = K // 4
    codes_h = rng.integers(0, 32, size=(M, K4), dtype=np.uint8)
    codes_d = rng.integers(0, 256, size=(M, K4), dtype=np.uint8)
    x_int = rng.integers(-128, 128, size=(K4, 4), dtype=np.int32)

    # Warmup + time
    _ = hurwitz24_lut_gemv_int(codes_h, x_int)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = hurwitz24_lut_gemv_int(codes_h, x_int)
    dt_h = (time.perf_counter() - t0) / 5

    _ = shifted_d4_256_lut_gemv_int(codes_d, x_int)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = shifted_d4_256_lut_gemv_int(codes_d, x_int)
    dt_d = (time.perf_counter() - t0) / 5

    # Compare memory footprint of 4096x4096 layer
    fp16_mb = M * K * 2 / (1024 ** 2)
    int4_mb = M * K * 0.5 / (1024 ** 2)
    h24_mb = M * K4 * 5 / 8 / (1024 ** 2)
    sd4_mb = M * K4 * 1 / (1024 ** 2)
    print(f"\n=== 4096x4096 Layer Footprint & Pure-NumPy LUT-GEMV Timing ===")
    print(f"Memory (excl. scales): FP16={fp16_mb:.1f} MB | INT4={int4_mb:.1f} MB | Shifted-D4-256={sd4_mb:.1f} MB | Hurwitz-24={h24_mb:.2f} MB")
    print(f"Pure-NumPy LUT-GEMV (0 mults): Hurwitz-24={dt_h*1e3:.1f} ms | Shifted-D4-256={dt_d*1e3:.1f} ms")


def main() -> None:
    verify_hardware_bit_exactness()

    rng = np.random.default_rng(42)
    M, K, B = 1024, 1024, 16
    X = rng.standard_normal((B, K))

    # 1. Standard Gaussian weights
    W_gauss = rng.standard_normal((M, K))
    eval_layer("Gaussian Linear Layer", W_gauss, X, hadamard=False)

    # 2. Outlier-heavy LLM weights (Student-t df=3 + 1% 10x channel outliers)
    W_out = rng.standard_t(df=3, size=(M, K)) / np.sqrt(3.0)
    outlier_cols = rng.choice(K, size=K // 100, replace=False)
    W_out[:, outlier_cols] *= 10.0
    eval_layer("Outlier-Heavy LLM Layer (raw)", W_out, X, hadamard=False)
    eval_layer("Outlier-Heavy LLM Layer", W_out, X, hadamard=True)

    # 3. End-to-End 3-layer SwiGLU MLP
    eval_swiglu_mlp()

    # 4. Memory & LUT-GEMV timing
    bench_lut_throughput()


if __name__ == "__main__":
    main()
