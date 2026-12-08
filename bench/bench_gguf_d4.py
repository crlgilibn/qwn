#!/usr/bin/env python3
"""Benchmark Shifted-D4-256 (2b LUT) and Spherical-D4 (3b/4b) vs INT2/INT3/INT4
directly on real Q8_0 tensors mmap'd from GGUF models (zero external deps).
"""

from __future__ import annotations

import mmap
import struct
import sys
from pathlib import Path
import numpy as np

from hurwitz_proto import (
    SD4_CB2X,
    cos_sim,
    fwht_blocks,
    quant_scalar_int,
    quant_shifted_d4_256_group,
    quant_spherical_d4_group,
    shifted_d4_256_lut_gemv_int,
    sqnr_db,
)

# GGUF metadata value types
GGUF_TYPE_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8, # UINT64
    11: 8, # INT64
    12: 8, # FLOAT64
}
GGML_TYPE_Q8_0 = 8


class GGUFReader:
    """Minimal zero-dependency GGUF v2/v3 mmap reader for Q8_0 tensors."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f = self.path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        self.alignment = 32
        self._parse()

    def close(self) -> None:
        self._mm.close()
        self._f.close()

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos : pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _skip_val(self, vtype: int, pos: int) -> int:
        if vtype in GGUF_TYPE_SIZES:
            return pos + GGUF_TYPE_SIZES[vtype]
        if vtype == 8:  # STRING
            _, pos = self._read_str(pos)
            return pos
        if vtype == 9:  # ARRAY
            elem_type, pos = self._read_u32(pos)
            count, pos = self._read_u64(pos)
            if elem_type in GGUF_TYPE_SIZES:
                return pos + count * GGUF_TYPE_SIZES[elem_type]
            for _ in range(count):
                pos = self._skip_val(elem_type, pos)
            return pos
        raise ValueError(f"Unknown GGUF value type {vtype} at {pos}")

    def _parse(self) -> None:
        mm = self._mm
        if mm[:4] != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        pos = 24
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            if key == "general.alignment" and vtype == 4:
                self.alignment, pos = self._read_u32(pos)
            else:
                pos = self._skip_val(vtype, pos)

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(d)
            ggml_type, pos = self._read_u32(pos)
            offset, pos = self._read_u64(pos)
            # GGUF dims are stored fastest-changing first; reverse to (rows, cols)
            shape = tuple(reversed(dims))
            self.tensors[name] = (shape, ggml_type, offset)

        # Align data start
        rem = pos % self.alignment
        self.data_offset = pos + (self.alignment - rem if rem else 0)

    def read_q8_0(self, name: str, max_rows: int | None = None) -> np.ndarray:
        """Dequantize a 2D Q8_0 tensor (optionally first `max_rows` rows) to float64."""
        shape, ggml_type, offset = self.tensors[name]
        if ggml_type != GGML_TYPE_Q8_0:
            raise ValueError(f"Tensor {name} is type {ggml_type}, expected Q8_0 ({GGML_TYPE_Q8_0})")
        if len(shape) != 2:
            raise ValueError(f"Expected 2D tensor, got {shape}")
        rows, cols = shape
        if cols % 32 != 0:
            raise ValueError(f"cols={cols} not divisible by 32")
        use_rows = min(rows, max_rows) if max_rows else rows
        n_blocks = use_rows * (cols // 32)
        n_bytes = n_blocks * 34
        start = self.data_offset + offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=n_bytes, offset=start).reshape(n_blocks, 34)
        scales = raw[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
        quants = raw[:, 2:].view(np.int8).astype(np.float32)     # (n_blocks, 32)
        out = (quants * scales).reshape(use_rows, cols).astype(np.float64)
        return out


def pick_representative_tensors(reader: GGUFReader) -> list[str]:
    """Pick 4 diverse Q8_0 2D weight matrices (mid-layer attn + ffn) with cols % 128 == 0."""
    q8_2d = [
        (name, shape)
        for name, (shape, t, _) in reader.tensors.items()
        if t == GGML_TYPE_Q8_0 and len(shape) == 2 and shape[1] % 128 == 0 and shape[0] >= 512
        and "blk." in name
    ]
    # Find middle layer index
    blk_ids = sorted({int(n.split("blk.")[1].split(".")[0]) for n, _ in q8_2d})
    mid = blk_ids[len(blk_ids) // 2]
    prefix = f"blk.{mid}."
    mid_tensors = [n for n, _ in q8_2d if n.startswith(prefix)]
    # Prefer attn_q, attn_v (or attn_qkv), ffn_gate, ffn_down
    wanted = []
    for suffix in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight", "ffn_gate.weight", "ffn_down.weight"):
        cand = prefix + suffix
        if cand in mid_tensors:
            wanted.append(cand)
    return wanted[:4] if wanted else mid_tensors[:4]


def benchmark_model(path: Path) -> None:
    print(f"\n{'='*86}")
    print(f"MODEL: {path.name} ({path.stat().st_size / (1024**3):.2f} GB)")
    print(f"{'='*86}")
    rng = np.random.default_rng(42)

    with GGUFReader(path) as reader:
        names = pick_representative_tensors(reader)
        print(f"Total tensors: {len(reader.tensors)} | Selected mid-layer Q8_0 tensors:")
        for n in names:
            print(f"  - {n}: shape={reader.tensors[n][0]}")

        # Quick bit-exact integer LUT check on first real tensor
        W0 = reader.read_q8_0(names[0], max_rows=256)
        _, codes0, _ = quant_shifted_d4_256_group(fwht_blocks(W0, 128), 128)
        K4 = W0.shape[1] // 4
        codes_2d = codes0.reshape(W0.shape[0], K4)
        x_int = rng.integers(-128, 128, size=(K4, 4), dtype=np.int32)
        ref = np.einsum("mkd,kd->m", SD4_CB2X[codes_2d].astype(np.int64), x_int.astype(np.int64))
        lut = shifted_d4_256_lut_gemv_int(codes_2d, x_int)
        assert int(np.max(np.abs(ref - lut))) == 0
        print(f"[OK] Bit-exact Shifted-D4-256 integer LUT-GEMV on real {names[0]}: max_diff=0")

        # Evaluate each selected tensor (cap rows at 1024 for fast ~2s/tensor CPU run)
        for name in names:
            W = reader.read_q8_0(name, max_rows=1024)
            X = rng.standard_normal((16, W.shape[1]))
            Y_ref = W @ X.T

            W_rot = fwht_blocks(W, 128)
            X_rot = fwht_blocks(X, 128)

            # Weight kurtosis / outlier ratio diagnostic
            rms = np.sqrt(np.mean(W ** 2))
            max_ratio = np.max(np.abs(W)) / (rms + 1e-12)
            print(f"\n--- {name} {W.shape} (max/|rms|={max_ratio:.1f}x) ---")
            print(
                f"{'Method':22s} | {'bpw':>5s} | "
                f"{'Raw W SQNR':>10s} | {'FWHT W SQNR':>11s} | {'FWHT Y SQNR':>11s} | {'CosSim':>7s}"
            )
            print("-" * 82)

            configs = [
                ("INT2 (mid-riser)",     2.125, lambda A: quant_scalar_int(A, 2, 128, True)),
                ("Shifted-D4-256 (LUT)", 2.125, lambda A: quant_shifted_d4_256_group(A, 128)[0]),
                ("INT3 (mid-riser)",     3.125, lambda A: quant_scalar_int(A, 3, 128, True)),
                ("Spherical-D4 (3b)",    3.125, lambda A: quant_spherical_d4_group(A, 3, 128)),
                ("INT4 (RTN absmax)",    4.125, lambda A: quant_scalar_int(A, 4, 128, False)),
                ("INT4 (opt mid-riser)", 4.125, lambda A: quant_scalar_int(A, 4, 128, True)),
                ("Spherical-D4 (4b)",    4.125, lambda A: quant_spherical_d4_group(A, 4, 128)),
            ]
            for label, bpw, fn in configs:
                Wq_raw = fn(W)
                Wq_rot = fn(W_rot)
                Yq_rot = Wq_rot @ X_rot.T
                print(
                    f"{label:22s} | {bpw:5.3f} | "
                    f"{sqnr_db(W, Wq_raw):8.2f} dB | {sqnr_db(W_rot, Wq_rot):9.2f} dB | "
                    f"{sqnr_db(Y_ref, Yq_rot):9.2f} dB | {cos_sim(Y_ref, Yq_rot):7.5f}"
                )


def main() -> None:
    models = [
        Path("/home/ibz/dev/bin/Spark-X2.5-4B-Q8_0.gguf"),
        Path("/home/ibz/dev/bin/Qwen3.5-9B-Q8_0.gguf"),
    ]
    for m in models:
        if m.exists():
            benchmark_model(m)
        else:
            print(f"Missing: {m}", file=sys.stderr)


if __name__ == "__main__":
    main()
