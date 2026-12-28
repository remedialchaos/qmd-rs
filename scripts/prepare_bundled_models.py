#!/usr/bin/env python3
"""Download and quantize models for `qmd-rs` bundled-models single-binary builds.

Uses only the Python standard library (no torch, transformers, or safetensors pip
packages required).

Outputs:
  <out_dir>/embedder/
    config.json
    tokenizer.json
    model.safetensors          (int8-quantized minishlab/potion-base-8M, ~7.5 MB)
  <out_dir>/reranker/
    config.json
    tokenizer.json
    model.safetensors          (per-row int8-quantized cross-encoder/ms-marco-MiniLM-L-6-v2, ~23 MB)
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import struct
import sys
import urllib.request
from pathlib import Path

EMBEDDER_REPO = "minishlab/potion-base-8M"
RERANKER_REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# 2D BERT weight matrices quantized to per-row symmetric int8 + f32 scale.
# Small 1D biases, LayerNorm parameters, position/token_type embeddings, and the
# classifier head stay in f32 (< 0.8 MB total).
RERANKER_QUANTIZE_SUFFIXES = (
    "embeddings.word_embeddings.weight",
    ".attention.self.query.weight",
    ".attention.self.key.weight",
    ".attention.self.value.weight",
    ".attention.output.dense.weight",
    ".intermediate.dense.weight",
    ".output.dense.weight",
    "pooler.dense.weight",
)


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MiB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "qmd-rs-model-prep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dest)
    print(f"  [saved]  {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MiB)")


def read_safetensors(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: file too short")
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_end = 8 + header_len
    if header_len == 0 or header_end > len(raw):
        raise ValueError(f"{path}: invalid header length {header_len}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    payload = raw[header_end:]
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if not (0 <= start <= end <= len(payload)):
            raise ValueError(f"{path}: invalid data_offsets for {name}: [{start}, {end}]")
    return header, payload


def validate_repo_id(repo: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo):
        raise ValueError(f"invalid HuggingFace repo id: {repo!r}")
    return repo


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype, shape, data = tensors[name]
        end = offset + len(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(data)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment for clean binary layout.
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        for chunk in chunks:
            out.write(chunk)
    os.replace(tmp, path)


def f16_to_f32_array(data: bytes) -> array.array:
    count = len(data) // 2
    out = array.array("f", [0.0]) * count
    for i in range(count):
        out[i] = struct.unpack_from("<e", data, i * 2)[0]
    return out


def bytes_to_f32_array(dtype: str, data: bytes) -> array.array:
    if dtype == "F32":
        arr = array.array("f")
        arr.frombytes(data)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr
    if dtype == "F16":
        return f16_to_f32_array(data)
    raise ValueError(f"unsupported floating dtype: {dtype}")


def quantize_global_i8(floats: array.array) -> bytes:
    max_abs = 0.0
    for v in floats:
        av = abs(v)
        if av > max_abs:
            max_abs = av
    scale = (127.0 / max_abs) if max_abs > 0.0 else 0.0
    out = bytearray(len(floats))
    for i, v in enumerate(floats):
        q = int(round(v * scale))
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        out[i] = q & 0xFF
    return bytes(out)


def quantize_per_row_i8(floats: array.array, rows: int, cols: int) -> tuple[bytes, bytes]:
    q_bytes = bytearray(rows * cols)
    scales = array.array("f", [0.0]) * rows
    for r in range(rows):
        base = r * cols
        max_abs = 0.0
        for c in range(cols):
            av = abs(floats[base + c])
            if av > max_abs:
                max_abs = av
        if max_abs > 0.0:
            scale = max_abs / 127.0
            inv_scale = 127.0 / max_abs
        else:
            scale = 1.0
            inv_scale = 0.0
        scales[r] = scale
        for c in range(cols):
            q = int(round(floats[base + c] * inv_scale))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            q_bytes[base + c] = q & 0xFF
    if sys.byteorder != "little":
        scales.byteswap()
    return bytes(q_bytes), scales.tobytes()


def prepare_embedder(out_dir: Path, cache_dir: Path, repo: str, force: bool) -> None:
    print(f"Preparing embedder ({repo})...")
    embed_out = out_dir / "embedder"
    embed_cache = cache_dir / "embedder"
    base_url = f"https://huggingface.co/{repo}/resolve/main"

    download_file(f"{base_url}/config.json", embed_out / "config.json", force=force)
    download_file(f"{base_url}/tokenizer.json", embed_out / "tokenizer.json", force=force)
    raw_safetensors = embed_cache / "model.safetensors"
    download_file(f"{base_url}/model.safetensors", raw_safetensors, force=force)

    out_safetensors = embed_out / "model.safetensors"
    if out_safetensors.exists() and not force:
        print(f"  [cached] quantized {out_safetensors} ({out_safetensors.stat().st_size / 1_048_576:.2f} MiB)")
        return

    header, payload = read_safetensors(raw_safetensors)
    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        raw = payload[start:end]
        if name in ("embeddings", "0", "embedding.weight") and dtype in ("F32", "F16"):
            print(f"  [quant]  {name} {shape} {dtype} -> I8 (global symmetric)")
            floats = bytes_to_f32_array(dtype, raw)
            q = quantize_global_i8(floats)
            out_tensors[name] = ("I8", shape, q)
        else:
            out_tensors[name] = (dtype, shape, raw)

    write_safetensors(out_safetensors, out_tensors, metadata={"source": repo, "quantization": "int8"})
    print(f"  [done]   {out_safetensors} ({out_safetensors.stat().st_size / 1_048_576:.2f} MiB)")


def should_quantize_reranker_tensor(name: str, shape: list[int]) -> bool:
    if len(shape) != 2:
        return False
    return any(name.endswith(suffix) for suffix in RERANKER_QUANTIZE_SUFFIXES)


def prepare_reranker(out_dir: Path, cache_dir: Path, repo: str, force: bool) -> None:
    print(f"Preparing reranker ({repo})...")
    rerank_out = out_dir / "reranker"
    rerank_cache = cache_dir / "reranker"
    base_url = f"https://huggingface.co/{repo}/resolve/main"

    download_file(f"{base_url}/config.json", rerank_out / "config.json", force=force)
    download_file(f"{base_url}/tokenizer.json", rerank_out / "tokenizer.json", force=force)
    raw_safetensors = rerank_cache / "model.safetensors"
    download_file(f"{base_url}/model.safetensors", raw_safetensors, force=force)

    out_safetensors = rerank_out / "model.safetensors"
    if out_safetensors.exists() and not force:
        print(f"  [cached] quantized {out_safetensors} ({out_safetensors.stat().st_size / 1_048_576:.2f} MiB)")
        return

    header, payload = read_safetensors(raw_safetensors)
    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    quantized_count = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        raw = payload[start:end]

        # Skip unused position_ids buffer if present.
        if name.endswith("position_ids"):
            continue

        if should_quantize_reranker_tensor(name, shape) and dtype in ("F32", "F16"):
            rows, cols = shape
            floats = bytes_to_f32_array(dtype, raw)
            q_bytes, scale_bytes = quantize_per_row_i8(floats, rows, cols)
            out_tensors[name] = ("I8", shape, q_bytes)
            out_tensors[f"{name}_scale"] = ("F32", [rows], scale_bytes)
            quantized_count += 1
        elif dtype == "F16":
            floats = bytes_to_f32_array("F16", raw)
            if sys.byteorder != "little":
                floats.byteswap()
            out_tensors[name] = ("F32", shape, floats.tobytes())
        else:
            out_tensors[name] = (dtype, shape, raw)

    write_safetensors(
        out_safetensors,
        out_tensors,
        metadata={"source": repo, "quantization": "per_row_int8"},
    )
    print(
        f"  [done]   {out_safetensors} ({out_safetensors.stat().st_size / 1_048_576:.2f} MiB, "
        f"{quantized_count} matrices quantized to per-row I8)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/var/tmp/qmd-bundled-models"),
        help="Output directory for prepared embedder/ and reranker/ models.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/var/tmp/qmd-bundled-models-cache"),
        help="Cache directory for raw downloaded safetensors.",
    )
    parser.add_argument("--embedder-repo", default=EMBEDDER_REPO)
    parser.add_argument("--reranker-repo", default=RERANKER_REPO)
    parser.add_argument("--force", action="store_true", help="Re-download and re-quantize.")
    args = parser.parse_args()

    prepare_embedder(args.out, args.cache, validate_repo_id(args.embedder_repo), args.force)
    prepare_reranker(args.out, args.cache, validate_repo_id(args.reranker_repo), args.force)
    print(f"\nReady! Build with:\n  QMD_BUNDLED_MODELS_DIR={args.out} cargo build --release -p qmd-rs-cli --no-default-features --features bundled-models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
