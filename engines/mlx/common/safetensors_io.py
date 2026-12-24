"""Fast mmap-backed Safetensors reader supporting both standard and aligned layouts.

`locraft-app` MLX checkpoints (e.g. Qwen3-VL-32B MLX INT4) insert alignment
padding between tensors for zero-copy Metal mmap, which the strict Rust
`safetensors` crate rejects. This pure-Python + mmap reader parses the JSON
header directly and constructs `mlx.core.array` views cleanly for both standard
and aligned safetensors files, as well as sharded `.index.json` checkpoints.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from typing import Iterable

import mlx.core as mx
import numpy as np


_DTYPE_INFO = {
    "F32": (np.float32, mx.float32, 4),
    "F16": (np.float16, mx.float16, 2),
    "BF16": (np.uint16, mx.bfloat16, 2),
    "F8_E4M3": (np.uint8, mx.uint8, 1),
    "I8": (np.int8, mx.int8, 1),
    "U8": (np.uint8, mx.uint8, 1),
    "I16": (np.int16, mx.int16, 2),
    "U16": (np.uint16, mx.uint16, 2),
    "I32": (np.int32, mx.int32, 4),
    "U32": (np.uint32, mx.uint32, 4),
    "I64": (np.int64, mx.int64, 8),
    "U64": (np.uint64, mx.uint64, 8),
}


class AlignedSafetensorsFile:
    """Memory-mapped single safetensors file reader with alignment tolerance."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._data_offset = 8 + header_len
        raw = json.loads(self._mm[8 : 8 + header_len])
        self.metadata: dict[str, str] = raw.pop("__metadata__", {}) or {}
        self.tensors: dict[str, dict] = raw
        self._mx_map: dict[str, mx.array] | bool | None = None

    def close(self) -> None:
        self._mx_map = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> AlignedSafetensorsFile:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> Iterable[str]:
        return self.tensors.keys()

    def __contains__(self, key: str) -> bool:
        return key in self.tensors

    def info(self, key: str) -> tuple[str, list[int]]:
        meta = self.tensors[key]
        return meta["dtype"], meta["shape"]

    def get_bytes(self, key: str) -> bytes:
        start, end = self.tensors[key]["data_offsets"]
        return self._mm[self._data_offset + start : self._data_offset + end]

    def get_numpy(self, key: str) -> np.ndarray:
        meta = self.tensors[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        np_dtype, _, _ = _DTYPE_INFO[dtype_str]
        buf = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        return np.frombuffer(buf, dtype=np_dtype).reshape(shape)

    def get_mlx(self, key: str, dtype: mx.Dtype | None = None) -> mx.array:
        # Fast zero-copy native MLX mmap loader for standard (non-padded) safetensors (~5-10x faster!)
        if self._mx_map is None:
            try:
                loaded = mx.load(str(self.path))
                self._mx_map = loaded if isinstance(loaded, dict) else False
            except Exception:
                self._mx_map = False
        if isinstance(self._mx_map, dict) and key in self._mx_map:
            out = self._mx_map[key]
            if dtype is not None and out.dtype != dtype:
                out = out.astype(dtype)
            return out

        meta = self.tensors[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        np_dtype, mx_dtype, _ = _DTYPE_INFO[dtype_str]
        buf = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape)
        out = mx.array(arr)
        if dtype_str == "BF16":
            out = out.view(mx.bfloat16)
        if dtype is not None and out.dtype != dtype:
            out = out.astype(dtype)
        return out

    def get_rows_mlx(self, key: str, indices: list[int] | np.ndarray, dtype: mx.Dtype | None = None) -> mx.array:
        """Read selected leading-dimension rows without materializing the full table."""
        meta = self.tensors[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        np_dtype, _, itemsize = _DTYPE_INFO[dtype_str]
        row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        row_bytes = row_elems * itemsize
        base = self._data_offset + start
        idx_arr = np.asarray(indices, dtype=np.int64)
        out_np = np.empty((len(idx_arr), *shape[1:]), dtype=np_dtype)
        for i, r in enumerate(idx_arr):
            off = base + int(r) * row_bytes
            out_np[i] = np.frombuffer(memoryview(self._mm)[off : off + row_bytes], dtype=np_dtype).reshape(shape[1:])
        out = mx.array(out_np)
        if dtype_str == "BF16":
            out = out.view(mx.bfloat16)
        if dtype is not None and out.dtype != dtype:
            out = out.astype(dtype)
        return out


class CheckpointStore:
    """Unified mmap reader for single-file or sharded Safetensors checkpoints."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        self._shards: list[AlignedSafetensorsFile] = []
        self._map: dict[str, AlignedSafetensorsFile] = {}
        self.metadata: dict[str, str] = {}

        if p.is_dir():
            idx = p / "model.safetensors.index.json"
            if idx.is_file():
                p = idx
            else:
                st = sorted(p.glob("*.safetensors"))
                if len(st) == 1:
                    p = st[0]
                elif st:
                    for shard_path in st:
                        sf = AlignedSafetensorsFile(shard_path)
                        self._shards.append(sf)
                        self.metadata.update(sf.metadata)
                        for k in sf.keys():
                            self._map[k] = sf
                    return
                else:
                    raise FileNotFoundError(f"No safetensors checkpoint found in {p}")

        if p.name.endswith(".index.json"):
            weight_map = json.loads(p.read_text(encoding="utf-8"))["weight_map"]
            opened: dict[str, AlignedSafetensorsFile] = {}
            for shard_name in sorted(set(weight_map.values())):
                sf = AlignedSafetensorsFile(p.parent / shard_name)
                self._shards.append(sf)
                self.metadata.update(sf.metadata)
                opened[shard_name] = sf
            for k, shard_name in weight_map.items():
                self._map[k] = opened[shard_name]
        else:
            sf = AlignedSafetensorsFile(p)
            self._shards.append(sf)
            self.metadata.update(sf.metadata)
            for k in sf.keys():
                self._map[k] = sf

    def close(self) -> None:
        for sf in self._shards:
            sf.close()
        self._shards.clear()
        self._map.clear()

    def __enter__(self) -> CheckpointStore:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> Iterable[str]:
        return self._map.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._map

    def info(self, key: str) -> tuple[str, list[int]]:
        return self._map[key].info(key)

    def get_bytes(self, key: str) -> bytes:
        return self._map[key].get_bytes(key)

    def get_numpy(self, key: str) -> np.ndarray:
        return self._map[key].get_numpy(key)

    def get_mlx(self, key: str, dtype: mx.Dtype | None = None) -> mx.array:
        return self._map[key].get_mlx(key, dtype=dtype)

    def get_rows_mlx(self, key: str, indices: list[int] | np.ndarray, dtype: mx.Dtype | None = None) -> mx.array:
        return self._map[key].get_rows_mlx(key, indices, dtype=dtype)


def save_safetensors_stream(
    output_path: str | Path,
    tensor_specs: list[tuple[str, str, list[int], int]],
    data_writer,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a large safetensors file with minimal peak RAM via two-pass/streaming layout.

    `tensor_specs`: list of `(name, dtype_str, shape, nbytes)`
    `data_writer(fp)`: callback that writes each tensor's raw bytes in exact `tensor_specs` order.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")

    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, dtype_str, shape, nbytes in tensor_specs:
        header[name] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + int(nbytes)],
        }
        offset += int(nbytes)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with tmp.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        data_writer(fp)
    tmp.replace(out)
    return out


def mlx_dtype_to_safetensors(dt: mx.Dtype) -> tuple[str, int]:
    if dt == mx.float32:
        return "F32", 4
    if dt == mx.float16:
        return "F16", 2
    if dt == mx.bfloat16:
        return "BF16", 2
    if dt == mx.uint32:
        return "U32", 4
    if dt == mx.int32:
        return "I32", 4
    if dt == mx.int8:
        return "I8", 1
    if dt == mx.uint8:
        return "U8", 1
    raise ValueError(f"Unsupported MLX dtype for safetensors: {dt}")


def mlx_array_to_bytes(arr: mx.array) -> bytes:
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.asarray(arr.view(mx.uint16), dtype=np.uint16).tobytes()
    return np.asarray(arr).tobytes()
