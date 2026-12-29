"""Extract the Qwen4-35B-A3B IQ4_NL PLE table from a Q4 GGUF shard.

Streams the raw ``per_layer_token_embd.weight`` rows (unchanged IQ4_NL block
bytes) into a standalone NInfer v2 override artifact with one U8 object per
logical PLE shard.  The source GGUF is parsed and validated instead of trusting
hard-coded offsets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import BinaryIO, Iterator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact.container import (  # noqa: E402
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layout_metadata import align_up  # noqa: E402


DEFAULT_SOURCE = Path(
    "F:/models/strata/models/qwen4-35b-a3b/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
)
DEFAULT_OUTPUT = Path("F:/models/ninfer/qwen4_35b_a3b.ple-iq4nl.ninfer")
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024

IDENTITY = ArtifactIdentity("qwen4-35b-a3b", "ple-iq4nl")
OBJECT_NAME = (
    "native/model/language_model/layers/1/ple/ple_embedding/"
    "ngram_embedding/shard_{}/weight"
)
SHARD_COUNT = 128
OBJECT_FORMAT = "U8"
OBJECT_LAYOUT = "contiguous-le-v1"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TENSOR_NAME = "per_layer_token_embd.weight"
GGUF_TENSOR_TYPE_IQ4_NL = 20
IQ4NL_BLOCK_VALUES = 32
IQ4NL_BLOCK_BYTES = 18  # 2-byte FP16 scale + 16 nibble bytes
EXPECTED_GGUF_DIMS = (128, 160_003_584)
EXPECTED_GGUF_FILE_SIZE = 11_520_258_240
EXPECTED_PAYLOAD_BASE = 192
EXPECTED_SPLIT = {"split.no": 1, "split.count": 2, "split.tensors.count": 912}

KVALUES_IQ4NL = (
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
)


class SourceError(ValueError):
    """The source GGUF does not match the expected PLE shard layout."""


# --------------------------------------------------------------------------
# GGUF v3 header parser (u8/i8/u16/i16/u32/i32/f32/bool/string/array/u64/i64/f64)
# --------------------------------------------------------------------------

_SCALAR_FORMATS = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("B", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}


class _GGUFReader:
    def __init__(self, handle: BinaryIO, label: str):
        self._handle = handle
        self._label = label

    def read_exact(self, count: int) -> bytes:
        data = self._handle.read(count)
        if len(data) != count:
            raise SourceError(
                f"{self._label}: truncated GGUF header (wanted {count} bytes, got {len(data)})"
            )
        return data

    def unpack(self, fmt: str) -> object:
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.read_exact(size))[0]

    def read_string(self) -> str:
        length = self.unpack("Q")
        assert isinstance(length, int)
        if length > 1 << 20:
            raise SourceError(f"{self._label}: unreasonable GGUF string length {length}")
        try:
            return self.read_exact(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SourceError(f"{self._label}: GGUF string is not UTF-8: {exc}") from exc

    def read_value(self, value_type: int) -> object:
        if value_type == 8:
            return self.read_string()
        if value_type == 9:
            element_type = self.unpack("I")
            count = self.unpack("Q")
            assert isinstance(element_type, int) and isinstance(count, int)
            if count > 1 << 24:
                raise SourceError(
                    f"{self._label}: unreasonable GGUF array length {count}"
                )
            if element_type == 8:
                return [self.read_string() for _ in range(count)]
            if element_type in _SCALAR_FORMATS:
                code, size = _SCALAR_FORMATS[element_type]
                raw = self.read_exact(count * size)
                return list(struct.unpack(f"<{count}{code}", raw))
            if element_type == 9:
                return [self.read_value(9) for _ in range(count)]
            raise SourceError(
                f"{self._label}: unsupported GGUF array element type {element_type}"
            )
        if value_type == 7:
            return bool(self.unpack("B"))
        if value_type in _SCALAR_FORMATS:
            code, _size = _SCALAR_FORMATS[value_type]
            return self.unpack(code)
        raise SourceError(f"{self._label}: unsupported GGUF value type {value_type}")


def parse_gguf_header(path: Path) -> tuple[dict[str, object], list[dict[str, object]], int]:
    """Parse the GGUF header; return (metadata, tensors, header_end_offset)."""

    with path.open("rb") as handle:
        reader = _GGUFReader(handle, str(path))
        magic = reader.read_exact(4)
        if magic != GGUF_MAGIC:
            raise SourceError(f"{path}: not a GGUF file (magic {magic!r})")
        version = reader.unpack("I")
        if version != GGUF_VERSION:
            raise SourceError(f"{path}: unsupported GGUF version {version}")
        tensor_count = reader.unpack("Q")
        kv_count = reader.unpack("Q")
        assert isinstance(tensor_count, int) and isinstance(kv_count, int)
        if tensor_count > 1 << 20 or kv_count > 1 << 20:
            raise SourceError(f"{path}: unreasonable GGUF counts")
        metadata: dict[str, object] = {}
        for _ in range(kv_count):
            key = reader.read_string()
            if key in metadata:
                raise SourceError(f"{path}: duplicate GGUF metadata key {key!r}")
            value_type = reader.unpack("I")
            assert isinstance(value_type, int)
            metadata[key] = reader.read_value(value_type)
        tensors: list[dict[str, object]] = []
        for _ in range(tensor_count):
            name = reader.read_string()
            n_dims = reader.unpack("I")
            assert isinstance(n_dims, int)
            if n_dims > 8:
                raise SourceError(f"{path}: tensor {name} has {n_dims} dimensions")
            dims = tuple(reader.unpack("Q") for _ in range(n_dims))
            ggml_type = reader.unpack("I")
            offset = reader.unpack("Q")
            assert isinstance(ggml_type, int) and isinstance(offset, int)
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "type": ggml_type,
                    "offset": offset,
                }
            )
        cursor = handle.tell()
    return metadata, tensors, cursor


# --------------------------------------------------------------------------
# Source validation and derived geometry
# --------------------------------------------------------------------------


def inspect_source(path: Path) -> dict[str, object]:
    """Validate the GGUF shard and derive the PLE geometry from its header."""

    if not path.is_file():
        raise SourceError(f"source GGUF not found: {path}")
    file_size = path.stat().st_size
    if file_size != EXPECTED_GGUF_FILE_SIZE:
        raise SourceError(
            f"{path}: file size {file_size} != expected {EXPECTED_GGUF_FILE_SIZE}"
        )
    metadata, tensors, cursor = parse_gguf_header(path)
    for key, expected in EXPECTED_SPLIT.items():
        if key not in metadata:
            raise SourceError(f"{path}: missing GGUF metadata key {key!r}")
        if metadata[key] != expected:
            raise SourceError(
                f"{path}: metadata {key}={metadata[key]!r}, expected {expected!r}"
            )
    if len(tensors) != 1:
        raise SourceError(f"{path}: expected 1 tensor, found {len(tensors)}")
    tensor = tensors[0]
    if tensor["name"] != GGUF_TENSOR_NAME:
        raise SourceError(
            f"{path}: tensor is {tensor['name']!r}, expected {GGUF_TENSOR_NAME!r}"
        )
    dims = tensor["dims"]
    if dims != EXPECTED_GGUF_DIMS:
        raise SourceError(
            f"{path}: tensor dims {dims}, expected {EXPECTED_GGUF_DIMS}"
        )
    if tensor["type"] != GGUF_TENSOR_TYPE_IQ4_NL:
        raise SourceError(
            f"{path}: tensor type {tensor['type']}, expected "
            f"{GGUF_TENSOR_TYPE_IQ4_NL} (IQ4_NL)"
        )
    if tensor["offset"] != 0:
        raise SourceError(
            f"{path}: tensor offset {tensor['offset']}, expected 0"
        )

    alignment_value = metadata.get("general.alignment", 32)
    if not isinstance(alignment_value, int) or isinstance(alignment_value, bool):
        raise SourceError(f"{path}: invalid general.alignment {alignment_value!r}")
    if alignment_value <= 0 or alignment_value & (alignment_value - 1):
        raise SourceError(f"{path}: alignment {alignment_value} is not a power of two")
    payload_base = align_up(cursor, alignment_value)
    if payload_base != EXPECTED_PAYLOAD_BASE:
        raise SourceError(
            f"{path}: derived payload base {payload_base} (cursor {cursor}, "
            f"alignment {alignment_value}) != expected {EXPECTED_PAYLOAD_BASE}"
        )

    ne0, ne1 = dims  # ne0 = contiguous inner dimension, ne1 = rows
    if ne0 % IQ4NL_BLOCK_VALUES:
        raise SourceError(
            f"{path}: inner dimension {ne0} is not a multiple of {IQ4NL_BLOCK_VALUES}"
        )
    row_bytes = (ne0 // IQ4NL_BLOCK_VALUES) * IQ4NL_BLOCK_BYTES
    total_rows = ne1
    if total_rows % SHARD_COUNT:
        raise SourceError(
            f"{path}: row count {total_rows} is not divisible by {SHARD_COUNT}"
        )
    rows_per_shard = total_rows // SHARD_COUNT
    shard_bytes = rows_per_shard * row_bytes
    payload_bytes = total_rows * row_bytes
    if payload_bytes != EXPECTED_GGUF_FILE_SIZE - payload_base:
        raise SourceError(
            f"{path}: derived payload length {payload_bytes} + base {payload_base} "
            f"!= file size {file_size}"
        )
    if payload_base + payload_bytes != file_size:
        raise SourceError(f"{path}: payload does not end at file size")
    if struct.unpack_from("<e", b"\x00\x3c")[0] != 1.0:  # sanity: IEEE FP16 available
        raise SourceError("host FP16 codec mismatch")
    return {
        "path": path,
        "file_size": file_size,
        "metadata": metadata,
        "cursor": cursor,
        "alignment": alignment_value,
        "payload_base": payload_base,
        "payload_bytes": payload_bytes,
        "ne0": ne0,
        "ne1": ne1,
        "row_bytes": row_bytes,
        "total_rows": total_rows,
        "rows_per_shard": rows_per_shard,
        "shard_bytes": shard_bytes,
    }


# --------------------------------------------------------------------------
# IQ4_NL decode (independent self-check / reporting only)
# --------------------------------------------------------------------------


def decode_iq4nl_row(row: bytes, row_bytes: int) -> list[float]:
    """Decode one 128-value row: 4 blocks of (FP16 scale, 16 nibble bytes)."""

    if len(row) != row_bytes:
        raise ValueError(f"IQ4_NL row has {len(row)} bytes, expected {row_bytes}")
    values: list[float] = []
    for block in range(row_bytes // IQ4NL_BLOCK_BYTES):
        start = block * IQ4NL_BLOCK_BYTES
        scale = struct.unpack_from("<e", row, start)[0]
        codes = row[start + 2 : start + IQ4NL_BLOCK_BYTES]
        for index in range(IQ4NL_BLOCK_VALUES):
            byte = codes[index & 15]
            nibble = (byte & 0x0F) if index < 16 else (byte >> 4)
            values.append(KVALUES_IQ4NL[nibble] * scale)
    return values


def check_row_scales(row: bytes, row_bytes: int) -> int:
    """Count blocks in a row whose FP16 scale is finite."""

    checked = 0
    for start in range(0, row_bytes, IQ4NL_BLOCK_BYTES):
        scale = struct.unpack_from("<e", row, start)[0]
        if not math.isfinite(scale):
            raise ValueError(f"non-finite IQ4_NL scale at row offset {start}")
        checked += 1
    return checked


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def object_name(index: int) -> str:
    return OBJECT_NAME.format(index)


def _source_chunks(
    handle: BinaryIO, remaining: int, chunk_bytes: int
) -> Iterator[bytes]:
    while remaining:
        block = handle.read(min(remaining, chunk_bytes))
        if not block:
            raise SourceError("source GGUF is truncated while streaming PLE payload")
        remaining -= len(block)
        yield block


def _sha256_file_range(
    path: Path, offset: int, length: int, chunk_bytes: int
) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        handle.seek(offset)
        remaining = length
        while remaining:
            block = handle.read(min(remaining, chunk_bytes))
            if not block:
                raise SourceError(f"truncated source while hashing {path}")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _sha256_payload_view(view: memoryview, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    for offset in range(0, len(view), chunk_bytes):
        digest.update(view[offset : offset + chunk_bytes])
    return digest.hexdigest()


def verify_artifact(
    path: Path,
    source_path: Path,
    source: dict[str, object],
    expected_objects: tuple[TensorObject, ...],
    chunk_bytes: int,
) -> dict[str, object]:
    payload_base = int(source["payload_base"])  # type: ignore[arg-type]
    rows_per_shard = int(source["rows_per_shard"])  # type: ignore[arg-type]
    row_bytes = int(source["row_bytes"])  # type: ignore[arg-type]
    shard_bytes = int(source["shard_bytes"])  # type: ignore[arg-type]
    payload_bytes = int(source["payload_bytes"])  # type: ignore[arg-type]
    if len(expected_objects) != SHARD_COUNT:
        raise ValueError("writer planned a different object count")
    total_object_bytes = sum(obj.bytes for obj in expected_objects)
    if total_object_bytes != payload_bytes:
        raise ValueError("planned object bytes differ from source payload bytes")
    padded_object_bytes = align_up(shard_bytes, 256)
    for index, obj in enumerate(expected_objects):
        if obj.offset != index * padded_object_bytes:
            raise ValueError(f"planned offset drift at shard {index}")

    sampled_rows = 0
    finite_scales = 0
    row_digest_sources: dict[int, str] = {}
    artifact_file_size = path.stat().st_size
    with Artifact(path) as art:
        if art.identity != IDENTITY:
            raise ValueError(f"artifact identity {art.identity!r} != {IDENTITY!r}")
        objects = art.objects
        if len(objects) != SHARD_COUNT:
            raise ValueError(f"artifact has {len(objects)} objects, expected {SHARD_COUNT}")
        if art.file_bytes != artifact_file_size:
            raise ValueError("artifact.file_bytes disagrees with stat size")
        for index, (obj, expected) in enumerate(zip(objects, expected_objects)):
            if not isinstance(obj, TensorObject):
                raise ValueError(f"object {index} is not a tensor")
            if obj.name != object_name(index):
                raise ValueError(f"object {index} name is {obj.name!r}")
            if obj.format != OBJECT_FORMAT:
                raise ValueError(f"object {index} format {obj.format!r}")
            if obj.shape != (rows_per_shard, row_bytes):
                raise ValueError(f"object {index} shape {obj.shape}")
            if obj.layout != OBJECT_LAYOUT:
                raise ValueError(f"object {index} layout {obj.layout!r}")
            if obj.bytes != shard_bytes:
                raise ValueError(f"object {index} bytes {obj.bytes} != {shard_bytes}")
            if obj.offset != expected.offset or obj.offset != index * padded_object_bytes:
                raise ValueError(f"object {index} offset {obj.offset} is unexpected")
        expected_file_size = (
            art.payload_offset + expected_objects[-1].offset + shard_bytes
        )
        if artifact_file_size != expected_file_size:
            raise ValueError(
                f"artifact file size {artifact_file_size} != expected {expected_file_size}"
            )

        # Sample rows from every shard, including shard boundaries and fixed
        # deterministic interior rows; decode-check the scales of every row.
        with source_path.open("rb") as handle:
            for index, obj in enumerate(objects):
                assert isinstance(obj, TensorObject)
                rows = {
                    0,
                    rows_per_shard - 1,
                    (index * 7919 + 13) % rows_per_shard,
                    1 + ((index * 104729 + 977) % (rows_per_shard - 2)),
                    (rows_per_shard // 2 + index * 131) % rows_per_shard,
                }
                view = art.payload(obj)
                try:
                    for row in sorted(rows):
                        source_offset = payload_base + (index * rows_per_shard + row) * row_bytes
                        handle.seek(source_offset)
                        expected_row = handle.read(row_bytes)
                        if len(expected_row) != row_bytes:
                            raise ValueError(
                                f"truncated source row {index}/{row}"
                            )
                        artifact_row = bytes(
                            view[row * row_bytes : (row + 1) * row_bytes]
                        )
                        if artifact_row != expected_row:
                            raise ValueError(
                                f"artifact row mismatch at shard {index}, row {row}"
                            )
                        finite_scales += check_row_scales(expected_row, row_bytes)
                        sampled_rows += 1
                finally:
                    view.release()

        # Full streaming sha256 over a few entire shards on both sides.
        hash_shards: dict[str, str] = {}
        for index in (0, 63, 127):
            obj = objects[index]
            assert isinstance(obj, TensorObject)
            source_digest = _sha256_file_range(
                source_path,
                payload_base + index * shard_bytes,
                shard_bytes,
                chunk_bytes,
            )
            view = art.payload(obj)
            try:
                artifact_digest = _sha256_payload_view(view, chunk_bytes)
            finally:
                view.release()
            if source_digest != artifact_digest:
                raise ValueError(f"sha256 mismatch on shard {index}")
            hash_shards[str(index)] = source_digest

        # Independent decode sanity check on first/last row.
        decode_sample: dict[str, object] = {}
        for shard_index, row_index in ((0, 0), (SHARD_COUNT - 1, rows_per_shard - 1)):
            obj = objects[shard_index]
            assert isinstance(obj, TensorObject)
            offset = payload_base + (shard_index * rows_per_shard + row_index) * row_bytes
            with source_path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.read(row_bytes)
            values = decode_iq4nl_row(raw, row_bytes)
            if len(values) != 128 or not all(math.isfinite(value) for value in values):
                raise ValueError(f"IQ4_NL decode sanity failed at shard {shard_index}")
            decode_sample[f"shard_{shard_index}_row_{row_index}"] = {
                "values": len(values),
                "min": min(values),
                "max": max(values),
                "first_4": values[:4],
            }

    row_digest_sources["sampled_rows"] = sampled_rows
    return {
        "identity": {"model_id": IDENTITY.model_id, "weights_id": IDENTITY.weights_id},
        "objects": len(expected_objects),
        "object_total_bytes": total_object_bytes,
        "padded_object_storage_bytes": (len(expected_objects) - 1) * padded_object_bytes
        + shard_bytes,
        "inter_object_padding_bytes": (len(expected_objects) - 1)
        * (padded_object_bytes - shard_bytes),
        "payload_offset": expected_file_size - ((len(expected_objects) - 1) * padded_object_bytes + shard_bytes),
        "file_bytes": artifact_file_size,
        "sampled_rows": sampled_rows,
        "sha256_shards": hash_shards,
        "finite_scales_checked": finite_scales,
        "decode_sample": decode_sample,
    }


def extract(
    source_path: Path,
    output_path: Path,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> dict[str, object]:
    if chunk_bytes < IQ4NL_BLOCK_BYTES * 16:
        raise ValueError("--chunk-bytes is too small")
    started = time.perf_counter()
    source = inspect_source(source_path)
    payload_base = int(source["payload_base"])  # type: ignore[arg-type]
    payload_bytes = int(source["payload_bytes"])  # type: ignore[arg-type]
    rows_per_shard = int(source["rows_per_shard"])  # type: ignore[arg-type]
    row_bytes = int(source["row_bytes"])  # type: ignore[arg-type]
    shard_bytes = int(source["shard_bytes"])  # type: ignore[arg-type]

    output_path = output_path.expanduser()
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")
    if output_path.resolve() == source_path.resolve():
        raise ValueError("output path must differ from source path")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".partial")
    if temporary.resolve() == source_path.resolve():
        raise ValueError("temporary path collides with source path")

    specs = [
        TensorSpec(
            object_name(index),
            (rows_per_shard, row_bytes),
            OBJECT_FORMAT,
            OBJECT_LAYOUT,
            encoded_bytes=shard_bytes,
        )
        for index in range(SHARD_COUNT)
    ]
    writer: ArtifactWriter | None = None
    try:
        with ArtifactWriter(temporary, IDENTITY, specs) as writer:
            with source_path.open("rb") as handle:
                for index in range(SHARD_COUNT):
                    source_offset = payload_base + index * shard_bytes
                    handle.seek(source_offset)
                    writer.write(
                        object_name(index),
                        _source_chunks(handle, shard_bytes, chunk_bytes),
                    )
                    if index % 8 == 7 or index == SHARD_COUNT - 1:
                        print(
                            f"wrote shard {index + 1}/{SHARD_COUNT} "
                            f"({time.perf_counter() - started:.1f}s)",
                            flush=True,
                        )
        try:
            with temporary.open("r+b") as handle:
                os.fsync(handle.fileno())
        except OSError:
            pass
        planned = writer.objects
        assert isinstance(planned, tuple)
        verification = verify_artifact(
            temporary, source_path, source, planned, chunk_bytes
        )
        temporary.replace(output_path)
    except BaseException:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass
        raise
    elapsed = time.perf_counter() - started
    final_size = output_path.stat().st_size
    if final_size != verification["file_bytes"]:
        raise ValueError(
            f"final file size {final_size} != verified size {verification['file_bytes']}"
        )
    return {
        "source": str(source_path),
        "output": str(output_path),
        "output_bytes": final_size,
        "elapsed_seconds": round(elapsed, 3),
        "source_metadata": {
            key: source["metadata"][key] for key in sorted(EXPECTED_SPLIT)  # type: ignore[index]
        },
        "source_payload_base": payload_base,
        "source_payload_bytes": payload_bytes,
        "rows_per_shard": rows_per_shard,
        "row_bytes": row_bytes,
        "shard_bytes": shard_bytes,
        "verification": verification,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)
    args = parser.parse_args(argv)
    report = extract(args.source, args.output, args.chunk_bytes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
