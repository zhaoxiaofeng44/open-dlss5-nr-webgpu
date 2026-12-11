#!/usr/bin/env python3
"""Load and check the alpindale/open-dlss5-nr weight file (format `open-dlss5-weights`, version 1).

The file is weights only: 793 logical tensors plus a manifest of the 153 NVIDIA resource records they came from.
There is no runtime for it. This script verifies the file against its own hashes and prints what it contains.

  python3 tools/inspect_open_dlss5.py [models/open-dlss5-nr/dlss5nr.safetensors]
"""
import hashlib
import json
import struct
import sys

import numpy as np

DTYPES = {"U8": "u1", "F16": "<f2", "F32": "<f4"}


def load(path):
    """-> (header, {name: ndarray}, manifest). Tensors are memory-mapped views of the file."""
    with open(path, "rb") as f:
        header_length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_length))
    data_start = 8 + header_length
    meta = header.pop("__metadata__")
    manifest = json.loads(meta["open_dlss5_manifest"])
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        tensors[name] = np.memmap(path, dtype=DTYPES[entry["dtype"]], mode="r", offset=data_start + start,
                                  shape=(entry["shape"] if entry["shape"] else (1,))).reshape(entry["shape"] or (1,))
    return meta, tensors, manifest


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "models/open-dlss5-nr/dlss5nr.safetensors"
    meta, tensors, manifest = load(path)

    bad = [t["name"] for t in manifest["logical_tensors"]
           if hashlib.sha256(np.ascontiguousarray(tensors[t["name"]]).tobytes()).hexdigest() != t["sha256"]]
    print(f"format {meta['format']} v{meta['format_version']}; source DLL sha256 {manifest['source_sha256'][:16]}...")
    print(f"logical tensors: {len(tensors)} (manifest lists {len(manifest['logical_tensors'])}), hash mismatches: {len(bad)}")
    if bad:
        print("  mismatched:", bad[:10])

    blocks = sorted({int(n.split(".")[1]) for n in tensors if n.startswith("blocks.")})
    print(f"blocks: {len(blocks)} (0..{blocks[-1]}), tensors per block: "
          + " ".join(f"{b}:{sum(1 for n in tensors if n.split('.')[1] == str(b))}" for b in blocks[:8]) + " ...")

    dtypes = {}
    for name, t in tensors.items():
        dtypes[t.dtype.str] = dtypes.get(t.dtype.str, 0) + int(t.nbytes)
    print("bytes by dtype:", {k: f"{v / 2**20:.1f} MiB" for k, v in dtypes.items()})

    def e4m3(b):
        b = b.astype(np.int32)
        sign = np.where(b & 0x80, -1, 1)
        exponent, mantissa = (b >> 3) & 15, b & 7
        return sign * np.where(exponent > 0, (mantissa / 8 + 1) * 2.0 ** (exponent - 7), mantissa / 8 * 2.0**-6)

    print("sample tensors:")
    for name in ("blocks.0.attention.query.e4m3", "blocks.9.ffn.expansion.e4m3", "blocks.31.attention.key.e4m3",
                 "blocks.0.attention.bias", "blocks.31.attention.head_scale", "blocks.70.output.blend_scale",
                 "blocks.0.input.projection"):
        t = tensors[name]
        if t.dtype == np.uint8:
            values = e4m3(np.asarray(t))
            print(f"  {name:36s} e4m3 {str(t.shape):16s} |w| max {np.abs(values).max():.4g}, "
                  f"mean {values.mean():+.5f}, NaN codes {(np.asarray(t) & 0x7f == 0x7f).sum()}")
        else:
            print(f"  {name:36s} {t.dtype.str} {str(t.shape):16s} min {t.min():.4g} max {t.max():.4g}")
    print("fp8 matrices must all stay within |w| <= 9 for a bounded-half runtime:",
          all(np.abs(e4m3(np.asarray(t))).max() <= 9 for t in tensors.values() if t.dtype == np.uint8))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
