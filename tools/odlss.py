"""Loader and packing helpers for the alpindale/open-dlss5-nr weight file (used while adapting it to bruno's
model directory layout)."""
import json
import struct
import numpy as np

DTYPES = {"U8": "u1", "F16": "<f2", "F32": "<f4"}


def load(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    base = 8 + n
    meta = header.pop("__metadata__")
    manifest = json.loads(meta["open_dlss5_manifest"])
    tensors = {}
    for name, e in header.items():
        a, b = e["data_offsets"]
        tensors[name] = np.fromfile(path, dtype=DTYPES[e["dtype"]], count=(b - a) // np.dtype(DTYPES[e["dtype"]]).itemsize,
                                    offset=base + a).reshape(e["shape"])
    return meta, tensors, manifest


def packed_input_index(k):
    w = k & 31
    return (k & ~31) + (w & 16) + ((w & 15) >> 2) * 2 + (w & 1) + np.where(w & 2, 8, 0)


def inverse_packed_input_index(k):
    w = k & 31
    return (k & ~31) + (w & 17) + ((w & 2) << 1) + ((w & 4) << 1) + ((w & 8) >> 2)


def packed_weight_index(k, n, N):
    """Byte of weight (k, n) in a packed FP8 matrix with N columns (nr::packedWeightIndex)."""
    kIn, nIn = k & 31, n & 127
    lane = ((nIn & 7) << 2) | ((kIn & 15) >> 2)
    bil = (((nIn & 15) >> 3) << 3) | ((kIn >> 4) << 2) | (kIn & 3)
    return ((k >> 5) * N * 32 + (n >> 7) * 4096 + (nIn >> 6) * 2048 + ((nIn & 63) >> 4) * 512 + lane * 16 + bil)


def packed_f16_index(k, n, N):
    tiles = (N + 15) // 16
    tile = (k >> 4) * tiles + (n >> 4)
    kk, nn = k & 15, n & 15
    frag = np.where(kk >= 8, 2, 0) + (kk & 1)
    return tile * 256 + (((nn & 7) << 2) | ((kk & 7) >> 1)) * 8 + ((nn >> 3) & 1) * 4 + frag


def tiled_token(t):
    x, y = t & 7, t >> 3
    return (y >> 2) * 32 + (x >> 2) * 16 + (y & 3) * 4 + (x & 3)


def inverse_tiled_token(t):
    tile, w = t >> 4, t & 15
    return ((tile >> 1) * 4 + (w >> 2)) * 8 + (tile & 1) * 4 + (w & 3)


ROW_PERMS = {
    "natural": inverse_packed_input_index,   # logical row j is the natural channel: raw row inverse(j)
    "raw": lambda k: k,                      # logical row j is the raw fragment row
    "packed": packed_input_index,
}


def bit_permutation(bits):
    """The 120 permutations of the low `bits` bits of an index, as a list of index arrays."""
    import itertools
    out = []
    base = np.arange(1 << bits)
    for order in itertools.permutations(range(bits)):
        permuted = np.zeros_like(base)
        for i, b in enumerate(order):
            permuted |= ((base >> b) & 1) << i
        out.append(permuted)
    return out


def permuted_rows(order):
    """rows= function for pack_fp8 from a within-32 bit permutation."""
    table = bit_permutation(5)[order]
    return lambda k: (k & ~31) + table[k & 31]


COL_PERMS = {"id": lambda n: n}


def permuted_columns(order, bits=4):
    """columns= function: permute the low `bits` bits of the column index within its 128-wide tile."""
    table = bit_permutation(bits)[order]
    return lambda n: (n & ~((1 << bits) - 1)) + table[n & ((1 << bits) - 1)]


def pack_fp8(M, off, buf, rows="natural", columns="id"):
    """Write logical [K][N] matrix M into buf at byte off, in bruno's fragment order."""
    K, N = M.shape
    k = ROW_PERMS[rows](np.arange(K))[:, None]
    n = COL_PERMS[columns](np.arange(N))[None, :]
    idx = packed_weight_index(k, n, N).reshape(-1)
    piece = np.zeros(K * N, "u1")
    piece[idx] = np.ascontiguousarray(M).reshape(-1)
    buf[off:off + K * N] = piece


def pack_f16(M, off, buf):
    K, N = M.shape
    idx = packed_f16_index(np.arange(K)[:, None], np.arange(N)[None, :], N).reshape(-1)
    piece = np.zeros((K // 16) * ((N + 15) // 16) * 256, "<f2")   # one 256-half tile per 16x16
    piece[idx] = np.asarray(M, "<f2").reshape(-1)
    buf[off:off + piece.nbytes] = piece.view("u1")


_PRIOR_CACHE = {}


def prior_index(qtile, ktile):
    """raw half index for every (query, key) of one head: `cached[q, k]`."""
    if qtile not in _PRIOR_CACHE:
        _PRIOR_CACHE[qtile] = {}
    cache = _PRIOR_CACHE[qtile]
    if ktile in cache:
        return cache[ktile]
    index = np.zeros((64, 64), np.int64)
    for query in range(64):
        q = tiled_token(query) if qtile else query
        for key in range(64):
            physical = tiled_token(key) if ktile else key
            m, n = q & 15, physical & 15
            lane = ((m & 7) << 2) | ((n & 7) >> 1)
            index[query, key] = ((q >> 4) * 1024 + (physical >> 4) * 256 + lane * 8 + (n >> 3) * 4
                                 + (2 if m >= 8 else 0) + (n & 1))
    cache[ktile] = index
    return index


def pack_prior(bias, off, buf, keys="natural"):
    """logical [heads][64 query][64 key] -> raw fragment order. keys: 'natural' has both axes in natural window
    order (the runtime's own reader); 'physical' has the key axis in the 4x4-tiled order; 'raw', 'rawq' the
    other combinations, for a source whose convention is not documented."""
    qtile, ktile = {"natural": (1, 1), "physical": (1, 0), "rawq": (0, 1), "raw": (0, 0)}[keys]
    index = prior_index(qtile, ktile)
    heads = bias.shape[0]
    out = np.zeros(heads * 4096, "<f2")
    for h in range(heads):
        flat = np.zeros(4096, "<f2")
        flat[index.reshape(-1)] = bias[h].reshape(-1)
        out[h * 4096:(h + 1) * 4096] = flat
    buf[off:off + out.nbytes] = out.view("u1")


def put(off, buf, arr):
    raw = np.ascontiguousarray(arr).view("u1").reshape(-1)
    buf[off:off + raw.size] = raw
