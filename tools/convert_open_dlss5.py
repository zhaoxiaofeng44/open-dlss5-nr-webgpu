#!/usr/bin/env python3
"""Convert alpindale/open-dlss5-nr (dlss5nr.safetensors) into the model directory OpenDLSS-NR's WebGPU port
loads (manifest.json + model/stages/*), following ports/browser-webgpu/src/geometry.js.

  python3 tools/convert_open_dlss5.py --out models/nr-hf      # best measured conventions (bitperm54 rows)
                                      [--merge main-first|skip-first]

The source file does not document how its FP8 matrices relate to the fragment order the runtime reads, so the
three conventions that make sense are options; tools/imgtest.mjs runs each and compares with the reference.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import odlss  # noqa: E402


def align_up(v, a):
    return (v + a - 1) // a * a


def fused_layout(C, base=0):
    expert = C >= 64
    heads = C // 32
    E = C // 32 if expert else 0
    hidden = 128
    expand_bytes = E * C * 128 if expert else C * hidden
    ffn_bytes = (expand_bytes + E * 128 * 32 + E * 32 * C) if expert else expand_bytes + hidden * C
    l = dict(C=C, heads=heads, expert=expert, E=E, expand=base, contract=base + expand_bytes,
             w2=base + expand_bytes, w3=base + expand_bytes + (E * 128 * 32 if expert else 0))
    l["ffnCosSkip"] = base + ffn_bytes + 16
    l["qkv"] = l["ffnCosSkip"] + C * 2 + 16
    l["relative"] = l["qkv"] + C * C * 3
    l["scale"] = l["relative"] + heads * 8192
    l["projection"] = l["scale"] + align_up(heads * 4, 16)
    l["attnCosSkip"] = l["projection"] + C * C
    l["end"] = l["attnCosSkip"] + C * 2
    return l


def qkv_matrix(T, b, order="head"):
    parts = {"q": T[f"blocks.{b}.attention.query.e4m3"], "k": T[f"blocks.{b}.attention.key.e4m3"],
             "v": T[f"blocks.{b}.attention.value.e4m3"]}
    if order.startswith("order-"):
        q, k, v = (parts[c] for c in order[6:])
        order = "head"
    else:
        q, k, v = parts["q"], parts["k"], parts["v"]
    C = q.shape[0]
    heads = C // 32
    out = np.empty((C, C * 3), "u1")
    if order == "plain":   # all queries, then all keys, then all values
        return np.concatenate([q, k, v], axis=1)
    for h in range(heads):
        for p, part in enumerate((q, k, v)):
            out[:, h * 96 + p * 32:h * 96 + p * 32 + 32] = part[:, h * 32:h * 32 + 32]
    return out


class Converter:
    def __init__(self, T, opts):
        self.T, self.opts = T, opts
        self.rows = opts.rows
        self.tensors, self.stages, self.stage = [], [], []

    def emit(self, name, block, layer, buf):
        offset = sum(t.nbytes for t in self.stage)
        self.stage.append(buf)
        self.tensors.append(dict(name=name, block=block, layer=layer, stage=len(self.stages), stageOffset=offset,
                                 byteLength=int(buf.nbytes)))

    def flush(self):
        if self.stage:
            data = b"".join(bytes(t) for t in self.stage)
            sid = len(self.stages)
            os.makedirs(os.path.join(self.opts.out, "model", "stages"), exist_ok=True)
            with open(os.path.join(self.opts.out, "model", "stages", f"stage-{sid:02d}.bin"), "wb") as f:
                f.write(data)
            self.stages.append(dict(id=sid, file=f"stages/stage-{sid:02d}.bin", packedByteLength=len(data),
                                    byteLength=len(data), sha256=hashlib.sha256(data).hexdigest()))
            self.stage = []

    def prior(self, bias, off, buf):
        if "bias" in self.opts.zero:
            odlss.put(off, buf, np.zeros(bias.size, "<f2"))
        else:
            odlss.pack_prior(bias, off, buf, self.opts.bias)

    def fp8(self, M, off, buf):
        if any(part in self.opts.zero for part in ("ffn", "attention", "attnproj")):
            return   # ablation: leave the matrix zero
        odlss.pack_fp8(M, off, buf, self.rows, getattr(self.opts, 'columns', 'id'))

    def fp8_attn(self, M, off, buf):
        saved, self.rows = self.rows, getattr(self.opts, "rows_attn", None) or self.rows
        try:
            self.fp8(M, off, buf)
        finally:
            self.rows = saved

    def window(self, buf, l, b, ffn_scale=None):
        """FFN -> scales -> QKV -> prior -> head scales -> projection -> attention scale, at a fused layout."""
        T, C = self.T, l["C"]
        p = f"blocks.{b}."
        if l["expert"]:
            if self.opts.experts == "stacked":       # [expert][input][output], one K = E * C GEMM
                self.fp8(T[p + "ffn.expansion.e4m3"].reshape(l["E"] * C, 128), l["expand"], buf)
                self.fp8(T[p + "ffn.contraction.e4m3"].reshape(l["E"] * 128, 32), l["w2"], buf)
            else:                                     # one C -> E * 128 matrix, columns grouped by expert
                expand = T[p + "ffn.expansion.e4m3"]
                grouped = np.empty((C, l["E"] * 128), "u1")
                for e in range(l["E"]):
                    grouped[:, e * 128:(e + 1) * 128] = expand[e]
                self.fp8(grouped, l["expand"], buf)
                self.fp8(T[p + "ffn.contraction.e4m3"].reshape(l["E"] * 128, 32), l["w2"], buf)
            self.fp8(T[p + "ffn.projection.e4m3"], l["w3"], buf)
        else:
            self.fp8(T[p + "ffn.expansion.e4m3"], l["expand"], buf)
            self.fp8(T[p + "ffn.contraction.e4m3"].reshape(128, C), l["contract"], buf)
        odlss.put(l["ffnCosSkip"], buf, ffn_scale if ffn_scale is not None else T[p + "ffn.residual_scale"])
        self.fp8_attn(qkv_matrix(T, b, self.opts.qkv), l["qkv"], buf)
        self.prior(T[p + "attention.bias"], l["relative"], buf)
        odlss.put(l["scale"], buf, T[p + "attention.head_scale"])
        self.fp8_attn(np.zeros_like(T[p + "attention.projection.e4m3"]) if "attnproj" in self.opts.zero
                      else T[p + "attention.projection.e4m3"], l["projection"], buf)
        odlss.put(l["attnCosSkip"], buf, T[p + "attention.residual_scale"])

    def convert(self, manifest):
        sizes = {}
        for w in manifest["weights"]:
            if not w["name"].endswith(".layer"):
                continue
            block, layer = w["name"].split(".")[0][5:], w["name"].split(".")[1][5:]
            sizes.setdefault(int(block), {})[int(layer)] = w["data_size"]
        T = self.T
        rec = lambda b, l: f"block{b}.layer{l}.layer"

        # Block 0: the 16 -> 32 f16 input adapter sits after the FFN.
        size = sizes[0][0]
        buf = np.zeros(size, "u1")
        l = fused_layout(32)
        l.update(inputAdapter=8208, ffnCosSkip=9232, qkv=9312, relative=12384, scale=20576, projection=20592, attnCosSkip=21616)
        adapter = np.zeros((16, 32), "<f2")
        if getattr(self.opts, "adapter_shift", False):
            adapter[1:] = T["blocks.0.input.projection"]     # padding row first instead of last
        else:
            adapter[:15] = T["blocks.0.input.projection"]
        odlss.pack_f16(adapter, l["inputAdapter"], buf)
        self.window(buf, l, 0)
        self.emit(rec(0, 0), 0, 0, buf)
        blend = np.ascontiguousarray(T["blocks.70.output.blend_scale"]).view("u1")
        self.emit("block70.layer0.blend_scale", 70, 0, blend.copy())

        # Window blocks. The last block of each encoder level carries the 2x widening transition at the end.
        channels = {b: 32 for b in range(1, 5)}
        channels.update({b: 64 for b in range(5, 9)})
        channels.update({b: 128 for b in range(9, 15)})
        channels.update({b: 256 for b in range(15, 23)})
        transitions = {4: 32, 8: 64, 14: 128, 22: 256}
        for b, C in channels.items():
            l = fused_layout(C)
            buf = np.zeros(sizes[b][0], "u1")
            self.window(buf, l, b)
            if b in transitions:
                self.fp8(T[f"blocks.{b}.downsample.projection.e4m3"], l["end"], buf)
            self.emit(rec(b, 0), b, 0, buf)
        self.flush()

        # The 512 stage: eight 64 -> 256 -> 64 branches on a 512 -> 512 layer, over four records per block.
        for b in list(range(23, 31)) + list(range(40, 48)):
            p = f"blocks.{b}."
            buf = np.zeros(524288, "u1")
            self.fp8(T[p + "ffn.expansion_0.e4m3"], 0, buf)
            self.fp8(T[p + "ffn.expansion_1.e4m3"].reshape(8 * 64, 256), 262144, buf)
            self.fp8(T[p + "ffn.expansion_2.e4m3"].reshape(8 * 256, 64), 393216, buf)
            self.emit(rec(b, 0), b, 0, buf)
            buf = np.zeros(263168, "u1")
            self.fp8(T[p + "ffn.contraction.e4m3"], 0, buf)
            odlss.put(262144, buf, T[p + "ffn.residual_scale"])
            self.emit(rec(b, 1), b, 1, buf)
            buf = np.zeros(917568, "u1")
            self.fp8_attn(qkv_matrix(T, b, self.opts.qkv), 0, buf)
            self.prior(T[p + "attention.bias"], 786432, buf)
            odlss.put(917504, buf, T[p + "attention.head_scale"])
            self.emit(rec(b, 2), b, 2, buf)
            buf = np.zeros(263168, "u1")
            self.fp8_attn(np.zeros_like(T[p + "attention.projection.e4m3"]) if "attnproj" in self.opts.zero
                          else T[p + "attention.projection.e4m3"], 0, buf)
            odlss.put(262144, buf, T[p + "attention.residual_scale"])
            self.emit(rec(b, 3), b, 3, buf)
            if b == 30:
                buf = np.zeros(524304, "u1")
                self.fp8(T[p + "downsample.projection.e4m3"], 0, buf)
                self.emit(rec(30, 4), 30, 4, buf)
        self.flush()

        # The ViT: expand / contract / head scales then QKV / (two unread bytes) / projection.
        for b in range(31, 39):
            p = f"blocks.{b}."
            buf = np.zeros(4194320, "u1")
            self.fp8(T[p + "ffn.expansion.e4m3"], 0, buf)
            self.emit(rec(b, 0), b, 0, buf)
            buf = np.zeros(4196352, "u1")
            self.fp8(T[p + "ffn.contraction.e4m3"], 0, buf)
            odlss.put(4096 * 1024, buf, T[p + "ffn.residual_scale"])
            self.emit(rec(b, 1), b, 1, buf)
            buf = np.zeros(3145856, "u1")
            odlss.put(0, buf, T[p + "attention.head_scale"])
            self.fp8_attn(qkv_matrix(T, b, self.opts.qkv), 128, buf)
            self.emit(rec(b, 2), b, 2, buf)
            self.emit(rec(b, 3), b, 3, np.ascontiguousarray(T[p + "attention.output_scale"]).view("u1").copy())
            buf = np.zeros(1050624, "u1")
            self.fp8_attn(np.zeros_like(T[p + "attention.projection.e4m3"]) if "attnproj" in self.opts.zero
                          else T[p + "attention.projection.e4m3"], 0, buf)
            odlss.put(1024 * 1024, buf, T[p + "attention.residual_scale"])
            self.emit(rec(b, 4), b, 4, buf)
        buf = np.zeros(525312, "u1")   # block 39: out of the ViT
        self.fp8(T["blocks.39.upsample.projection.e4m3"], 0, buf)
        odlss.put(1024 * 512, buf, T["blocks.39.upsample.skip_scale"])
        self.emit(rec(39, 0), 39, 0, buf)
        self.flush()

        # Decoder: each level starts with a block that also holds the 2x upsample and its skip scale.
        for b, C in ((48, 256), (56, 128), (62, 64), (66, 32)):
            p = f"blocks.{b}."
            l = fused_layout(C)
            pad = 16 if C == 32 else 0
            buf = np.zeros(sizes[b][0], "u1")
            # after the FFN weights, where fusedLayout has its 16-byte pad
            l["upsampleWeight"] = l["w3"] + (l["E"] * 32 * C if l["expert"] else 0) if l["expert"] else l["contract"] + 128 * C
            l["ffnCosSkip"] = l["upsampleWeight"] + 2 * C * C + pad
            l["transitionScale"] = l["ffnCosSkip"] + C * 2 + pad
            l["qkv"] = l["transitionScale"] + C * 2
            l["relative"] = l["qkv"] + C * C * 3
            l["scale"] = l["relative"] + l["heads"] * 8192
            l["projection"] = l["scale"] + align_up(l["heads"] * 4, 16)
            l["attnCosSkip"] = l["projection"] + C * C
            l["end"] = l["attnCosSkip"] + C * 2
            assert l["end"] + 16 == sizes[b][0], (b, l["end"], sizes[b][0])
            self.window(buf, l, b)
            self.fp8(T[p + "upsample.projection.e4m3"], l["upsampleWeight"], buf)
            odlss.put(l["transitionScale"], buf, T[p + "upsample.merge_skip_scale"])
            self.emit(rec(b, 0), b, 0, buf)
        for b, C in ((49, 256), (50, 256), (51, 256), (52, 256), (53, 256), (54, 256), (55, 256),
                     (57, 128), (58, 128), (59, 128), (60, 128), (61, 128),
                     (63, 64), (64, 64), (65, 64), (67, 32), (68, 32), (69, 32)):
            buf = np.zeros(sizes[b][0], "u1")
            self.window(buf, fused_layout(C), b)
            self.emit(rec(b, 0), b, 0, buf)
        self.flush()

        # Block 70: the two merge scales, the block, and the 32 -> 4 f16 head.
        buf = np.zeros(21808, "u1")
        l = dict(C=32, heads=1, expert=False, expand=0, contract=4096, ffnCosSkip=8208, inputScale=8272,
                 adapterScale=8336, qkv=8400, relative=11472, scale=19664, projection=19680, attnCosSkip=20704,
                 postWeights=20784)
        first, second = ("merge.main_scale", "merge.encoder_skip_scale")
        if self.opts.merge == "skip-first":
            first, second = second, first
        odlss.put(l["inputScale"], buf, T["blocks.70." + first])
        odlss.put(l["adapterScale"], buf, T["blocks.70." + second])
        odlss.pack_f16(T["blocks.70.output.projection"], l["postWeights"], buf)
        ffn_scale = T["blocks.70.ffn.result_scale"]   # block 70 names its FFN scale differently
        self.window(buf, l, 70, ffn_scale=ffn_scale)
        self.emit(rec(70, 0), 70, 0, buf)
        self.flush()

        out = dict(totals=dict(blockCount=71, tensors=len(self.tensors), bytes=sum(s["byteLength"] for s in self.stages)),
                   source="alpindale/open-dlss5-nr dlss5nr.safetensors",
                   conventions=dict(rows=self.opts.rows, bias=self.opts.bias, merge=self.opts.merge),
                   stages=self.stages, tensors=self.tensors)
        with open(os.path.join(self.opts.out, "manifest.json"), "w") as f:
            json.dump(out, f, indent=1)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="models/open-dlss5-nr/dlss5nr.safetensors")
    ap.add_argument("--out", default="models/nr-hf")
    ap.add_argument("--rows", default=None,
                    help="row convention: natural, raw, packed or bitperm0..119; default is --kperm (54)")
    ap.add_argument("--bias", default="natural", choices=["natural", "physical", "rawq", "raw"])
    ap.add_argument("--kperm", type=int, default=54,
                    help="within-32 row bit permutation index (0..119); 54 is the best measured (default)")
    ap.add_argument("--rows-attn", default=None, help="row convention for the attention matrices only")
    ap.add_argument("--adapter-shift", action="store_true")
    ap.add_argument("--qkv", default="head", choices=["head", "plain"] + [f"order-{a}{b}{c}" for a in "qkv" for b in "qkv" for c in "qkv" if len({a, b, c}) == 3])
    ap.add_argument("--experts", default="stacked", choices=["stacked", "grouped"])
    ap.add_argument("--nperm", type=int, default=-1, help="within-16 column bit permutation index (0..23)")
    ap.add_argument("--zero", default="", help="ablation: comma list of bias,ffn,attention,head to zero")
    ap.add_argument("--merge", default="main-first", choices=["main-first", "skip-first"])
    opts = ap.parse_args()
    meta, T, manifest = odlss.load(opts.src)
    for i in range(120):
        odlss.ROW_PERMS.setdefault(f"bitperm{i}", odlss.permuted_rows(i))
    if opts.rows is None:
        opts.rows = f"bitperm{opts.kperm}"
    if opts.rows not in odlss.ROW_PERMS:
        ap.error(f"unknown row convention {opts.rows!r}")
    if opts.nperm >= 0:
        odlss.COL_PERMS[f"bitperm{opts.nperm}"] = odlss.permuted_columns(opts.nperm)
        opts.columns = f"bitperm{opts.nperm}"
    else:
        opts.columns = "id"
    out = Converter(T, opts).convert(manifest)
    print(f"{out['totals']['tensors']} tensors, {out['totals']['bytes'] / 2**20:.1f} MiB in {len(out['stages'])} stages -> {opts.out}")
    print("conventions:", out["conventions"])


if __name__ == "__main__":
    main()
