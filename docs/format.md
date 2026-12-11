# 运行时要求的模型格式，与源文件的一一对应

## 运行时侧

`repo/ports/browser-webgpu` 加载一个模型目录：

```
manifest.json
model/stages/stage-00.bin …
```

`manifest.json`：

```json
{ "totals": {"blockCount": 71},
  "stages": [{"id": 0, "file": "stages/stage-00.bin", "packedByteLength": …, "byteLength": …}],
  "tensors": [{"name": "block0.layer0.layer", "block": 0, "layer": 0,
               "stage": 0, "stageOffset": 0, "byteLength": 21696}] }
```

`block70.layer0.blend_scale` 是独立的两字节张量。字节顺序由 `src/model.js` 决定：

* FP8 矩阵：`packedWeightIndex(k, n, N)`（m16n8k32 B fragment 对，32 个 lane × 16 字节；
  外层按 k32-tile、n128-tile 排）；
* f16 矩阵：`packedF16WeightIndex(k, n, N)`（16×16 tile，m16n8k16 B fragment 对）；
* 注意力先验：`tiledToken(t)`，64×64 的 16×16 累加器 tile。

## 记录布局（与源文件中的 `blockN.layerM.layer` 记录一一对应）

| 记录 | 内容 |
| --- | --- |
| 0 | FFN W1、16 字节填充、W2、16 字节填充、16→32 f16 输入适配器、FFN 跳连尺度、16 字节填充、QKV、先验、f32 头尺度、投影、注意力跳连尺度、16 字节填充 |
| 常规窗口块（1..3、5..7、9..13、15..21、49..55、57..61、63..65、67..70） | FFN W1、填充、W2（<64 通道为密集 [128,C]）、填充、FFN 跳连尺度、填充、QKV（head-major）、先验、f32 头尺度、投影、注意力跳连尺度、填充 |
| 编码器级末块 4、8、14、22 | 同上，末尾追加 2× 加宽矩阵 `downsample.projection` |
| 解码器级首块 48、56、62、66 | FFN、2C→C 上采样矩阵、FFN 跳连尺度、（C=32 时 16 字节填充）、merge 跳连尺度、QKV… |
| 23..30、40..47 | 四条记录：`layer0` 分支 MLP（512×512 + 8×(64→256) + 8×(256→64)）；`layer1` 收缩 + 尺度；`layer2` QKV + 先验 + f32 头尺度；`layer3` 投影 + 尺度。block 30 另有 `layer4`：512→1024 |
| 31..38（ViT） | `layer0` 扩展（1024→4096）；`layer1` 收缩 + 尺度；`layer2` f32 头尺度（128 B）在前、QKV 在后；`layer3` 两个未被运行时读取的字节；`layer4` 投影 + 尺度 |
| 39 | 1024→512 上采样矩阵 + 跳连尺度 |
| 70 | merge.main_scale、merge.encoder_skip_scale、FFN（`ffn.result_scale`）、QKV、先验、f32 头尺度、投影、注意力尺度、32→4 f16 头 |

填充字节不参与计算；转换器写 0。

## 源文件的逻辑张量

来源：<https://huggingface.co/alpindale/open-dlss5-nr>（`dlss5nr.safetensors`，147,943,434 字节，
sha256 `38924124fd9565fcd6cc02ea8cabf694cdd9be5d5fbde4aaa5a9a9d5301202b3`）。本仓库不提交权重文件。


`dlss5nr.safetensors` 的 793 个张量命名与上表语义一一对应
（如 `blocks.N.attention.query.e4m3 [C,C]`、`blocks.N.ffn.expansion.e4m3 [E,C,128]`、
`blocks.31.attention.head_scale [32]`）。FP8 张量的 dtype 是 `|u1`（E4M3FN 原始位），
`matrix_axis_order` 标注为 `source,output`，即 `[K, N]`。

`tools/odlss.py` 提供读取与打包原语，`tools/convert_open_dlss5.py` 负责按上表把 153 条记录写进 5 个 stage。
