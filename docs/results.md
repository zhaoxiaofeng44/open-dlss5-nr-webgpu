# 测量结果

## 推理

| 分辨率 | GPU 时间 | 说明 |
| --- | --- | --- |
| 320×320 | ≈0.35 s | 约定扫描用 |
| 512×512 | ≈0.62–0.80 s | 人脸裁剪对比用 |
| 2048×1152 | 4.9 s | demo 全图；含加载/编译的总墙钟约 20 s |

head 输出全部有限（2048×1152 时 7,077,888 / 7,077,888），最大 |残差| 1.40。

`node tools/check_numerics.mjs`：numerics agree with the Vulkan reference（本机 Metal 栈正常）。

## 与官方参考的差距（平均绝对差，色阶）

人脸 320×320 裁剪（4 个位置）：

| 行序 | 裁剪 1 | 裁剪 2 | 裁剪 3 | 裁剪 4 |
| --- | --- | --- | --- | --- |
| `bitperm54`（当前默认） | 18.01 | 17.52 | 19.38 | 16.40 |
| `bitperm56` | 20.50 | 17.00 | 20.84 | 18.71 |
| 自然序 `bitperm12` | 27.50 | — | — | — |
| 原始输入 | 29.10 | — | — | — |

512×512 裁剪：输入 29.10，`bitperm54` 23.83，`bitperm56` 20.37（两者在不同裁剪上互有胜负，
但 4 张人脸裁剪平均 `bitperm54` 更稳）。

## 图片

运行 `./tools/run-demo.sh` 生成（不随仓库提交）；仓库内只保留了缩小的示意
`docs/assets/demo-comparison.jpg`。

* `test-out/demo-full.png` — 2048×1152 输出
* `test-out/demo-full-compare.png` — 输入 / 输出 / 官方参考
* `test-out/demo-face.png`、`demo-face-compare.png`、`demo-face-zoom.png` — 512×512 人脸裁剪
* `test-out/flat/` — 平坦灰图探针（含 attention 消融）
