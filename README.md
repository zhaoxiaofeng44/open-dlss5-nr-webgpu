# open-dlss5-nr → OpenDLSS-NR（bruno）转换与测试

把 `alpindale/open-dlss5-nr` 的 148 MB `dlss5nr.safetensors` 转成 OpenDLSS-NR（bruno-OpenDLSS5）运行时能加载的
模型目录，并在 macOS 上用它的 WebGPU 后端跑 demo 图验证。

**当前状态**：链路已打通并能出图（2048×1152 单帧 4.9 s），画面主体、皮肤与胡须细节已经对上官方参考；
残留问题见「已知问题」——源文件的 FP8 行序没有完全确定，输出还有横向条纹纹理与整体偏暗。

| | 与官方 NR-on 的平均差（人脸区域，色阶） |
| --- | --- |
| 原始输入 | 29.1 |
| 当前转换结果（`bitperm54`） | 23.8 |
| 用 bruno/MLX-DLSS 的“自然”行序 | 27.5 |

![输入 / 当前转换结果 / 官方参考](docs/assets/demo-comparison.jpg)

（左：NR off 输入，中：本仓库转换后模型的输出，右：官方 NR on 参考。`./tools/run-demo.sh` 会在 `test-out/`
生成全尺寸版本。）

## 获取模型与运行时

**权重（本仓库不提交）**：[`alpindale/open-dlss5-nr`](https://huggingface.co/alpindale/open-dlss5-nr)

* 模型页：<https://huggingface.co/alpindale/open-dlss5-nr>
* 文件页：<https://huggingface.co/alpindale/open-dlss5-nr/blob/main/dlss5nr.safetensors>
* 直链：<https://huggingface.co/alpindale/open-dlss5-nr/resolve/main/dlss5nr.safetensors>（147,943,434 字节）

```sh
# 任选其一，放到 models/open-dlss5-nr/dlss5nr.safetensors
huggingface-cli download alpindale/open-dlss5-nr dlss5nr.safetensors \
  --local-dir models/open-dlss5-nr
curl -L -o models/open-dlss5-nr/dlss5nr.safetensors \
  https://huggingface.co/alpindale/open-dlss5-nr/resolve/main/dlss5nr.safetensors
python3 tools/inspect_open_dlss5.py        # 校验：793 个张量哈希全部一致
```

**运行时（bruno-OpenDLSS5，本仓库不提交）**：

```sh
git clone https://github.com/serbru20066666/bruno-OpenDLSS5 repo
(cd repo/ports/browser-webgpu && npm install)
```

上游实现：[OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR)（MIT）。

## 目录

```
models/open-dlss5-nr/dlss5nr.safetensors   源权重（仅权重，无运行时）
models/nr-hf/                              转换后的模型目录（manifest.json + model/stages/*，140.8 MiB）
repo/                                      bruno-OpenDLSS5 检出（含本机 macOS 适配）
  ports/browser-webgpu/                    WebGPU 后端：跑模型的运行时
  ports/browser-webgpu/web/imgtest.html    本仓库新增：单图推理页（+ imgtest.js）
web/
  imgtest.html / imgtest.js                单图推理页（运行时从 repo/ 检出，会被自动拷进端口目录）
tools/
  odlss.py                                 safetensors 读取 + fragment 打包原语
  inspect_open_dlss5.py                    结构/哈希检查
  convert_open_dlss5.py                    转换器（默认：bitperm54 行序、自然 bias 序）
  imgtest.mjs                              无头 Chrome 单图推理，保存 PNG + head 统计
  metrics.py / flatmetric.py               对比指标 / 平坦场对齐指标
  run-demo.sh                              一条命令：转换 + 渲染 + 指标 + 对比图
docs/
  format.md                                运行时要求的记录布局（与源文件一一对应）
  conventions.md                           行/列序等约定的实测过程与结论
  results.md                               测量数据与图片
  data/                                    扫描原始数据（120 种行排列等）
test-in/                                   输入（demo 图软链、平坦灰图探针）
test-out/                                  生成结果与对比图
```

## 快速开始

需要：macOS + Google Chrome（WebGPU）、Python 3（numpy, pillow）、Node 22。

```sh
./tools/run-demo.sh          # 转换 + 全图/人脸渲染 + 指标 + 对比图，产物在 test-out/
```

分步：

```sh
python3 tools/inspect_open_dlss5.py                        # 校验源文件（793 个张量哈希）
python3 tools/convert_open_dlss5.py --out models/nr-hf     # 转换（默认 bitperm54 + 自然 bias 序）
node tools/imgtest.mjs models/nr-hf test-out/demo-full.png w=2048 h=1152
python3 tools/metrics.py test-out/demo-full.png 0 0 2048 1152
```

`imgtest.mjs` 的额外参数：`x= y= w= h=`（裁剪）、`image=/scenes/xxx.png`（默认 demo 的 NR-off）、
`seed=`、`automask=1`、`tone= structure= skin= style=`、`probe=label1,label2`（读取中间张量统计）。

## 已知问题

1. 源文件只给权重，不给格式说明。FP8 矩阵在原始资源里的行序需要反推：清单里虽带原始记录的 sha256，
   但它无法用任何 fragment 排列复现（见 `docs/conventions.md`），所以约定是按图像指标实测得到的。
2. 当前最优 `bitperm54` 仍不是精确解：输出存在横向条纹纹理、整体偏暗（约 −0.2 显示单位）。
   用平坦灰图诊断，条纹来自 attention 路径（把 attention 输出投影置零即消失），不是偏置项。
3. 若要一劳永逸：拿 `nvngx_dlssnr.dll`（310.8.0.0）用 MLX-DLSS 的 `mlxdlss-weights all …` 解一份正确的
   逻辑张量，与本文件的张量逐元素比对，即可得到精确置换，并可用记录哈希验证其余布局。

## 说明

* 版权与来源见 `NOTICE.md`；本仓库代码按 MIT 使用（见 `LICENSE`）。
* 权重来自 `alpindale/open-dlss5-nr`，上传者标注 openmdw-1.1；据其清单提取自 NVIDIA `nvngx_dlssnr.dll`
310.8.0.0。本仓库不重新分发任何权重。
