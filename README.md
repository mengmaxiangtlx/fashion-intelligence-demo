# 织镜 · 时尚图像检测与解析工作台

将同一张时尚图像送入 TorchVision 的 Faster R-CNN 和 DeepLabV3，用检测框定位人物及部分配饰，用人物语义掩码展示穿着区域在整个人体前景中的位置。项目对应《时尚智能：理论、技术及应用》第 3 章的目标检测与服装解析示例。

Faster R-CNN 使用 `COCO_V1`，显示 person、backpack、handbag、tie、umbrella 和 suitcase。DeepLabV3 使用 `COCO_WITH_VOC_LABELS_V1`，示意图以绿色叠加 person 类。人物掩码包含可识别的皮肤、头发及穿着区域。上衣、裤子、裙子等单品的独立像素标注需要具备相应标签的服装解析模型。

## 本地演示

第一次使用请先按[安装与启动](#安装与启动)配置 Python 环境。工作台在本机运行，四张样例可直接查看。点击“重新解析”或上传新图时才会加载模型。仅需查看结果时，也可直接打开[四图总览](results/_overview.png)和[实测数据](results/metrics.csv)。

![原宿街拍的检测框、人物掩码及原图对比](studio-preview.png)

1. **输入图片**　点选示例查看论文的实测记录。点击“重新解析”会重新推理。也可上传、拖入或粘贴照片，图片只在本机内存中处理，不会改写论文日志。支持 JPEG、PNG、WebP 和 BMP，文件不超过 20 MB，至多 3200 万像素，长边超过 2048 像素时等比缩放。坐标和覆盖率以界面显示的处理尺寸为准。
2. **观察过程**　实时推理先显示检测框，再返回分割结果。点击“逐步演示”可按原图、目标检测、人物掩码、语义分割、叠加结果的顺序回放。也可以点击任一步骤、切换“对比原图”并拖动分隔线。人物掩码与绿色分割图展示同一次 DeepLabV3 推理的结果。
3. **复核论文**　选红色风衣，点击右侧“人物 01”，框内 300200 个像素中有 181521 个被判为人物，占 60.47%。再点一次取消聚焦。选坐姿正装，将检测阈值从 0.50 调到 0.80，人物框由三个减为一个，领带框仍然保留。阈值只筛选已返回的候选框，不会重新计算分割结果。
4. **保存结果**　“导出结果”保存当前步骤的完整 PNG，不含对比线。聚焦时仅绘制选中的框。切换到“人物掩码”可导出黑白图。“JSON”保存当前阈值下的全部预测、人物覆盖率、环境和分支用时。浏览器使用中文类别标签，绘图样式与命令行输出略有差异。

工作台通过 `studio.py` 调用 `demo.run`，模型在第一次实际推理时加载，随后复用。服务仅监听 IPv4 回环地址。示例和模型输出随包提供，Python 运行环境和权重不随源码包分发。预览图使用 Dick Thomas Johnson 的原宿街拍（CC BY 2.0），已缩放并添加预测，详见[图源表](examples/SOURCES.md)。

## 安装与启动

实测环境为 Windows 11、Intel Core i9-13900HX、Python 3.12.3、PyTorch 2.6.0+cpu、TorchVision 0.21.0+cpu 和 Pillow 13.0.0。推荐使用 64 位 Python 3.12。安装 Git 后在 PowerShell 中依次执行下列命令。若用 GitHub 的 Code → Download ZIP 下载，请先解压并进入包含 `studio.py` 的目录，跳过前两行。

```powershell
git clone https://github.com/mengmaxiangtlx/fashion-intelligence-demo.git
cd fashion-intelligence-demo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py --selftest
.\.venv\Scripts\python.exe studio.py --open
```

浏览器会打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。保留启动窗口，按 Ctrl+C 停止服务。以后可双击 `启动图像解析.cmd`。若端口被其他程序占用，在启动命令末尾加 `--port 8766`。命令行批处理请另开 PowerShell 窗口。

首次推理需要联网从 PyTorch 下载约 320 MB 的两套模型权重，之后可复用 Torch 缓存。离线自检只需安装依赖，检查类别表、人物索引、白名单和合成掩码的回贴位置与面积。实际推理还需要两套权重可用。

## 命令行复现

按顺序运行离线自检、四图批处理和单图演示。复现实验使用四个 CPU 计算线程。新输出写入 `results/local`，便于和仓库中的实测样本逐项对照。

```powershell
$env:OMP_NUM_THREADS = '4'
.\.venv\Scripts\python.exe demo.py --selftest
.\.venv\Scripts\python.exe demo.py examples --device cpu --output-dir results/local/batch
.\.venv\Scripts\python.exe verify_results.py results/local/batch
.\.venv\Scripts\python.exe demo.py examples/02-formal.jpg --device cpu --threshold 0.50 --output-dir results/local/single
```

`verify_results.py` 对照仓库内四份参考记录，检查图片尺寸、阈值、人物与配饰类别计数、掩码像素统计和覆盖率。不同设备上的浮点计算可能导致边缘像素变化。脚本会列出差异，不会修改结果，耗时不参与判断。

用自己的 JPG 或 PNG 路径替换示例输入。路径含空格时加双引号。省略 `--device` 会在 CUDA 可用时自动采用 CUDA，否则采用 CPU。阈值范围为 0 到 1，默认 0.50。同一输出目录内使用相同文件主名会更新对应结果。

## 输出

目录模式按文件名顺序读取当前层的 JPG、JPEG、PNG、BMP、WebP、TIF 和 TIFF 图片，两套模型各加载一次。同一批图片需要使用不同的文件主名。逐图结果位于 `输出目录/输入文件主名/`，保持校正 EXIF 方向后的输入尺寸。目录模式另在输出目录生成 [metrics.csv](results/metrics.csv) 与 [总览图](results/_overview.png)，总览图编号对应 CSV 行序。

| 文件 | 内容 |
| --- | --- |
| `detection.png` | 目标框、英文类别与检测置信分数 |
| `segmentation.png` | 半透明绿色人物语义掩码 |
| `overlay.png` | 先叠加人物掩码，再绘制检测框 |
| `person-mask.png` | 黑白人物掩码，白色为 person |
| `summary.json` | 坐标、分数、每类像素数、掩码覆盖率和两支路的处理时间 |

坐标采用左上角为原点的 `[左, 上, 右, 下]` 像素顺序。掩码覆盖率以整张图像的像素数为分母。CSV 的 `total_s` 是逐图两个分支计时之和，包含各自的预处理、推理和输出回传。图片读写、模型初始化、掩码回贴及绘制在计时区间之外。表 3 采用随包保存的单次批处理记录。四张图检测合计 5.182 秒，分割合计 6.064 秒，两支路合计 11.246 秒。重复运行时耗时会随设备和负载变化。

## 复核逐图分析与阈值对比

论文第 4.4 节按整数坐标同时计入左右、上下边界。用 Pillow 打开 `person-mask.png`，按 `(left, top, right + 1, bottom + 1)` 裁剪后，读取裁剪区域的 `histogram()[255]` 即可得到框内人物像素数。红色风衣样例的框内人物像素为 181521，框面积为 300200 像素，前者占 60.47%。

表 5 使用同一批 `summary.json` 的 `detections`，依次保留 `score` 大于或等于 0.50、0.60、0.75、0.80 和 0.90 的记录。按类别分别统计人物框和配饰框。阈值改变只影响检测框筛选，人物掩码由独立的分割模型生成。

在仓库根目录的 PowerShell 中复制以下命令，可直接用随附日志和二值掩码复核图 3 至图 6 的框内人物占比与表 5。无需加载模型。

```powershell
@'
import json
from collections import Counter
from pathlib import Path
from PIL import Image

boxes = []
for source in sorted(Path("examples").glob("*.jpg")):
    folder = Path("results") / source.stem
    data = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert data["score_threshold"] == 0.50
    boxes.extend(data["detections"])
    with Image.open(folder / "person-mask.png") as mask:
        total = mask.histogram()[255]
        for det in data["detections"]:
            if det["class"] == "person":
                x, y, r, b = det["box_xyxy"]
                crop = mask.crop((x, y, r + 1, b + 1))
                n = crop.histogram()[255]
                area = crop.width * crop.height
                print(source.stem, det["box_xyxy"], f"box: {n}/{area} = {n/area:.2%}",
                      f"share of all person pixels: {n/total:.2%}" if total else "empty mask")

print("threshold person tie handbag backpack accessories")
for t in (0.50, 0.60, 0.75, 0.80, 0.90):
    c = Counter(d["class"] for d in boxes if d["score"] >= t)
    print(f"{t:.2f}", c["person"], c["tie"], c["handbag"], c["backpack"],
          sum(c.values()) - c["person"])
'@ | .\.venv\Scripts\python.exe -
```

## 结果截图

| 正装样例的原图 | 检测与人物分割叠加图 |
| --- | --- |
| ![正装输入](examples/02-formal.jpg) | ![正装叠加结果](results/02-formal/overlay.png) |

另附 [红色风衣](results/01-street/overlay.png)、[原宿街拍](results/03-harajuku/overlay.png) 和 [运动走秀](results/04-sport/overlay.png) 的实测结果。样例为开放许可照片，作者、来源、许可及处理说明见 [图片来源](examples/SOURCES.md)。
