"""使用 Faster R-CNN 与 DeepLabV3 处理一张照片或一个图片目录。"""

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import URLError

import PIL
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)

DETECTION_WEIGHTS = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
SEGMENTATION_WEIGHTS = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
BOX_COLORS = {
    "person": "#18BAF0",
    "backpack": "#FFA94D",
    "handbag": "#FF82C2",
    "tie": "#FFD666",
    "umbrella": "#B4A4FF",
    "suitcase": "#F98B81",
}
MASK_COLOR = (30, 199, 147)
MASK_ALPHA = 96
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def probability(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("阈值应在 0 到 1 之间")
    return number


def render_boxes(image, detections):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    stroke = max(2, round(min(width, height) * 0.004))
    font = ImageFont.load_default(size=max(12, round(min(width, height) * 0.032)))
    for entry in reversed(detections):
        left, top, right, bottom = entry["box_xyxy"]
        label = f"{entry['class']} {entry['score']:.2f}"
        color = BOX_COLORS[entry["class"]]
        draw.rectangle((left, top, right, bottom), outline=color, width=stroke)
        _, _, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
        label_x = min(left, max(0, width - text_right - 8))
        label_y = min(max(0, top - text_bottom - 8), max(0, height - text_bottom - 8))
        draw.rectangle(
            (label_x, label_y, label_x + text_right + 8, label_y + text_bottom + 7),
            fill=color,
        )
        draw.text((label_x + 4, label_y + 2), label, font=font, fill="#102030")
    return result


def load_models(device):
    detector = fasterrcnn_resnet50_fpn(weights=DETECTION_WEIGHTS).eval().to(device)
    segmenter = deeplabv3_resnet50(weights=SEGMENTATION_WEIGHTS).eval().to(device)
    return detector, segmenter


def restore_mask(class_map, size):
    labels = class_map.resize(size, Image.Resampling.NEAREST)
    person_id = SEGMENTATION_WEIGHTS.meta["categories"].index("person")
    mask = labels.point([255 if i == person_id else 0 for i in range(256)])
    return mask, labels.histogram()


def selftest():
    detection = DETECTION_WEIGHTS.meta["categories"]
    segmentation = SEGMENTATION_WEIGHTS.meta["categories"]
    if len(detection) != 91 or len(segmentation) != 21:
        raise ValueError("权重类别表长度与预期不一致")
    if detection[1] != "person" or segmentation[15] != "person":
        raise ValueError("人物类别索引与预期不一致")
    if not BOX_COLORS.keys() <= set(detection):
        raise ValueError("检测白名单包含未知类别")
    probe = Image.new("L", (4, 3))
    probe.paste(15, (1, 0, 3, 2))
    mask, counts = restore_mask(probe, (40, 21))
    if mask.getbbox() != (10, 0, 30, 14) or counts[15] != 280 or mask.histogram()[255] != 280:
        raise ValueError("掩码回贴位置或面积有误")
    print("离线自检通过：类别表、人物索引、白名单及掩码回贴位置与面积均符合预期。")


def run(image, device, threshold, models=None, on_detection=None):
    detector, segmenter = models if models is not None else load_models(device)
    detection_names = DETECTION_WEIGHTS.meta["categories"]
    segmentation_names = SEGMENTATION_WEIGHTS.meta["categories"]

    started = perf_counter()
    with torch.inference_mode():
        prediction = detector([DETECTION_WEIGHTS.transforms()(image).to(device)])[0]
        scores = prediction["scores"].cpu().tolist()
        labels = prediction["labels"].cpu().tolist()
        boxes = prediction["boxes"].cpu().tolist()
        detection_seconds = perf_counter() - started

    width, height = image.size
    retained = []
    for score, label_id, box in zip(scores, labels, boxes):
        label = detection_names[label_id]
        if label in BOX_COLORS and score >= threshold:
            left, top, right, bottom = box
            retained.append({
                "class": label,
                "score": round(score, 6),
                "box_xyxy": [
                    max(0, math.floor(left)),
                    max(0, math.floor(top)),
                    min(width - 1, math.ceil(right)),
                    min(height - 1, math.ceil(bottom)),
                ],
            })

    if on_detection:
        on_detection(retained, round(detection_seconds, 3))
    with torch.inference_mode():
        started = perf_counter()
        seg_input = SEGMENTATION_WEIGHTS.transforms()(image).unsqueeze(0).to(device)
        class_map = segmenter(seg_input)["out"][0].argmax(0).byte().cpu().numpy()
        segmentation_seconds = perf_counter() - started

    person_mask, counts = restore_mask(Image.fromarray(class_map), image.size)
    person_id = segmentation_names.index("person")
    opacity = person_mask.point([0] * 255 + [MASK_ALPHA])
    layer = Image.new("RGB", image.size, MASK_COLOR)
    segmented = Image.composite(layer, image, opacity)
    summary = {
        "image_size_px": [width, height],
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "threads": torch.get_num_threads(),
            "detection_weights": str(DETECTION_WEIGHTS),
            "segmentation_weights": str(SEGMENTATION_WEIGHTS),
        },
        "score_threshold": threshold,
        "detections": retained,
        "person_mask_percent": round(100 * counts[person_id] / (width * height), 2),
        "segmentation_classes_px": {
            label: counts[index]
            for index, label in enumerate(segmentation_names)
            if counts[index] > 0
        },
        "seconds": {
            "detection": round(detection_seconds, 3),
            "segmentation": round(segmentation_seconds, 3),
        },
    }
    return render_boxes(image, retained), segmented, render_boxes(segmented, retained), person_mask, summary


def input_files(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"输入路径不存在：{path}")
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"目录中没有支持的图片：{path}")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("目录中存在同主名图片，请先区分文件名以免覆盖结果")
    return files


def save_result(destination, filename, result):
    box_view, mask_view, combined_view, binary_mask, summary = result
    destination.mkdir(parents=True, exist_ok=True)
    box_view.save(destination / "detection.png")
    mask_view.save(destination / "segmentation.png")
    combined_view.save(destination / "overlay.png")
    binary_mask.save(destination / "person-mask.png")
    (destination / "summary.json").write_text(
        json.dumps({"input": filename, **summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    people = sum(item["class"] == "person" for item in summary["detections"])
    seconds = summary["seconds"]
    return {
        "input": filename,
        "person_boxes": people,
        "accessory_boxes": len(summary["detections"]) - people,
        "person_mask_percent": summary["person_mask_percent"],
        "detection_s": seconds["detection"],
        "segmentation_s": seconds["segmentation"],
        "total_s": round(sum(seconds.values()), 3),
    }


def save_batch(directory, rows):
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    columns = math.ceil(math.sqrt(len(rows)))
    side = min(600, max(96, 4800 // columns))
    height = side + 40
    overview = Image.new("RGB", (columns * side, math.ceil(len(rows) / columns) * height), "#F3F5F2")
    draw = ImageDraw.Draw(overview)
    for index, row in enumerate(rows):
        x = index % columns * side
        y = index // columns * height
        with Image.open(directory / Path(row["input"]).stem / "overlay.png") as overlay:
            tile = ImageOps.contain(overlay, (side - 12, side - 12), Image.Resampling.LANCZOS)
        overview.paste(tile, (x + (side - tile.width) // 2, y + (side - tile.height) // 2))
        label = f"{index + 1}   person {row['person_boxes']}   accessories {row['accessory_boxes']}   mask {row['person_mask_percent']:.2f}%"
        draw.text((x + side // 2, y + side + 10), label, anchor="mm",
                  font=ImageFont.load_default(size=min(20, side // 25)), fill="#17352F")
    overview.save(directory / "_overview.png")


def process(args, device):
    files = input_files(args.image)
    batch = args.image.is_dir()
    if batch and args.image.resolve() == args.output_dir.resolve():
        raise ValueError("批量处理的输出目录应与输入目录分开")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    models = None
    # Finish inference and encoding for the entire batch before publishing files.
    with TemporaryDirectory(dir=args.output_dir) as temp:
        staging = Path(temp)
        for path in files:
            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (OSError, ValueError) as error:
                raise ValueError(f"无法读取图片 {path}：{error}") from error
            if models is None:
                try:
                    models = load_models(device)
                except (OSError, RuntimeError, URLError, EOFError) as error:
                    raise RuntimeError(f"权重加载失败，请检查网络和 Torch 缓存：{error}") from error
            result = run(image, device, args.threshold, models)
            rows.append(save_result(staging / path.stem, path.name, result))
        if batch:
            save_batch(staging, rows)
        for source in sorted(staging.rglob("*")):
            if source.is_file():
                target = args.output_dir / source.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
    for path in files:
        print(args.output_dir / path.stem / "overlay.png")
    if batch:
        print(args.output_dir / "metrics.csv")
        print(args.output_dir / "_overview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="图片或图片目录")
    parser.add_argument("--selftest", action="store_true", help="离线检查类别表与掩码处理")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--threshold", type=probability, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        if args.selftest:
            selftest()
            return
        if args.image is None:
            parser.error("请输入图片或目录路径")
        device_name = args.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda" and not torch.cuda.is_available():
            parser.error("当前环境无法使用 CUDA，请选择 CPU")
        process(args, torch.device(device_name))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(f"处理失败：{error}")


if __name__ == "__main__":
    main()
