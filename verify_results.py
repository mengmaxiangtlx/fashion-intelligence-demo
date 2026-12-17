"""对照随仓库提供的四张样例，核验批处理结果。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def stats(folder):
    data = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with Image.open(folder / "person-mask.png") as mask:
        if list(mask.size) != data["image_size_px"] or mask.mode != "L":
            raise ValueError("掩码的尺寸或模式与预期不符")
        histogram = mask.histogram()
        pixels = mask.width * mask.height
        white = histogram[255]
        if histogram[0] + white != pixels:
            raise ValueError("掩码包含非黑白像素")
        if white != data["segmentation_classes_px"].get("person", 0):
            raise ValueError("掩码与 JSON 的人物像素数不同")
        if round(100 * white / pixels, 2) != data["person_mask_percent"]:
            raise ValueError("人物覆盖率与掩码不一致")
    return {
        "输入": data["input"],
        "尺寸": data["image_size_px"],
        "阈值": data["score_threshold"],
        "框数": dict(Counter(d["class"] for d in data["detections"])),
        "人物像素": white,
        "覆盖率 (%)": data["person_mask_percent"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="demo.py 批处理的输出目录")
    args = parser.parse_args()
    failed = False
    for key in ("01-street", "02-formal", "03-harajuku", "04-sport"):
        try:
            ref = stats(ROOT / "results" / key)
            actual = stats(args.folder / key)
            diff = [f"{k} 实测 {v}，参考 {ref[k]}" for k, v in actual.items() if v != ref[k]]
            if diff:
                failed = True
                print(key, " | ".join(diff))
            else:
                print(key, "通过", actual["框数"], f'{actual["覆盖率 (%)"]:.2f}%')
        except (OSError, KeyError, ValueError, TypeError) as exc:
            failed = True
            print(key, "检查失败", exc)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
