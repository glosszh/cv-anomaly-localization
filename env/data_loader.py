#!/usr/bin/env python3
"""阶段一第 ⑤ 步：MindSpore 数据加载器（读 build_manifests.py 生成的 jsonl）。

用法（在实例 work 目录里）：
    from data_loader import create_dataset
    ds = create_dataset("data/mvtec_test.jsonl", batch_size=1, shuffle=False)
    for image, mask, label, class_name in ds.create_tuple_iterator():
        ...

每条样本 4 列：
    image      numpy uint8，形状 (H, W, 3)，PIL 读图转 RGB，保持原始尺寸，不做 resize
    mask       numpy uint8，形状 (H, W)，取 0/1；有 ground_truth 就读，无则全零
    label      numpy int32，0 正常 / 1 异常
    class_name str，如 "bottle"

注意：
- 图片不做 resize（518 输入和位置编码插值是阶段二模型的事）。
- 不同类别图片尺寸可能不同，batch_size > 1 时要求尺寸一致，默认 batch_size=1 不拼 batch。
- 抽查不用 MindSpore 也能跑：python3 data_loader.py data/mvtec_test.jsonl --num-samples 3
"""
import argparse
import json

import numpy as np
from PIL import Image

try:
    import mindspore.dataset as ms_ds
except ImportError:  # 本地没有 MindSpore 时，只用 PIL 的抽查部分也能跑
    ms_ds = None


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_image(path):
    """PIL 读图转 RGB 成 numpy (H, W, 3) uint8，不做 resize。"""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def load_mask(path, shape):
    """读 ground_truth mask 转 0/1；path 为 None 时返回同尺寸全零 mask。

    shape 是对应图片的形状 (H, W, 3)，mask 尺寸必须与图片一致，否则报错。
    """
    h, w = shape[0], shape[1]
    if path is None:
        return np.zeros((h, w), dtype=np.uint8)
    with Image.open(path) as img:
        m = np.array(img.convert("L"))
    if m.shape != (h, w):
        raise ValueError(f"mask 尺寸 {m.shape} 与图片 {(h, w)} 不一致：{path}")
    # 阈值用 >0 而不用 >127：MVTec 的 mask 是 0/255，VisA 的 mask 是 0/1，
    # 两种都是“非零即缺陷”，>127 会把 VisA 的 1 值缺陷全吞掉
    return (m > 0).astype(np.uint8)


class ManifestDataset:
    """随机访问式数据集：按行号取样本，供 GeneratorDataset 用。"""

    def __init__(self, manifest_path):
        self.rows = read_jsonl(manifest_path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        image = load_image(r["image_path"])
        mask = load_mask(r["mask_path"], image.shape)
        return image, mask, np.int32(r["label"]), r["class_name"]


def create_dataset(manifest_path, batch_size=1, shuffle=False, num_parallel_workers=1):
    """建 MindSpore GeneratorDataset。batch_size=1 时不拼 batch（尺寸可能不一）。"""
    if ms_ds is None:
        raise ImportError("本机没有安装 mindspore，请到实例上跑 create_dataset()")
    dataset = ms_ds.GeneratorDataset(
        source=ManifestDataset(manifest_path),
        column_names=["image", "mask", "label", "class_name"],
        shuffle=shuffle,
        num_parallel_workers=num_parallel_workers,
    )
    if batch_size > 1:
        dataset = dataset.batch(batch_size)
    return dataset


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="抽查 jsonl 清单前 N 条（读图、读 mask、打印形状）")
    ap.add_argument("manifest", help="jsonl 清单路径，如 data/mvtec_test.jsonl")
    ap.add_argument("--num-samples", type=int, default=3)
    args = ap.parse_args()

    rows = read_jsonl(args.manifest)
    n = min(args.num_samples, len(rows))
    print(f"{args.manifest}：共 {len(rows)} 行，抽查前 {n} 条")
    for r in rows[:n]:
        image = load_image(r["image_path"])
        mask = load_mask(r["mask_path"], image.shape)
        print(
            f"  {r['image_path']}  image={image.shape} {image.dtype}"
            f"  mask={mask.shape} {mask.dtype} mask>0={(mask > 0).sum()}"
            f"  label={r['label']}  class={r['class_name']}"
        )
