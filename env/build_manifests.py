#!/usr/bin/env python3
"""阶段一第 ⑤ 步：MVTec AD + VisA 清单生成器。

在实例 work 目录里跑（当前目录就是 work）：
    python3 build_manifests.py

输出（都在 data/ 下）：
    mvtec_train.jsonl   MVTec AD 训练集（只有正常图）
    mvtec_test.jsonl    MVTec AD 测试集（正常 + 异常）
    visa_train.jsonl    VisA 1cls 全量训练（只有正常图）
    visa_train_2shot.jsonl / visa_train_16shot.jsonl / visa_train_64shot.jsonl
                        VisA 1cls 训练每类抽 2/16/64 张正常图（种子 42）
    visa_train_2cls_fewshot.jsonl   VisA 2cls_fewshot 训练（正常 + 异常）
    visa_train_2cls_highshot.jsonl  VisA 2cls_highshot 训练（正常 + 异常）
    visa_test.jsonl     VisA 1cls 测试（正常 + 异常）

jsonl 每行 4 个字段（两套数据一致）：
    image_path   相对路径，如 data/bottle/train/good/000.png
                 或 data/visa/candle/Data/Images/Normal/0836.JPG
    label        0 正常 / 1 异常
    class_name   类别名，如 bottle / candle
    mask_path    相对路径或 null；正常图为 null，
                 MVTec 测试异常图的 mask 在 ground_truth/<缺陷类型>/ 下，
                 文件名为图片名 + _mask（如 000.png -> 000_mask.png），无则试同名文件；
                 VisA 异常图的 mask 在 Data/Masks/Anomaly/ 下，与图片同名换 .png

校验：MVTec 测试集总数必须等于 --expected-test-total（默认 1725，官方数），
不对就报错退出，不写文件；VisA 每个官方划分文件必须共 10821 行（官方总数），
不对同样报错。缺失的图片文件会跳过该行并警告；缺失的 mask 只警告、mask_path 置 null。
"""
import argparse
import csv
import json
import os
import random
import sys

CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

VISA_CLASSES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4",
    "pipe_fryum",
]

EXPECTED_TEST_TOTAL = 1725
EXPECTED_VISA_TOTAL = 10821
FEWSHOT_SEED = 42
FEWSHOT_SHOTS = (2, 16, 64)


def list_pngs(d):
    """返回目录 d 下的 .png 文件名（已排序）；目录不存在返回空列表。"""
    if not os.path.isdir(d):
        return []
    return sorted(
        f for f in os.listdir(d)
        if f.lower().endswith(".png") and os.path.isfile(os.path.join(d, f))
    )


def build_mvtec_manifests(data_root, classes):
    """扫描 MVTec AD，返回 (train_rows, test_rows, stats, missing_masks)。

    stats: {类别: (训练数, 测试数)}；missing_masks: 找不到 ground_truth 的 mask 路径列表。
    """
    train_rows, test_rows = [], []
    stats = {}
    missing_masks = []

    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        if not os.path.isdir(cls_dir):
            raise SystemExit(
                f"错误：找不到类别目录 {cls_dir}，请确认 MVTec AD 已解压到 {data_root}/ 下"
            )
        n_train = n_test = 0

        # 训练集：只有 train/good（MVTec AD 训练集本应只有正常图）
        train_good = os.path.join(cls_dir, "train", "good")
        if not os.path.isdir(train_good):
            raise SystemExit(f"错误：找不到训练目录 {train_good}")
        for fn in list_pngs(train_good):
            train_rows.append({
                "image_path": os.path.join(data_root, cls, "train", "good", fn),
                "label": 0,
                "class_name": cls,
                "mask_path": None,
            })
            n_train += 1
        # train 下如果出现 good 以外的子目录，报出来
        train_dir = os.path.join(cls_dir, "train")
        for sub in sorted(os.listdir(train_dir)):
            if sub != "good" and os.path.isdir(os.path.join(train_dir, sub)):
                print(f"警告：{cls}/train 下有非 good 子目录 {sub}，已跳过")

        # 测试集：test/good 正常；test/<缺陷类型> 异常
        test_dir = os.path.join(cls_dir, "test")
        if not os.path.isdir(test_dir):
            raise SystemExit(f"错误：找不到测试目录 {test_dir}")
        for sub in sorted(os.listdir(test_dir)):
            sub_dir = os.path.join(test_dir, sub)
            if not os.path.isdir(sub_dir):
                continue
            if sub == "good":
                for fn in list_pngs(sub_dir):
                    test_rows.append({
                        "image_path": os.path.join(data_root, cls, "test", "good", fn),
                        "label": 0,
                        "class_name": cls,
                        "mask_path": None,
                    })
                    n_test += 1
            else:
                for fn in list_pngs(sub_dir):
                    # MVTec AD 的 mask 文件名一般是图片名 + _mask（如 000.png -> 000_mask.png），
                    # 先找 _mask.png，找不到再试同名文件，两种都兼容
                    stem, ext = os.path.splitext(fn)
                    mask_rel_out = None
                    for cand in (stem + "_mask" + ext, fn):
                        p = os.path.join(data_root, cls, "ground_truth", sub, cand)
                        if os.path.isfile(p):
                            mask_rel_out = p
                            break
                    if mask_rel_out is None:
                        missing_masks.append(
                            os.path.join(data_root, cls, "ground_truth", sub, fn)
                        )
                    test_rows.append({
                        "image_path": os.path.join(data_root, cls, "test", sub, fn),
                        "label": 1,
                        "class_name": cls,
                        "mask_path": mask_rel_out,
                    })
                    n_test += 1

        stats[cls] = (n_train, n_test)

    return train_rows, test_rows, stats, missing_masks


def _visa_row(visa_root, r):
    """把 split_csv 的一行转成清单行。

    返回 (row, missing_image, missing_mask_path)：
    row 是 4 字段清单行；missing_image 为 True 表示图片文件不存在；
    missing_mask_path 非空表示 mask 文件不存在（此时 row 的 mask_path 已置 null）。
    """
    cls = r["object"].strip()
    img_rel = r["image"].strip()
    label_txt = r["label"].strip()
    mask_rel = (r.get("mask") or "").strip()
    label = 0 if label_txt == "normal" else 1
    image_path = os.path.join(visa_root, img_rel)
    mask_path = os.path.join(visa_root, mask_rel) if mask_rel else None
    missing_image = not os.path.isfile(image_path)
    missing_mask_path = (
        mask_path if (mask_path and not os.path.isfile(mask_path)) else None
    )
    row = {
        "image_path": image_path,
        "label": label,
        "class_name": cls,
        "mask_path": None if missing_mask_path else mask_path,
    }
    return row, missing_image, missing_mask_path


def read_visa_split(path, visa_root):
    """读一个 VisA 官方划分文件，返回 (train_rows, test_rows, stats,
    missing_images, missing_masks, n_rows)。

    stats: {类别: (训练数, 测试数)}；missing_images: 图片文件不存在的路径列表
    （该行已跳过）；missing_masks: mask 文件不存在的路径列表（行保留，mask 置 null）。
    """
    train_rows, test_rows = [], []
    stats = {}
    missing_images, missing_masks = [], []
    n_rows = 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            n_rows += 1
            split = (r.get("split") or "").strip()
            if split not in ("train", "test"):
                print(f"警告：{path} 有未知 split 值 {split!r}，已跳过该行")
                continue
            row, miss_img, miss_mask_path = _visa_row(visa_root, r)
            if miss_img:
                missing_images.append(row["image_path"])
                continue
            if miss_mask_path:
                missing_masks.append(miss_mask_path)
            (train_rows if split == "train" else test_rows).append(row)
            cls = row["class_name"]
            a, b = stats.get(cls, (0, 0))
            stats[cls] = (a + 1, b) if split == "train" else (a, b + 1)
    return train_rows, test_rows, stats, missing_images, missing_masks, n_rows


def fewshot_sample(train_rows, shots, seed=FEWSHOT_SEED):
    """每类从训练正常图中抽 shots 张（种子固定，可复现）；不够就全取并警告。"""
    by_cls = {}
    for r in train_rows:
        if r["label"] == 0:
            by_cls.setdefault(r["class_name"], []).append(r)
    rng = random.Random(seed)
    out = []
    for cls in sorted(by_cls):
        pool = sorted(by_cls[cls], key=lambda r: r["image_path"])
        if len(pool) < shots:
            print(f"警告：{cls} 训练正常图只有 {len(pool)} 张，不够 {shots}-shot，全取")
            out.extend(pool)
        else:
            out.extend(rng.sample(pool, shots))
    out.sort(key=lambda r: (r["class_name"], r["image_path"]))
    return out


def build_visa_manifests(visa_root):
    """读 data/visa/split_csv 下的三个官方划分，返回 (outputs, report)。

    outputs: {输出文件名: rows}：
        visa_train.jsonl            1cls 全量训练（只有正常图）
        visa_train_2shot.jsonl 等    1cls 训练每类抽 2/16/64 张正常图
        visa_train_2cls_fewshot.jsonl  2cls_fewshot 训练（正常 + 异常）
        visa_train_2cls_highshot.jsonl 2cls_highshot 训练（正常 + 异常）
        visa_test.jsonl             1cls 测试（正常 + 异常）
    report: 打印用的统计文本行列表。
    """
    split_dir = os.path.join(visa_root, "split_csv")
    splits = {}
    for name in ("1cls", "2cls_fewshot", "2cls_highshot"):
        path = os.path.join(split_dir, name + ".csv")
        if not os.path.isfile(path):
            raise SystemExit(f"错误：找不到官方划分文件 {path}")
        train_rows, test_rows, stats, miss_img, miss_mask, n_rows = read_visa_split(
            path, visa_root
        )
        if n_rows != EXPECTED_VISA_TOTAL:
            raise SystemExit(
                f"错误：{path} 共 {n_rows} 行，与 VisA 官方总数 {EXPECTED_VISA_TOTAL} 不符"
            )
        splits[name] = {
            "train": train_rows,
            "test": test_rows,
            "stats": stats,
            "missing_images": miss_img,
            "missing_masks": miss_mask,
        }

    def count(rows):
        n0 = sum(1 for r in rows if r["label"] == 0)
        return n0, len(rows) - n0

    train_1cls = splits["1cls"]["train"]
    test_1cls = splits["1cls"]["test"]
    train_few = splits["2cls_fewshot"]["train"]
    train_high = splits["2cls_highshot"]["train"]

    outputs = {"visa_train.jsonl": train_1cls, "visa_test.jsonl": test_1cls}
    for shots in FEWSHOT_SHOTS:
        outputs[f"visa_train_{shots}shot.jsonl"] = fewshot_sample(train_1cls, shots)
    outputs["visa_train_2cls_fewshot.jsonl"] = train_few
    outputs["visa_train_2cls_highshot.jsonl"] = train_high

    report = []
    report.append("VisA 官方划分（每文件 10821 行）：")
    for name in ("1cls", "2cls_fewshot", "2cls_highshot"):
        tr_n0, tr_n1 = count(splits[name]["train"])
        te_n0, te_n1 = count(splits[name]["test"])
        report.append(
            f"  {name:<14} 训练 {len(splits[name]['train']):>5}"
            f"（正常 {tr_n0} / 异常 {tr_n1}）"
            f"  测试 {len(splits[name]['test']):>5}"
            f"（正常 {te_n0} / 异常 {te_n1}）"
        )
    # 三个文件的测试集是否同一批图
    s1 = {r["image_path"] for r in test_1cls}
    for name in ("2cls_fewshot", "2cls_highshot"):
        s = {r["image_path"] for r in splits[name]["test"]}
        same = "相同" if s == s1 else f"不同（与 1cls 重合 {len(s & s1)} 张）"
        report.append(f"  {name} 测试集与 1cls 测试集：{same}")
    # 每类表（1cls）
    report.append(f"{'class':<12} {'train':>6} {'test':>6}")
    for cls in VISA_CLASSES:
        n_train, n_test = splits["1cls"]["stats"].get(cls, (0, 0))
        report.append(f"{cls:<12} {n_train:>6} {n_test:>6}")
    report.append(f"{'TOTAL':<12} {len(train_1cls):>6} {len(test_1cls):>6}")
    for name in ("1cls", "2cls_fewshot", "2cls_highshot"):
        miss_img = splits[name]["missing_images"]
        miss_mask = splits[name]["missing_masks"]
        if miss_img:
            report.append(f"警告：{name} 有 {len(miss_img)} 张图片文件不存在，已跳过：")
            for m in miss_img[:10]:
                report.append(f"  缺失：{m}")
            if len(miss_img) > 10:
                report.append(f"  ……其余 {len(miss_img) - 10} 条略")
        if miss_mask:
            report.append(
                f"警告：{name} 有 {len(miss_mask)} 张异常图找不到 mask"
                "（已把 mask_path 置为 null）："
            )
            for m in miss_mask[:10]:
                report.append(f"  缺失：{m}")
            if len(miss_mask) > 10:
                report.append(f"  ……其余 {len(miss_mask) - 10} 条略")
    return outputs, report


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="生成 MVTec AD + VisA 训练/测试清单（jsonl）")
    ap.add_argument("--data-root", default="data",
                    help="数据根目录，默认 data（实例 work 下的相对路径）")
    ap.add_argument("--classes", default=",".join(CLASSES),
                    help="MVTec 类别列表，逗号分隔，默认 15 类全量")
    ap.add_argument("--expected-test-total", type=int, default=EXPECTED_TEST_TOTAL,
                    help="MVTec 测试集总数校验值，默认 1725；迷你测试时可改小")
    ap.add_argument("--visa-root", default=os.path.join("data", "visa"),
                    help="VisA 解压目录，默认 data/visa")
    ap.add_argument("--skip-visa", action="store_true",
                    help="只生成 MVTec 清单，跳过 VisA")
    args = ap.parse_args()
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]

    train_rows, test_rows, stats, missing_masks = build_mvtec_manifests(
        args.data_root, classes
    )

    # 打印每类数量和总数
    print(f"{'class':<12} {'train':>6} {'test':>6}")
    for cls in classes:
        n_train, n_test = stats[cls]
        print(f"{cls:<12} {n_train:>6} {n_test:>6}")
    print(f"{'TOTAL':<12} {len(train_rows):>6} {len(test_rows):>6}")

    if missing_masks:
        print(f"警告：{len(missing_masks)} 张测试异常图找不到 ground_truth mask（已把 mask_path 置为 null）：")
        for m in missing_masks[:10]:
            print(f"  缺失：{m}")
        if len(missing_masks) > 10:
            print(f"  ……其余 {len(missing_masks) - 10} 条略")

    # 总数校验：不对就报错退出，不写文件
    if len(test_rows) != args.expected_test_total:
        print(
            f"错误：测试集总数 {len(test_rows)}，与预期 {args.expected_test_total} 不符，拒绝写文件",
            file=sys.stderr,
        )
        sys.exit(1)

    train_rows.sort(key=lambda r: (r["class_name"], r["image_path"]))
    test_rows.sort(key=lambda r: (r["class_name"], r["image_path"]))
    train_path = os.path.join(args.data_root, "mvtec_train.jsonl")
    test_path = os.path.join(args.data_root, "mvtec_test.jsonl")
    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)
    print(f"已写 {train_path}（{len(train_rows)} 行）")
    print(f"已写 {test_path}（{len(test_rows)} 行）")

    if not args.skip_visa:
        outputs, report = build_visa_manifests(args.visa_root)
        for line in report:
            print(line)
        for name in sorted(outputs):
            rows = outputs[name]
            rows.sort(key=lambda r: (r["class_name"], r["image_path"]))
            p = os.path.join(args.data_root, name)
            write_jsonl(p, rows)
            print(f"已写 {p}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
