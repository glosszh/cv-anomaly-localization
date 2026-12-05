# 数据说明（阶段一交付，2026-12-05）

> 给小组看的：说人话版。术语第一次出现都配了一句大白话。
> 零样本口径 2：用 VisA 训练模型，用 MVTec AD 测试模型（测试的类别模型训练时没见过，
> 所以叫“零样本”——不是完全不训练，是测没见过的类别）。

## 1. 数据集一览

| 数据集 | 类别数 | 总张数 | 用途 |
|---|---|---|---|
| MVTec AD | 15 类 | 训练 3629 + 测试 1725 | 主实验：测试集（模型没见过的类别） |
| VisA | 12 类 | 10821（正常 9621 / 有毛病 1200） | 训练集（模型学习的材料） |
| MVTec AD 2 | 8 个高难度场景 | 8004 张高清图 | 跨域验证用，**还没下**（盘不够，跨域时再下） |

MVTec AD 的 15 类：bottle、cable、capsule、carpet、grid、hazelnut、leather、metal_nut、
pill、screw、tile、toothbrush、transistor、wood、zipper。

VisA 的 12 类：candle、capsules、cashew、chewinggum、fryum、macaroni1、macaroni2、
pcb1、pcb2、pcb3、pcb4、pipe_fryum。

## 2. 目录结构（实例 work/ 下的 data/）

```
data/
├── bottle/ ...（MVTec 15 类，每类都是下面这个样子）
│   ├── train/good/            训练图，全是正常图
│   ├── test/good/             测试正常图
│   ├── test/<缺陷类型>/        测试异常图，按缺陷类型分文件夹
│   └── ground_truth/<缺陷类型>/  缺陷位置图（mask，白的地方就是毛病在哪）
├── ...（其余 14 类同上）
├── visa/                      VisA 12 类
│   ├── candle/ ...（每类：Data/Images/Normal、Data/Images/Anomaly、Data/Masks/Anomaly）
│   ├── ...（其余 11 类同上）
│   ├── split_csv/             官方划分：1cls.csv、2cls_fewshot.csv、2cls_highshot.csv
│   └── image_anno.csv（每类文件夹里各一份，图片+标签+mask 对照表）
├── mvtec_train.jsonl / mvtec_test.jsonl
├── visa_train.jsonl / visa_test.jsonl
├── visa_train_2shot.jsonl / visa_train_16shot.jsonl / visa_train_64shot.jsonl
├── visa_train_2cls_fewshot.jsonl / visa_train_2cls_highshot.jsonl
└── VisA_20220922.tar（VisA 原包，1.8G，已解压，留着备用）
```

## 3. 清单文件（jsonl，每行一个样本，4 个字段）

- `image_path`：图片相对路径，如 `data/bottle/train/good/000.png`
- `label`：0 正常 / 1 有毛病
- `class_name`：类别名，如 bottle、candle
- `mask_path`：缺陷位置图路径，只有异常图有值，正常图是 null

| 清单 | 行数 | 说明 |
|---|---|---|
| mvtec_train.jsonl | 3629 | MVTec 训练，全是正常图 |
| mvtec_test.jsonl | 1725 | MVTec 测试：467 正常 / 1258 异常 |
| visa_train.jsonl | 8659 | VisA 1cls 全量训练，全是正常图 |
| visa_test.jsonl | 2162 | VisA 1cls 测试：962 正常 / 1200 异常 |
| visa_train_2shot.jsonl | 24 | 每类抽 2 张正常图（种子 42，可复现） |
| visa_train_16shot.jsonl | 192 | 每类抽 16 张正常图 |
| visa_train_64shot.jsonl | 768 | 每类抽 64 张正常图 |
| visa_train_2cls_fewshot.jsonl | 2164 | 2cls_fewshot 训练：1924 正常 / 240 异常 |
| visa_train_2cls_highshot.jsonl | 6493 | 2cls_highshot 训练：5773 正常 / 720 异常 |

VisA 1cls 每类训练/测试数：candle 900/200、capsules 542/160、cashew 450/150、
chewinggum 453/150、fryum 450/150、macaroni1 900/200、macaroni2 900/200、
pcb1 904/200、pcb2 901/200、pcb3 905/201、pcb4 904/201、pipe_fryum 450/150。

## 4. 加载器（data_loader.py）

读清单、读图、读缺陷位置图，一行命令抽查：

```
python3 data_loader.py data/mvtec_test.jsonl --num-samples 3
python3 data_loader.py data/visa_test.jsonl --num-samples 3
```

图片不做缩放，保持原始尺寸；不同类别图片尺寸可能不一样，所以默认一次只读 1 张。

## 5. 注意点（都是实测踩出来的）

- **VisA 的缺陷位置图存的是 0/1，MVTec 存的是 0/255。**加载器用“大于 0 就是毛病”
  来判断，两种都认。之前用大于 127 判，VisA 的毛病全被当成背景吞掉了，已修好。
- **2cls 训练集正常:异常是 8:1，不是 1:1。**原来以为是 1:1，实测官方划分就是
  8:1（1924:240、5773:720），以官方划分为准；阶段二如果要 1:1 再单独采样。
- **2cls 的测试集和 1cls 不是同一批图**（重合 1711/871 张）。现在只写了 1cls 的测试
  清单；阶段二如果按 2cls 口径评测，再补两个测试清单。
- VisA 图片是 .JPG，MVTec 是 .png，加载器两种都读。

## 6. 验收结果（2026-12-05 19:26–19:28 实测）

- MVTec 测试集全量跑通：1725 张，每张图都打开、每张 mask 尺寸都对得上。
- VisA 测试集全量跑通：2162 张，同上。
- 抽查：VisA 异常图 mask 非零像素 1425/3232/3225；MVTec 88192/76641/125835。

## 7. 环境与镜像

- 环境：MindSpore 2.7.1 + MindNLP 0.4.1（打过两处补丁，见 setup_cv_env.sh），
  Ascend 910B，CLIP 冒烟通过（image_embeds (1,768)、text_embeds (2,768)）。
- 镜像：cv-stage1-env v1（SWR 组织 glosszh-cv，8.88GB，2026-12-04 存）；
  v2（带数据集和管线）2026-12-05 另存。
- 管线代码：build_manifests.py（生成清单）、data_loader.py（加载器）。
- D5 描述库：d5-descriptions-v1.json，351 条（缺陷 261 + 正常 90），15 类，
  73 个（类别,缺陷类型）组合全覆盖；放共享仓库 `data/descriptions/`。
