# 五类手势检测（YOLOv8n → Orange Pi AI Pro 8T）

PC 上训练 YOLOv8n，导出静态 ONNX，在 **Orange Pi AI Pro 8T（昇腾 310B4）** 上用 ATC 转成 OM，
再接 USB 摄像头做实时推理。同一份 ONNX 也能在 **RK3588（瑞芯微）** 上走 RKNN 那条路。

类别顺序固定：`five`、`four`、`one`、`three`、`two`。

---

## 一分钟看懂

```bash
# 1) PC：训练 + 导出静态 ONNX
conda activate yolo
python train_and_export.py
python verify_onnx_cpu.py --image <一张验证图片>

# 2) 板端（昇腾）：转 OM + 起服务
bash atc_convert.sh none weights/gesture_yolov8n.onnx images
python3 gesture_infer.py
```

> **板上不要装新的包。** Orange Pi AI Pro 8T 是**只读系统环境**，
> 传上去的压缩包里已经带齐了要用的文件；`pip` / `conda` / `apt` / 新建虚拟环境都不要做。

---

## 两条硬件路线

| 板子 | NPU | 转换工具 | 用哪个脚本 | 文档 |
|---|---|---|---|---|
| **Orange Pi AI Pro 8T** | 昇腾 310B4 | `atc`（ATC） | `atc_convert.sh` + `aipp.cfg` / `aipp_rgb.cfg` | [`mobaxtem_orange_pi.md`](./mobaxtem_orange_pi.md) |
| **RK3588**（瑞芯微） | RKNN | `rknn-toolkit2` | ⚠️ **昇腾那几个脚本在 RK3588 上不要执行**，用导出的 `weights/gesture_yolov8n.onnx` | [`mobaxtem_rk3588.md`](./mobaxtem_rk3588.md) |

两条路线共用**同一个 ONNX**、**同一个输入输出契约**：

| 项 | 值 |
|---|---|
| 输入节点名 | `images` |
| 输入形状 | `[1, 3, 640, 640]` |
| 输出节点名 | `output0` |
| 输出形状 | `[1, 9, 8400]` |

**ONNX 的输入输出名与形状在两条路线上是硬约定**——改了就对不上，调试时先核这两项。

---

## 目录结构

```
train_and_export.py     PC 侧：训练 YOLOv8n 并导出静态 ONNX
verify_onnx_cpu.py      PC 侧：ONNX 纯 CPU 推理校验（先在这里过一遍再上板）
prepare_dataset.py      数据集准备
test_logic.py           逻辑自测
atc_convert.sh          昇腾侧：ONNX → OM（.om）转换
raise_mem_and_atc.sh    昇腾侧：ATC 内存吃紧时的变体
aipp.cfg / aipp_rgb.cfg 昇腾 AIPP 预处理配置（RGB / 非 RGB 两版）
gesture_infer.py        板端推理：USB 摄像头 → 手势分类
data.yaml               数据集配置（类别顺序在这里）
yolov8n.pt              预训练权重（COCO，Ultralytics 发布）
weights/                导出的 ONNX / 转换产物
runs/                   训练与转换的运行产物
mobaxtem_orange_pi.md   传包到 Orange Pi AI Pro 8T 的完整步骤
mobaxtem_rk3588.md      传包到 RK3588 的完整步骤
GitHub上传.md           本仓库的打包与上传说明
```

---

## 数据集

**数据集不在本仓库里。** 克隆 [Hand-Gesture-YOLOv8](https://github.com/dwivedi1997/Hand-Gesture-YOLOv8)
到 `datasets/hand-gesture-yolov8` 后再训练。

> **许可提醒**：`yolov8n.pt` 是 Ultralytics 发布的 COCO 预训练权重，
> 许可为 **AGPL-3.0**。本仓库只做推理演示，**闭源商用前请自行确认授权边界**。
> 手势数据集的条款以其原仓库为准。

---

## 排障顺序

上板之前，**先在 PC 上把 ONNX 跑通**——`verify_onnx_cpu.py` 过了再传包，
否则板上的问题会混在一起不好分：

1. **PC 上 ONNX 输出不对** → 类别顺序 / 预处理不一致（看 `data.yaml` 与 `verify_onnx_cpu.py` 的预处理）
2. **ATC 转换报错或 OM 加载失败** → 输入节点名/形状不匹配（核 `images` 与 `[1,3,640,640]`）
3. **板上推理没结果** → 先确认摄像头节点号与 AIPP 配置（`aipp.cfg` / `aipp_rgb.cfg` 两版别搞混）

---

## 相关

- 同一作者的总笔记库（22 条主线）→ [`Michael522020/ai-study-notes`](https://github.com/Michael522020/ai-study-notes)
  - [`04-边缘部署与端侧AI`](https://github.com/Michael522020/ai-study-notes/tree/main/04-边缘部署与端侧AI)
    主线里有导出部署、量化陷阱与端侧可行性的完整讨论

---

## 许可

MIT © 2026 Michael522020（详见仓库根目录的 `LICENSE` 文件）
