# 模型、标注及板端接口

- 模型：YOLO11n-Pose，单类 `0: dart_target`。
- 图像输入：RGB；训练框架从PNG读取后自行做RGB转换和0–1归一化。
- 数据路径：原片1344×760 → RGB480×360 → 64–384候选ROI → 双线性letterbox320×320，填充值114。
- 保留 `kpt_shape: [5, 3]`，`flip_idx: [0,3,4,1,2]`。第0点为目标灯面几何中心，其余四点不监督。
- 所有框/点在原图连续像素坐标中人工标注。裁剪程序同步缩放；YOLO标签坐标归一化到各ROI。
- 目标框紧贴发光灯面，不能框整个ROI、整个装甲或任意绿色区域。
- 饱和白芯/不对称亮斑时以可确认灯面几何中心为准；无法可靠确定身份或中心时排除。
- 真正无目标的图像人工确认后生成空标签；不新增背景类别。

每个正例的YOLO标签为20列：

```text
0 bbox_cx bbox_cy bbox_w bbox_h green_x green_y 2 0 0 0 0 0 0 0 0 0 0 0 0
```

包内工具根据人工审核生成这些行，不需要用户手写20列。可选橙色干扰物框帮助截取负样本，不产生第二类别。

板端继续使用 `npu.center_only=true`、`npu.input_size=320`，关键点阈值0.35、置信度0.3作为对比基线。
高分辨率ROI不是把480图像简单放大，需另有原始图像支路；本包首轮保持现有输入域。

导出固定320 ONNX、opset17、无内置NMS。MaixCDK的Pose后处理使用四个实际输出节点；应检查新ONNX，不能照搬其他架构节点名。
量化使用Pulsar2 6.0、AX620E；保留AI-ISP时比较NPU1/vNPU。MUD的 `input_cache_flush=true` 必须保留。
包内 `prepare_pulsar2.py` 支持20–100张校准图，因此这里生成100张**训练集**320灰边ROI，校准不使用验证或测试。

仅有 `.mud`/`.axmodel`/`.onnx`无法继续原模型微调。包内提供V4可训练 `.pt`：

```text
models/V4_best.pt
SHA256 36b88031132473fdb8131be5a342aa449369d1a558fed645079f948f55295a25
```

格式和环境参考：

- [Ultralytics Pose数据规范](https://docs.ultralytics.com/datasets/pose/)
- [Ultralytics训练参数](https://docs.ultralytics.com/modes/train/)
- [PyTorch历史版本安装](https://pytorch.org/get-started/previous-versions/)
- [Sipeed MaixCAM2转换说明](https://github.com/sipeed/MaixPy/blob/main/docs/doc/en/ai_model_converter/maixcam2.md)
