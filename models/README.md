# 当前模型与训练权重

V1稳定对照基线沿用V6模型，文件在 `runtime/dart_target_pose.mud` 与 `runtime/dart_target_pose_vnpu.axmodel`，来源哈希见 `runtime/V6_SHA256.json`。MUD与SHA清单随Git保存，模型权重单独提供。运行 `python3 tools/check_v1_baseline.py --require-model` 可核对本机文件。它们供独立回放和比赛配置使用，未由基线整理操作部署到核心板。

## 运行契约

- YOLO11n-Pose，单类 `dart_target`，固定320输入、RGB、0–1归一化。
- 保留5关键点张量结构，仅点0用于绿灯中心监督和输出；其余点不用于灯条、装甲位姿或中心推算。
- `npu.center_only=true`；绿灯主线启用模型时拒绝false。原生高帧率入口已支持独立NPU线程。
- CPU裁剪图采用双线性letterbox，填充值114。MUD的 `input_cache_flush=true` 等缓存参数按已验证文件保留。
- V6精度修复将关键点头末端3个Pose Conv及Concat的激活设为U16，其余主要保持8位。使用 `YOLO11FloatCenter` 取得SDK绘制坐标整数化前的浮点点0；不统一加0.5像素。
- SDK推理、DFL、NMS和目标选择仍沿用现有实现；输出坐标通过实际ROI映射回源图。

以实际MUD、`main/src/npu_pose_validator.cpp`、`main/include/dart/yolo11_float_center.hpp`及构建记录为准。MUD还声明全NPU模型名，但当前交付保留的是vNPU文件；不要把未附带的全NPU文件当成已验证模型。

## 训练材料

`training/V4_best.pt` 是原训练交接包的可训练初始化权重，其SHA见 `training/V4_SHA256.json`，不是当前V6权重。31–37号训练交接工具在 [tools/training_handoff](../tools/training_handoff/README_zh.md)，冻结元数据随工具维护，打包不再读取已清理的旧实验目录。

人工标注规则、曝光分组、数据划分及训练步骤以该交接包为准。历史训练包使用480×360图像上的ROI；当前原生1344×760 ROI运行域已经变化，后续数据方案需明确输入域，不能假定两者等价。`.mud`、`.axmodel`及`.onnx`不能替代可训练 `.pt`。

`tools/model/prepare_pulsar2.py`保留为基础转换配置生成器，它本身不能重现V6的混合精度修复。再次导出需核对真实ONNX节点和U16覆盖配置，并比较板端浮点中心；不要直接用通用8位配置覆盖当前V6。

历史转换配置和训练总结保存在 `artifacts/archive/legacy_sources_and_summaries_20261117.zip`；唯一旧训练数据和检查点保存在 `legacy_training_20261007.tar.gz`。模型权重和数据文件由本机单独保存，Git不分发这些二进制文件。
