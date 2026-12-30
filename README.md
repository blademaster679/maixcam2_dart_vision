# RoboMaster 飞镖绿灯中心识别（MaixCAM2）

> **项目性质**：本项目是学生队伍参加 RoboMaster 机甲大师赛的参赛作品，研制对象是比赛中的飞镖系统（飞镖与飞镖发射架），仅用于赛事备赛、训练和教学。文中的“目标”指比赛场地上的绿色引导灯及其所在的检测面板，“发射”指飞镖从发射架释放，“命中”指飞镖触碰检测面板，或识别算法正确检出绿灯。

基线说明和配置清单将所选稳定对照定义为 **首次 ROI 覆盖修复前的 V1 + V6 模型**（含记录的源观测接口适配）；其功能描述为仅识别绿灯，配置为 `green_detector_full180_competition.conf`，用于独立高帧率入口。源码、配置和模型契约随 Git 保存。[基线说明](docs/V1_BASELINE.md)、[源码与配置哈希](config/baselines/v1.json)

当前工作树与所选基线契约不符。本次说明修订前核对时，`main` 位于 `1d010fb` 且工作树干净；`python3 tools/check_v1_baseline.py` 显示 27 项源码中 12 项 SHA 不符，另有 `config/green_detector_full180_competition.conf` 配置 SHA 不符；清单所列两项测试源码哈希匹配。具体算法版本尚未确认；不据此宣告 ROI 覆盖修复版已替代修复前版本，反之亦然。

V1 基线的算法来源记录为 2026-11-18 首次 ROI 覆盖修复中的 `before_sources.zip` 及其原始哈希。对应快照已在 D 盘定位：`D:/Developer/RoboMaster/仿真/flight/飞行器仿真_最新工作与历史报告_20261212/备份信息/交付包差异/043/green_roi_coverage_fix_20261118/before_sources.zip`；`config/baselines/v1.json` 的 8 个 `snapshot_files_sha256` 成员哈希逐一吻合。此处只确认修复前源快照，不代表 ROI 修复版完整归档或当前工作树身份。完整 ROI 修复版归档、其本地分支以及 V2 试验的其他归档位置尚未定位。

文档曾将 `a4137e7`、`c81456a` 列为接口来源提交；当前非浅克隆仓库无法解析这两个对象，暂不据此断言当前 `main` 包含它们。接口含义和验证范围见[像素观测说明](docs/PIXEL_MEASUREMENT_INTERFACE.md)。

实际使用目标是 **2500μs、LCG、1x**，3000μs及其他曝光用于回归。比赛中不包含实验室的疏散标识和门上绿色标识，不为这两类干扰增加模型分类分支或复杂过滤。带HUD的比赛录像仅作场景参考。

## 当前数据流

1. 原生1344×760 NV21帧携带序号、源时间戳；各工作线程使用有界队列，视觉处理取最新帧。
2. 搜索在原生色度网格上提取局部绿色峰值，最多保留5个候选。传统视觉采用归一化绿色响应、多尺度局部对比及饱和白芯候选，输出当前图像测量。
3. 初次搜索采用96px ROI。独立位置已建轨时，传统ROI按灯直径2倍限制在128–384px，无有效尺寸时采用配置下限。模型ROI在具有关联传统测量时按其尺寸的8倍准备，限制在配置的128–384px范围，模型输入固定320。
4. V6点0浮点中心可独立建轨；模型任务提交间隔为0ms，仍保留一个运行任务和一个可替换待运行任务。
5. 同源传统中心与模型中心相距不超过4px时等权融合，否则使用模型中心；已有新鲜模型身份时传统测量可补充更新。
6. 异步模型按原源帧时间写回位置历史并重算受影响部分。身份期限100ms，预测输出受35ms及2次漏测预算限制，预测不累计建轨命中。
7. 分别记录当前帧传统测量、模型测量及源帧、跟踪预测、最终融合输出；不把预测或插值当成真值。

模型仍为5关键点Pose结构，仅点0参与绿灯中心监督和输出。关键点头保留U16精度修复，`YOLO11FloatCenter`读取SDK绘制坐标整数化前的中心。详见 [模型说明](models/README.md) 和 [比赛优化说明](tools/competition_opt/README_zh.md)。

相机180fps、视觉处理频率、模型频率、预测输出频率分别记录。修复前 V1 的历史构建与回放证据见基线说明，本次恢复与接口适配的校验范围是主机回归和 ARM 构建。普通 RGB 入口使用480×360@60fps回退配置，当前版本的 VIN+ISP+NPU 实拍吞吐和端到端延迟需要单独测量。

当前没有有效相机标定及完整几何约束，高帧率入口的角度、装甲位置及控制安全字段无效。绿灯与装甲的固定物理关系尚未实现为几何推算。

## 日常入口

| 路径 | 用途 |
| --- | --- |
| `main/src/green_detector_core.cpp` | 传统绿灯候选提取 |
| `main/src/highfps_green.cpp`、`main/src/nv21_pipeline.cpp` | 原生帧调度、异步模型及绿灯跟踪 |
| `main/include/dart/position_fusion.hpp` | 源时间位置融合 |
| `config/green_detector_full180_competition.conf` | V1固定对照配置，默认主曝光2500μs |
| `config/baselines/v1.json`、`tools/check_v1_baseline.py` | V1源码、配置及V6模型契约校验 |
| `config/green_detector.conf` | 普通RGB回退基线 |
| `tests/` | 当前C++核心回归测试；不保存构建结果 |
| `tools/competition_opt/` | 当前板端试验工具及离线分析 |
| `tools/full180_v6/` | 共用ARM构建、视频回放入口、输入传输和指标计算 |
| `tools/model_position/` | 共用同步/异步准确率计算 |
| `tools/competition_mask/` | 实验室干扰物遮挡视频生成与核验 |
| `tools/masked_replay/` | 动态背景遮挡视频板端回放、ROI责任隔离及标准库复算 |
| `tools/offline_recorder/` | 独立现场录制应用 |
| `tools/os04a10_highfps/` | 传感器采集、录像及VIN工具 |
| `tools/training_handoff/` | 31–37号视频训练交接包和人工标注工具 |
| `models/runtime/`、`models/training/` | 当前V6板端模型、历史V4可训练初始化权重 |
| `recordings/maixcam2/` | 原始录像、审核对应源片及遮挡模拟视频 |
| `artifacts/` | 当前证据、必要引用及紧凑历史归档 |

`tools/dataset/`、`tools/model/`保留数据与模型基础工具；IMU、无线诊断、传感器逆向资料仍各自保留。历史一次性脚本及旧配置已归档，当前入口不依赖它们。

## 本机验证与构建

主机测试使用临时构建目录，不把重复构建留在工作空间：

```sh
cmake -S tests -B /tmp/green-host-check
cmake --build /tmp/green-host-check -j 4
ctest --test-dir /tmp/green-host-check --output-on-failure
```

默认23项测试覆盖候选、ROI、模型任务、位置融合、像素观测、预测和日志等行为。可选VIN ABI测试需要指定匹配SDK头文件。冻结基线还可执行 `python3 tools/check_v1_baseline.py --require-model`；模型二进制需按 `models/runtime/V6_SHA256.json` 单独准备。

独立ARM回放程序重新编译当前业务源码；输出目录必须不存在：

```sh
python3 tools/full180_v6/build.py --out /tmp/green-arm-replay-new
```

根目录 `build/` 中的ARM工具链配置和SDK静态库仍被此入口引用，不能按普通缓存整目录删除。当前VIN程序及构建记录在 `artifacts/competition_opt_20261117/build-vin/`；编译成功不等于实际采集验收。

## 本地历史证据

- [ROI覆盖修复版31–33号全片复测](artifacts/baseline_three_replay_20261119/REPORT_zh.md)记录本地归档版本的同步准确性、连续异步结果和31号32–36秒对照。对应逐帧ZIP和人工计分表保存在报告目录。
- [ROI v2板端A/B验证](artifacts/roi_board_masked_ab_20261118_204000/delivery/REPORT_zh.txt)与[同帧阶段计时](artifacts/input_replay_ab_20261119/REPORT_zh.md)用于复核实时性能回退。[识别视频索引](artifacts/roi_board_masked_ab_20261118_204000/delivery/index.html)保留正式发布的对照视频。
- [动态遮挡视频回放报告](artifacts/masked_replay_20261118/REPORT_zh.md)：39,957帧完整同步参考、463帧冻结人工标签、24次异步窗口试验及独立裁剪诊断。2500μs同步检出211/219、严格4px命中210/219、阴性误报2/139；3000μs检出80/82、严格4px命中78/82、误报2/23。困难窗口异步仍漏检，不能把同步准确率当作实时指标。原始日志仅保留压缩包，12份指标可独立复算。
- [31号32–36秒失跟复核](artifacts/clip31_32_36_inspection_20261118/REPORT_zh.md)：该段720帧中629帧无有效输出，并有四段锁住下方小绿点。主因是大灯候选/ROI尺度覆盖不足及目标误选。32.25–35.75秒只有15条既有AI来源记录，未进入人工主指标；96.35%不能代表此段的连续表现，需补充人工审核及时间覆盖验收。
- [31–33号识别叠加视频](recordings/maixcam2/recognition_overlay_20261118/README_zh.md)：同步回放结果的60fps正常速度观看版，区分最终定位、模型/传统测量、预测和人工审核框。绿色小框是中心显示标记，蓝框为模型输入ROI；原日志没有保存YOLO目标边界框。全部人工审核帧保留，附失败时刻CSV。
- [比赛优化报告](artifacts/competition_opt_20261117/REPORT_zh.md)：31–33号完整同步回放及异步窗口对照。同步参考2500μs命中189/219、阴性误报63/139；3000μs命中79/82、阴性误报20/23。素材参与过历史训练/验证，只能作回归，不能当作独立比赛准确率。
- 11月17日原片对照的全部逐帧结果和早期迭代集中在 [原始交付ZIP](artifacts/competition_opt_20261117.zip)。按[归档说明](artifacts/README.md)解压到临时目录即可复算。
- [遮挡模拟视频](recordings/maixcam2/competition_masked_20261117/)：31、32、33号输出；[遮挡证据](artifacts/competition_mask_sim_20261117/)保留掩膜、审计及预览。遮罩移除背景标识，没有遮挡已批准目标框；不是移动物体遮住绿灯的专门测试。原 `artifacts` 视频路径为兼容符号链接，内容哈希不变。
- `recordings/maixcam2/replay_sources_20261117/`保存人工标签对应的3段准确源片；同编号的旧录像可能是不同编码版本，不能按名称替代。

无需设备的离线复算：

```sh
python3 artifacts/masked_replay_20261118/recompute_metrics.py
```

本轮及历史板端核验中受保护文件哈希和服务状态一致，但launcher子进程PID连续性未通过。最新只读观察确认全部测试退出后仍出现子进程更换，原因未查明；两批 `PRESERVATION_CHECK.json` 的失败结论均保留，没有修改或重启部署服务。

## 训练资料与维护

重新生成可携带训练包：

```sh
python3 tools/training_handoff/build_bundle.py --output /tmp/green-training-handoff-new
```

此命令只打包，不训练、不批准标注。包内冻结31–37号采集元数据与1260帧审核计划，附历史V4初始化权重；当前已训练V6与此初始化权重须区分。继续训练前遵守 [人工标注要求](tools/training_handoff/AGENTS.md)，保留已有人工审核及排除记录。

最近一次整理的文件清单和容量变化见 [CLEANUP_20261119.json](artifacts/CLEANUP_20261119.json)。旧测试和源码的归档、旧 H.264 码流恢复方法见 [artifacts/README.md](artifacts/README.md)。

后续产物保留规则见 [artifacts/README.md](artifacts/README.md)：一个当前批次、必要对照归档、一次验证摘要。不要为同一检查反复创建测试副本。录像和模型权重不随Git提交；小型MUD契约及SHA清单随Git保存。交接时按明确清单另行复制二进制文件，勿打包整个 `.maixpy/`。
