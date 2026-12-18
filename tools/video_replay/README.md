# RGB 视频离线回放

需要在 MaixCAM2 上复用实时 NV21 ROI 业务流程测速时，使用
[NV21 板端回放入口](NV21_BENCHMARK.md)；全幅 RGB 板端对照见
[RGB 板端基准](BOARD_BENCHMARK.md)。下面介绍主机 RGB 回放工具。

构建：

```bash
cmake -S tools/video_replay -B build/video-replay -DCMAKE_BUILD_TYPE=Release
cmake --build build/video-replay -j
```

默认逐帧处理、输出叠加视频及 JSONL；处理分辨率来自配置，
`--native-resolution` 使用输入视频分辨率。现有命令保持兼容。

长视频可按源视频帧号抽样，仅输出识别 JSONL：

```bash
build/video-replay/dart_video_replay \
  --input recordings/maixcam2/2026-09-20/clip_000013_test5min/record_180fps.mp4 \
  --config config/green_detector_full180.conf \
  --native-resolution --frame-step 6 --no-overlay-video \
  --jsonl artifacts/clip13/replay.jsonl
```

- `--frame-step N` 处理源帧 `0,N,2N,...`。JSONL 的 `frame` 保留源视频的
  零起始帧号，`timestamp_us=round(frame*1000000/source_fps)`。
  此时间轴来自容器标称帧率，不恢复录制时丢帧造成的真实时间间隙。
- `--max-frames N` 始终限定读取的源帧范围 `[0,N)`，不是抽样后的处理帧数。
- 保留叠加视频输出时，输出帧率为 `source_fps/frame_step`，播放速度保持不变；
  最后不足一个采样周期时，输出时长可能多出不足一个输出帧周期。
- `--no-overlay-video` 不创建视频或绘制叠加层；须提供 `--jsonl`，也可以保留
  `--output` 仅用作默认 JSONL 路径的前缀。
- 汇总的 `frames`、检测率和平均处理 FPS 均按实际处理帧计算；
  `source_frames_read` 单独给出读取的源帧数。
- 抽样会改变时序检测器接收帧的频率，确认命中数和丢失帧预算按处理帧计；
  视觉运动估计的 `interval_frames` 也按处理帧计。不同抽样间隔的结果不能直接
  当作相同采集频率下的性能。正式比较应使用同一视频、同一帧间隔及同一真值。

该工具将视频解码成 RGB，运行 `GreenLightDetector`；它不运行板端高速 NV21
ROI 转换、分阶段调度或原始帧元数据链路。逐帧 JSON 和汇总显式记录
`replay_pipeline="rgb"`、`frame_step`、`replay_timestamps="nominal_source_fps"`。
离线有效输出率不是识别准确率，也不能证明板端实时性能。

当配置请求 `camera.fps>60`（包括未经标定的 full180 配置），或关闭
`capture.enabled` 时，工具把此回放视为诊断用途，记录
`replay_diagnostic_only=true`，强制 `angles_valid=false`、
`safe_for_control=false`、`pose.valid=false`，清空视线角及相关角度量。
关闭捕获锥本身不证明相机未标定，这是此回放工具采用的保守诊断约定。
像素坐标、绿灯和双灯条识别结果仍正常输出，可用于标注比对。

独立 CLI 回归（需要 Python 的 OpenCV 和 NumPy）：

```bash
python3 tools/video_replay/test_video_replay.py \
  --binary build/video-replay/dart_video_replay
```
## 现场离线视觉审计

`vision_audit.py` 面向 RoboMaster 学生赛事飞镖项目的现场笔记本离线分析。它串行调用已有的 `dart_video_replay`，第二遍读取视频为最终框和候选框计算 ROI 亮度，并输出表格及抽样标注 PNG；不会生成叠加视频，也不会修改源配置。

需要 Python 3.11+、可导入的 `cv2` 和 `numpy`，以及已构建的 `dart_video_replay`。二进制运行所需的 OpenCV DLL 应与二进制放在一起或已加入 `PATH`。子进程从仓库根目录运行以解析相对模型路径；`--binary`、`--config`、输入和输出路径可以使用绝对路径。输出目录必须不存在或为空，非空时工具会拒绝覆盖现场证据。

PowerShell 示例：

```powershell
# 单个视频
python .\tools\video_replay\vision_audit.py `
  --input "D:\现场数据\record_180fps.mp4" `
  --binary ".\build\video-replay\dart_video_replay.exe" `
  --config ".\config\green_detector_full180_competition.conf" `
  --output-dir "D:\现场结果\audit-one" `
  --frame-step 1 --annotated-every 30 --opencv-threads 1

# 递归分析运行目录
python .\tools\video_replay\vision_audit.py `
  --input "D:\现场数据\run-2026-12-18" `
  --binary ".\build\video-replay\dart_video_replay.exe" `
  --config ".\config\green_detector_full180_competition.conf" `
  --output-dir "D:\现场结果\audit-run"

# 从包含 36 发选择结果的 JSON manifest 递归发现视频
python .\tools\video_replay\vision_audit.py `
  --manifest "D:\现场数据\36发\selection.json" `
  --binary ".\build\video-replay\dart_video_replay.exe" `
  --config ".\config\green_detector_full180_competition.conf" `
  --output-dir "D:\现场结果\audit-36"
```

`--input` 可重复，文件按单视频处理，目录递归查找常见视频扩展名；`--manifest` 会递归检查 JSON 字符串路径，只纳入现存视频，支持 `selection.json` 中的 `summary.input`、`summary.video` 字段。两种来源可以并用，发现结果会稳定排序并去重。`--frame-step` 默认 `1`；`--max-frames` 默认 `0`（不限制），非零值限制源视频帧号范围 `[0,N)`；`--annotated-every` 默认每 30 个处理帧写一张标注图；`--opencv-threads` 默认 `1`。同一批多个视频串行回放，线程环境固定为 1，OpenCV 线程数由该参数传给回放程序。`--label` 可给所有输出表格和清单记录增加统一标签。

输出包括：

- `manifest.json`：工具/Python 版本、完整命令、视频/二进制/源配置/effective 配置 SHA-256、每个视频的状态及回放摘要、限制说明。当前 `dart_video_replay` 没有版本 CLI，因此二进制版本明确标为未报告，并用 SHA-256 识别。
- `effective_config.conf`：源配置的副本，只把唯一有效的 `debug.log_candidates` 设为 `true`、唯一有效的 `debug.json_log_every_n_frames` 设为 `1`；若任一键缺失或重复就失败，源配置不变。
- `summary.csv`：每视频处理帧、最终有效/观测/跟踪帧、候选/选中候选、候选来源数、各帧级拒绝计数，以及最终框和候选框等效直径与 ROI 亮度统计。
- `frames.jsonl`、`frames.csv`：源帧号、回放时间戳、最终状态/valid/predicted、最终框、等效直径、亮度和所有帧级 `detector_diagnostics` 拒绝计数、候选总数。
- `candidates.csv`：逐候选来源、框宽高、得分、ROI 亮度、selected、捕获锥状态及保守的 `decision_reason`。
- `annotated/<video_id>/frame_*.png`：按 `--annotated-every` 抽样，包含最终框、所有保留候选框、来源/尺寸/亮度/原因标签和颜色图例。

等效直径按框宽高计算：`sqrt(bbox_w * bbox_h)`，单位为像素，并非实物直径。ROI 覆盖取向下取整的左上边界、向上取整的右下边界，再裁剪到图像范围。`luma_*` 使用 OpenCV BGR 转 BT.601 灰度；`green_mean` 是 BGR 绿色通道均值；`saturated_fraction` 是 ROI 中至少一个 B/G/R 通道值不低于 250 的像素占比。无效或越界的空 ROI 输出空值。

候选原因只依据可见字段并按固定优先级推导：`selected` → `accepted_selected`；未选中且在捕获锥外 → `rejected_capture_cone`；未选中且同帧另有选中候选 → `rejected_lower_rank`；其余 → `not_selected_unattributed`。这些标签不是检测器完整的候选拒绝原因。尤其是 `rejected_no_seed`、`rejected_size` 等早期筛选原因仅有逐帧聚合计数，不能追溯分配到某个已丢弃 seed 或候选。

本工具处理的是主机 RGB 解码回放，不等于板端 NV21 ROI 流程，也不能证明板端 180 fps 性能。JSONL 时间戳来自视频容器标称帧率；录制过程丢帧的真实时间间隙不会被恢复。离线结果适合检查候选与逐帧诊断，不应直接当作板端识别准确率或实飞控制表现。
