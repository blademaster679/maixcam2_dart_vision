# 31–37号录像训练交接包

目标：在另一台电脑上，用旧V4 `.pt`初始化，利用31–37号原片制作人工标注，再微调绿灯中心模型。默认实际使用条件为**2500μs、LCG、1x**。

本包未进行训练，未生成新权重；附带的 `models/V4_best.pt` 是已有V4基线。原始视频不重复打包，直接使用另一台电脑已有原片。也不依赖来源电脑的旧训练图片、逐帧识别结果或绝对路径。

给Agent的入口是 `AGENTS.md`，可直接复制 `START_AGENT.md` 中的话术。机器可读入口是 `HANDOFF.json`。

## 1. 解压、检查和安装环境

建议Python3.10或3.11，Windows原生、Linux和WSL2均使用同一组Python命令。进入解压后的目录，先运行：

```text
python verify_package.py
python -m venv .venv
```

Windows PowerShell中后续可用 `.\.venv\Scripts\python.exe` 替代 `python`，无需修改PowerShell执行策略。
Linux/WSL中可用 `.venv/bin/python`。以下假设已在独立环境中执行。

```text
python -m pip install -r requirements-prep.txt
python kit.py doctor
```

系统另需FFmpeg和ffprobe加入PATH。标注阶段只依赖OpenCV/NumPy/PyYAML，不需要先装PyTorch。

开始训练之前安装GPU适配的PyTorch。已验证版本组合为PyTorch2.6.0、torchvision0.21.0、CUDA12.4；适用于兼容GPU/驱动：

```text
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-train.txt
python kit.py doctor --check-model models/V4_best.pt
```

如果显卡/驱动需要其他CUDA组合，请Agent使用[PyTorch官方安装说明](https://pytorch.org/get-started/previous-versions/)匹配并记录版本，不能以CUDA失败为由静默转CPU长训。Ultralytics固定为8.4.174，该版本已在[PyPI](https://pypi.org/project/ultralytics/8.4.174/)核对。Windows DataLoader默认workers=0；`kit.py`有main保护。

## 2. 定位视频并初始化

```text
python kit.py init --videos "D:/my_videos" --work work
```

Linux可将视频目录改为 `/data/my_videos`。目录可以包含 `clip_000031_.../record_180fps.mp4`、`clip31.mp4` 等命名。
如果无法唯一定位，复制并修改 `videos.example.json` 为实际本机绝对路径，再执行：

```text
python kit.py init --mapping videos.json --work work
```

Windows的JSON路径建议写成`D:/my_videos/clip31.mp4`，避免单个反斜杠被JSON当成转义。

默认使用包内 `.pt`。若使用本机其他上一版模型，加 `--weights "D:/models/best.pt"`，Agent必须检查它仍为单类、5关键点Pose。
初始化会核对原片SHA、帧数、尺寸和180fps，避免误用识别结果视频。有意重新编码但帧号/尺寸/FPS完全保留的文件，可由用户确认后显式加 `--allow-reencoded`；被剪辑/重采样的视频不能沿用这份帧号清单。

默认1260个待审核原帧来自2Hz基础抽样和失败/状态变化附近加密，只有帧号及筛选原因，**不含可当真值使用的AI标签**。
少量试标可在初始化加 `--limit-per-clip 20`，各段均匀选取；这是小规模试标，不应宣称完整1260帧已标注或全量训练。

## 3. 数据分组与曝光

旧目录中的 `exp125us` 是陈旧标签，按随片相机参数记录：

| 视频 | 请求曝光 | 参数记录值 | 本包默认用途 |
|---|---:|---:|---|
| 31 | 2500μs | 2494μs | 训练，主曝光 |
| 32 | 3000μs | 2995μs | 训练，辅助 |
| 33 | 2500μs | 2494μs | 验证，早停、选阈值 |
| 34 | 1000μs | 996μs | 训练，辅助 |
| 35 | 1000μs | 996μs | 固定压力回归测试 |
| 36 | 1500μs | 1497μs | 训练，辅助 |
| 37 | 1000μs | 996μs | 固定压力回归测试 |

同一视频的全部原帧、裁剪、增强始终留在一个集合。本包相对旧方案的变化是**33号作为2500μs验证集**，避免验证条件偏离部署曝光。
35/37是1000μs压力回归，不代表2500μs独立测试。七段已被浏览且同一拍摄批次，最终应另录一批2500μs场景做盲测；这不阻碍先完成本轮训练。

## 4. 抽帧并交给用户人工标注

```text
python kit.py extract --work work
python kit.py status --work work
python kit.py serve --work work --open
```

页面默认在 `http://127.0.0.1:8765/`；若端口被占用，加 `--port 8766`，Agent应给出实际URL。它只在本机监听，不上传图片。

**必须由真人完成标注，Agent不能自动确认。** 选择本机页面时，由用户亲自完成以下操作：

1. 填标注人，滚轮放大原图，选择“画目标框”，框紧可确认的发光灯面。
2. 选择“点中心”，点击该灯面的几何中心；可标多个目标。画框不会自动生成中心。
3. 可选：用“干扰物框”框绿色文字、假绿点等，帮助生成难负ROI。
4. 有目标时点击“保存：本帧有目标”；确实整帧无目标时，明确点击“人工确认：整帧无目标”。
5. 小灯身份不明、中心无法可靠判断、坏帧等，写原因并排除，不能将其标成背景。
6. 使用“下一个待审核”继续。切换未保存帧有提醒，页面可重启继续，不覆盖已保存记录。

用户不需写YOLO标签文件。程序把审核后的框/点转换为5关键点标签，仅监督第0点；其余四点为不可见。
审核前，模型输出只能作为建议，不能当真值。尤其不能将框中心自动充作灯中心。饱和白芯、拖影场景需根据可辨认灯面判断；判断不了就排除。

`work/HUMAN_ACTION_REQUIRED.json` 明确列出状态、剩余帧数和下一步。`train`/`build`在有未审核任务时返回退出码3，并打印人工操作要求。真人多人网页标注只能按下一节导入；Agent不得直接改写审核记录。
**审核全部1260帧是人工工作；“已经抽帧”不等于“已经标注”。** 不得为省事自动排除帧；明确拿不准的网页事件默认按排除处理，具体见下节。

### 多人网页标注

按用户于2026-12-17作出的决定，需要多人协作时可导出尚未审核的帧，交给真实标注者在网页系统完成人工判断，再下载并导入事件文件。真实视频不得用模拟点击、脚本或模型结果造标注。

```text
python kit.py export-web --work work --output work/web_export
```

将整个 `work/web_export/`（含 `manifest.json` 和 `images/`）交给网页标注系统。每名标注者都必须实际判断目标框、灯面几何中心、无目标或排除；坐标以原图浮点像素计。网站导出的 `annotations.jsonl` 必须来自真人实际操作，不能由 Agent 生成或代为保存。下载后放到 `work/web_import/annotations.jsonl`，再依次运行：

```text
python kit.py import-web --annotations work/web_import/annotations.jsonl --work work
python kit.py status --work work
python kit.py build --work work --primary-ratio 0.8
```

如需将真人明确标记为拿不准、但仍填写了 `target` 或 `no_target` 的事件按其原状态纳入审核，导入时显式添加 `--include-unsure`：

```text
python kit.py import-web --annotations work/web_import/annotations.jsonl --work work --include-unsure
```

默认情况下，最终事件 `flag_unsure=true` 会转换为 `excluded`，不会成为正例或负例；`--include-unsure` 只表示保留该真人事件自己的 `status` 及其内容，仍为 `excluded` 的事件不会变成目标或无目标。每条事件可选带非空字符串来源字段 `site_source`；不接受 `source` 别名。事件追加写入：带 `revokes_event_id` 的撤销事件只撤销所引用事件，本身不作为结果；每个任务以文件顺序最后一条未被撤销且自身 `revoked=false` 的事件为最终结果。重复导入相同文件内容和相同选项是幂等的，不会改写审核结果或重复追加历史。

工具会先校验整份事件文件；任何一项失败都整体拒收，不会部分写入。原始下载文件按字节 SHA-256 保存在 `work/web_imports/<sha256>/annotations.jsonl`，同目录 `metadata.json` 记录版本、哈希、事件/撤销/最终任务统计和 `include_unsure` 选项。`status` 核对仍待标注帧；1260帧未全部由真人标注或明确排除时，`build`仍返回人工操作要求，不得绕过。

## 5. 生成数据集

用户完成后，Agent继续：

```text
python kit.py status --work work
python kit.py build --work work --primary-ratio 0.8
```

自动完成：审核状态/图像哈希检查 → 原图缩放到480×360 → 多尺度与偏心候选ROI → 同步转换框和中心 → 明确负例空标签 → 分组与完全重复图泄漏检查。
训练保留全部2500μs ROI，再下采样其余曝光使主曝光至少约80%；这是起始方案，不是已验证最优比例。验证与测试不调整分布。
标签在`work/dataset/labels/`，输入ROI在`images/`，固定分组清单为`train.txt/val.txt/test.txt`。`DATASET_READY.json`包含审核哈希、数据哈希、独立原帧数和曝光配比。

如果样本不足或出错，按错误提示补充人工标注。构建使用临时目录，失败不会发布可训练数据集；成功的数据集不覆盖。审核更改后应归档旧dataset/READY，重新构建。
本机只有旧模型而没有旧训练集时，不添加虚构的旧真实/合成数据配比；首轮就是旧模型初始化+这七段的新人工标注。

## 6. 两阶段训练

先检查命令，不启动训练：

```text
python kit.py train --work work --stage 1 --name green_v6 --dry-run
```

人工审核和数据检查通过、用户已要求训练后：

```text
python kit.py train --work work --stage 1 --name green_v6 --device 0 --batch 16
python kit.py train --work work --stage 2 --name green_v6 --device 0 --batch 16
```

阶段1：最多20epoch、freeze10、lr1e-4、patience6。
阶段2：读取同名阶段1的best，最多80epoch、freeze0、lr5e-5、patience15。
共同采用AdamW、320输入、mosaic/mixup关闭、小幅色彩与几何增强。显存不足可batch8；不同实验换name。
初始化不是resume；不会改原 `.pt`。输出在`work/runs/green_v6_stage1/`和`green_v6_stage2/`，根目录另有训练配置、数据指纹、依赖和结果报告。

## 7. 比较V4和新模型

在选定最终模型之前，只用2500μs验证集：

```text
python kit.py evaluate --work work --weights models/V4_best.pt --split val --output work/v4_val.json --device 0
python kit.py evaluate --work work --weights work/runs/green_v6_stage2/weights/best.pt --split val --output work/v6_val.json --device 0
```

检查原图4px内命中、按目标大小分层的命中、背景阳性、中心误差P50/P95。置信度0.3、关键点阈值0.35是固定基线；阈值调优只用验证集。
图像级评价使用人工ROI，多个裁剪共享原帧，不能将ROI数当成独立样本量或宣称完整视频召回。
模型及阈值确定后，再用`--split test`输出1000μs压力回归。不要根据测试结果反复挑checkpoint。

## 8. 导出、校准和交付

```text
python kit.py export --work work --weights work/runs/green_v6_stage2/weights/best.pt --output work/export_v6
python kit.py calibration --work work --count 100 --output work/calibration100
```

导出将权重复制到独立目录后生成固定320 ONNX、opset17，保存版本和SHA，不在原训练目录旁覆盖导出物。
校准只从选中的训练ROI抽取100张，优先2500μs并覆盖负例、小灯，提前按板端双线性letterbox114处理到320。

先比较PyTorch与ONNX，再用随包 `prepare_pulsar2.py` 生成转换工作目录。需要核查四个真实输出节点；不能虚构节点名，也不能声称没跑过的INT8或板端效果。
详见MODEL_CONTRACT.md；转换命令在官方Pulsar2容器中运行。包不含Pulsar2镜像、编译器或SDK。

Agent最后交付：数据分组与审核统计、stage1/2的best/last、配置和版本、V4与V6验证报告、最终测试报告、ONNX与校准集、文件SHA、未完成的板端验收事项。
完整视频回放、相机实时性能、2500μs新批次盲测需要另外完成，不能用ROI测试替代。

## 9. 2026-12-04—05 新批次（1200张）

本节记录统一契约、构建入口和已生成的记录。构建已运行并生成本批次数据包，2026-12-17 已发布到标注网站；**尚无真人标注、未训练**。`kit.py import-web` 已接受并严格校验 `client_event_id`；2026-12-17 用本批次任务包在本地站点页面上实际保存了一条有目标、一条无目标的记录，导出后导入工作区副本通过（副本已删除，正式工作区未写入）。

来源范围：2026-12-04—05 的38发实飞全幅H.264 MP4（1344×760），不混入未确认记录或台架数据。

**已生成记录**：`D:/Developer/RoboMaster/仿真/label_web_out/flight_20261204_05_1200/`，1200个任务、38发，`tasks_pack/manifest.json` 的 SHA256 为 `51368f2782a6630a6a8dc6dd824ce2ee5797a641f9194863b1644595243806be`。已于 2026-12-17 发布到标注网站，尚无真人标注，未训练任何模型。

**构建命令**（已从视觉仓库根目录形式核对；也可在本目录直接运行 `python build_flight1200.py`）：

```text
python tools/training_handoff/build_flight1200.py [--output-root PATH] [--run-map PATH] [--review54 PATH] [--ssim-threshold FLOAT]
```

默认输出根为 `D:/Developer/RoboMaster/仿真/label_web_out/flight_20261204_05_1200/`，其下为：

- `work/`：训练工作区，作为 `kit.py` 的 `--work` 参数。
- `tasks_pack/`：公开任务包，含 `manifest.json` 与 `images/`。任务数以 manifest 实际条数为准，必须恰为1200；发布默认包固定为该目录下的 `tasks_pack/`，保留首页哈希保护。
- `private/task_sources.jsonl`：私有来源映射，只留在本机，不进入公开包。
- 根级构建清单：用于幂等核验。

旧包 `label_web_out/tasks_pack` 与旧工作区 `kit_work` 原样保留，不覆盖、不删除。

**任务 ID 与字段**：

- 新公开ID前缀固定 `fl1200_`，建议格式 `fl1200_d1204_a02_r01_f000536`；内部任务可使用同一ID。
- `clip` 为38发冻结映射得到的正整数稳定别名；`frame` 与 `frame_index` 为MP4零基帧号。
- 新任务条目含：`id`、`web_task_id`、`clip`、`frame`、`image`、`width`、`height`、`split`、`exposure_us`、`exposure_source`、`reasons`，以及 `source` 对象（`date`、`aircraft`、`flight_index`、`run_alias`、`run_key`、`source_ns`、`time_s`）。
- 公开 manifest 只保留不敏感追溯字段：`source_date`、`aircraft`、`flight_index`、`run_alias`、`source_ns`、`time_s`、`exposure_source`。不放绝对路径、原始run名、机器框、坐标或分数。

**web_task_id 与旧ID兼容**：

- 新任务必须显式给出 `web_task_id`，格式校验为 `[A-Za-z0-9][A-Za-z0-9_-]{0,127}`，全批唯一。
- 旧任务无 `web_task_id` 时沿用 `c{clip}_f{frame:06d}`。旧 `c31`–`c37` 的31–37流程继续兼容，新旧编号不得相交。
- 导入时按 `web_task_id` 查映射，不再用旧ID正则限定。

**曝光语义**：

- `exposure_us` 表示该发的次级相机设置，**不是逐帧真值**。
- `exposure_source` 写明来源。查不到时写 `exposure_us=0`、`exposure_source="unknown"`，页面显示“未核实”，不得伪造数值。

**网页事件 `client_event_id`（可选）**：

- 真实网站事件可带 `client_event_id`。接受非空字符串、不含控制字符、最长128字符，并原样追溯到导入记录。
- 它不要求等于服务器生成的 `event_id`；其他未知字段仍拒绝。
- `kit.py` 的 `import-web` 已接受并严格校验该字段（另有可选字段 `revokes_event_id` 与 `site_source`）；合成真实事件格式测试已通过，真实事件含它时按同一校验导入。

**导入追溯**：

- review 的来源元数据（日期、机号、发次、`run_alias`、`source_ns`、`time_s`、`exposure_source`）只从本地 task 复制，不信任网页事件中的任何来源字段。
- 网页事件的 `site_source` 仍按第4节规则可选保留，但不作为来源依据。
- 导入仍走第4节的整份校验、归档和幂等规则。

**流程顺序**（与31–37相同，已实现；发布与标注尚未进行）：

```text
python kit.py export-web --work <新批次 work> --output <导出目录>
# 真实标注者在网页完成标注，下载 annotations.jsonl
python kit.py import-web --annotations <annotations.jsonl> --work <新批次 work>
python kit.py status --work <新批次 work>
python kit.py build --work <新批次 work> --primary-ratio 0.8
```

**旧31–37流程兼容**：第1–8节的流程、31–37的分组、默认曝光与 `--include-unsure` 语义不因新批次改变。

## 状态和恢复

- `project.json`：另一台电脑的实际路径、原片SHA和模型SHA。
- `tasks.json`：原片帧号；没有真值。
- `reviews.json` / `review_history.jsonl`：用户操作及审核记录，Agent不能代写。
- `HUMAN_ACTION_REQUIRED.json`：是否仍需人工操作。
- `DATASET_READY.json`：可训练数据集指纹；训练前再次校验。
- 原片或审核更改后不能复用旧READY；重建新实验，保留旧记录。

离线自检：`python -m unittest discover -s tests -v`。测试只用临时合成fixture，不生成真实视频标签，不训练模型。
