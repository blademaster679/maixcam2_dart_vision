# 比赛场景优化与独立回归

当前固定对照版本为[V1 ROI覆盖修复版](../../docs/V1_BASELINE.md)，不是本目录历史批次的初始源码。这里的批次脚本保留用于复核历史证据；新实验使用当前源码重新构建，不能直接覆盖历史目录。

<!-- 更正开始 2026-12-26 -->
原文：当前固定对照版本为 V1 ROI 覆盖修复版，不是本目录历史批次的初始源码。
更正：此句与顶层 README、V1 基线说明及基线清单对“所选对照”的定义冲突。本次说明修订前核对时，当前 `main@1d010fb` 工作树干净；基线检查显示 27 项源码中 12 项 SHA 不符，另有竞赛配置 SHA 不符，清单所列两项测试源码哈希匹配。这只能说明检出源码与所选清单不一致，不能把 ROI 覆盖修复版认定为当前固定对照，也不能认定修复前版本已被取代。D 盘保存的修复前 `before_sources.zip` 8 个成员哈希与清单吻合，但它不是完整修复版归档。当前固定对照版本仍未确认；本目录中的历史批次结论按各自证据保留。
证据：`README.md:5-9`；`docs/V1_BASELINE.md:3-11`；`config/baselines/v1.json`；`tools/check_v1_baseline.py:27-52`；D 盘 `D:/Developer/RoboMaster/仿真/flight/飞行器仿真_最新工作与历史报告_20261212/备份信息/交付包差异/043/green_roi_coverage_fix_20261118/before_sources.zip`（8/8 成员哈希匹配）。
<!-- 更正结束 -->

本轮针对小绿灯捕获、靠近时尺度变化和观测延迟优化，沿用V6模型、固定320输入、
U16关键点输出头和浮点中心。没有训练模型，也没有为疏散标识增加分类分支或排除区域。
用户提供的比赛录像带HUD，且没有无叠加原片，仅作场景参考。

## 代码与数据流

1. 1344×760 NV21源帧附带序号及单调时间戳；视觉线程接收最新帧，不积压等待队列。
2. 未建轨或存在漏测时，按原搜索调度提取全图绿色候选；有新鲜观测的轨迹不做周期全图扫描。
3. 传统视觉只测绿灯：已知直径时，跟踪ROI边长为直径2倍、限制128–384px；尺寸未知时使用至少128px。
4. 有关联传统尺寸观测时，模型ROI独立按直径8倍准备，网络固定320输入。V1配置的常规ROI范围是128–384px；区域搜索候选保留完整可见边界，必要时突破软上限；未知尺寸ROI至少128px。完全相同的ROI复用已拥有的RGB像素，线程间不借用采集缓冲。
5. 模型中心可独立建轨。异步结果归属原源帧，回放该帧及后续历史；普通新帧仅推进一次滤波。
6. 同一源图上的传统中心和模型中心相距不超过4px时等权融合；分歧时保留模型测量。传统测量可在新鲜模型身份下独立更新位置。
7. 一次模型漏测不立即清除尚新鲜的身份，但不会刷新身份时间或产生观测；身份100ms期限、预测35ms与2次漏测预算保留。
8. 原传统测量、原模型测量、跟踪预测和最终输出分别记录。`position_measurement_fused`只表明最后位置观测来自同源双测量；输出是否预测仍由`predicted`及测量年龄判定。

默认普通RGB入口及原配置不变。本轮新配置仅供独立原生高帧率入口使用，
`npu.independent_position=true`、`npu.interval_ms=0`；取消固定提交间隔仍保留有界最新任务机制。
项目内`models/runtime/`已准备与回放完全相同的V6文件，见`V6_SHA256.json`；新配置的模型路径
相对于程序工作目录，项目根目录运行时可直接解析。板端测试使用独立目录中的绝对模型路径。
没有相机标定，角度、装甲位置和控制安全字段仍无效。

## 回归约束

证据目录：`artifacts/competition_opt_20261117`。

- 31、33号为2500μs；32号为3000μs。完整同步参考共39,957帧、463条既有人工批准帧，标签、排除记录和输入SHA冻结。
- 完整参考逐源帧运行，但模型无异步延迟，不能代表180Hz实时准确率。素材参与过历史训练/验证，属于回归集。
- 异步性能使用三个90帧缓存窗口，每组新旧程序各两次、每次20秒，180Hz送帧；采集及视频解码不在计时内。
- 六个原有失败/切换窗口另做实际异步输出准确率诊断。按当时最新输入帧对齐人工标签，不插值。循环重复帧不增加人工样本量。
- 异步计分使用实际送入的标注帧；送帧跳过的时隙单独记在feed/replay记录，因此新旧重复实例分母可能略有不同。
- 实验室绿色标识误报仍计入完整指标；比赛录像不用于删除或修改这些标签。
- 第一轮保留12倍传统ROI，第二轮缩为4倍，第三轮以2倍重新验证。前两轮的`iteration1/`、`iteration2/`现在仅保留在原始完整`artifacts/competition_opt_20261117.zip`中。

## 复现入口

主机检查：

```sh
cmake -S tests -B /tmp/green-competition-host
cmake --build /tmp/green-competition-host -j 4
ctest --test-dir /tmp/green-competition-host --output-on-failure
```

板端编译沿用已匹配SDK工具链，但重新编译全部业务对象：

```sh
python3 tools/full180_v6/build.py --out /tmp/green-competition-arm-new
```

输出目录必须不存在；保留已有构建证据，不覆盖后重新声称是同一个程序。
本目录的上板、VIN构建、打包及`final_check.py`仍固定原测试批次路径，是该批次的复现源码；
新试验须先设置新的本地与远端目录、起始快照和配置，不能直接重跑覆盖历史结论。
当前`build-final`的业务对象、根目录ARM构建依赖及VIN构建来源继续保留。
SSH沿用已有认证、严格主机密钥校验。勿复制`.maixpy`或任何凭据。

标准库离线复算：

```sh
replay_dir=$(mktemp -d /tmp/green-competition-replay.XXXXXX)
python3 -m zipfile -e artifacts/competition_opt_20261117.zip "$replay_dir"
python3 "$replay_dir/competition_opt_20261117/recompute_metrics_from_bundle.py"
```

完整结论以证据目录中的`REPORT_zh.md`、`COMPARISON.json`、`ASYNC_AB.json`及
`PRESERVATION_CHECK.json`为准。VIN入口编译不等于新板实时采集验收；本轮未切换服务、
未打开VIN、未覆盖部署应用或SDK。

## 整理后的存储位置

最终逐帧结果及离线复算源码保存在原始交付ZIP。展开目录保留报告、标注、构建和现有工具所用文件。
`FILES_SHA256.json`对应原始完整交付。最近一次整理的文件变动见`artifacts/CLEANUP_20261119.json`。

上一版逐帧结果在`artifacts/archive/model_position_unthrottled_20261117.zip`；
`render_evidence.py`可直接从该ZIP读取对照测量。审核源片和遮挡模拟视频移至`recordings/maixcam2/`，
原`artifacts`视频路径保留符号链接。原人工标签、模型、源片和完整ZIP内容未改变。

历史`PRESERVATION_CHECK.json`仍保留launcher子进程PID连续性未通过的结论；
文件哈希和服务状态一致不代表全部设备状态验收通过。本次整理没有连接板端。
