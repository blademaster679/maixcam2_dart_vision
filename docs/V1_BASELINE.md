# 稳定 V1 绿灯中心基线

当前主线采用 **首次 ROI 覆盖修复前的 V1 + V6 模型**，并包含已适配的源帧调度、像素观测和无状态 RGB 候选接口。

<!-- 更正开始 2026-12-26 -->
原文：当前主线采用首次 ROI 覆盖修复前的 V1 + V6 模型，并包含已适配的源帧调度、像素观测和无状态 RGB 候选接口。
更正：本页记录的是所选基线的定义，不是当前工作树已与它匹配的证明。本次说明修订前核对时，当前仓库 `main` 位于 `1d010fb`、工作树干净；`python3 tools/check_v1_baseline.py` 显示 27 项源码中 12 项 SHA 不符，另有 `config/green_detector_full180_competition.conf` 配置 SHA 不符，清单所列两项测试源码哈希匹配。该检查只说明当前检出内容不匹配清单，不判定是哪一完整算法版本，也不能证明 ROI 覆盖修复版已取代修复前版本。D 盘 `D:/Developer/RoboMaster/仿真/flight/飞行器仿真_最新工作与历史报告_20261212/备份信息/交付包差异/043/green_roi_coverage_fix_20261118/before_sources.zip` 与清单中 8 个修复前快照成员哈希全匹配；它只定位修复前源码快照，不是完整 ROI 修复版归档。完整归档、旧分支和 V2 工作区归档仍未在当前工作树/Git 对象中定位。
证据：`config/baselines/v1.json`；`tools/check_v1_baseline.py:27-52`；D 盘 `D:/Developer/RoboMaster/仿真/flight/飞行器仿真_最新工作与历史报告_20261212/备份信息/交付包差异/043/green_roi_coverage_fix_20261118/before_sources.zip`（8/8 成员哈希匹配）；`README.md:5-9`。
<!-- 更正结束 -->

算法回退依据是 2026-11-18 首次 ROI 覆盖修复交付中的 `before_sources.zip`。修复前的 8 文件哈希已核对，ROI 算法恢复对应源码，后续观测接口独立保留。原始包位于本地 `artifacts/archive/green_roi_coverage_fix_20261118.zip`，相关修复前板端构建 SHA256 为 `bdc71a29bec3060bd1ece3d1af4b8ab57c6981a725512d0c319803984fdc9187`。

原 ROI 覆盖修复版及其两个接口适配对应提交 `7441d06`，完整源码归档在本地 `artifacts/archive/v1_roi_coverage_7441d06_local.zip`。本地分支 `archive/v1-roi-coverage-7441d06` 保存该版本的提交历史。V2 工作区快照继续保存在本地 `artifacts/archive/git_workspace_before_v1_20261119.zip`。

## 源码和运行配置

`config/baselines/v1.json` 记录当前稳定主线的 27 个源文件/头文件、2 个测试源码、配置和 V6 模型哈希。清单中的源码包含两个观测接口适配，其修复前算法来源另行记录。

使用 `config/green_detector_full180_competition.conf`，配置请求 1344×760、180fps 输入，绿灯处理180Hz、全图搜索30Hz、运动估计30Hz。主曝光2500μs、LCG、1x，3000μs保留回归。模型相对路径从项目根目录解析。

1. 原生 NV21 色度网格提出局部绿色峰值，最多5个候选。
2. 初次搜索采用96px ROI。独立位置已建轨时，传统ROI按有效灯尺寸的2倍限制在128–384px，无有效尺寸时采用配置下限。
3. 传统细检提供当前图像测量。模型具有关联传统测量时按尺寸8倍准备ROI，并按配置限制边长。其余模型任务使用当前搜索或跟踪ROI，网络输入固定320。
4. V6点0浮点中心可以独立建轨。同源传统中心与模型中心相距≤4px时等权融合，分歧时采用模型中心。已有新鲜模型身份时，传统测量可补充更新。
5. 模型使用一个运行任务和一个可替换待运行任务。异步结果按原源帧时间写回位置历史，身份期限100ms，预测输出受35ms及2次漏测限制。
6. 传统像素观测、模型测量、跟踪预测和最终融合分别保留来源。接口契约见像素观测说明。

V6保持5关键点结构，绿灯中心使用点0。末端Pose头U16精度修复和浮点中心适配沿用现有模型契约。模型二进制按SHA清单单独提供。

## 验证范围

当前基线的主机回归覆盖候选、ROI、模型任务、源帧、像素观测、位置融合和日志。ARM构建分别验证普通RGB应用与高帧率回放入口。

修复前V1的历史板端构建来源和回放结果位于本地 `artifacts/masked_replay_20261118/`。ROI覆盖修复版的三段回放及其准确率、覆盖率和耗时属于已归档版本的记录。当前主线的实拍相机吞吐、端到端延迟和接口适配后的识别指标需要单独测量。

## 本机检查

```sh
python3 tools/check_v1_baseline.py --require-model
cmake -S tests -B /tmp/green-v1-host -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/green-v1-host -j 4
ctest --test-dir /tmp/green-v1-host --output-on-failure
python3 tools/full180_v6/build.py --out /tmp/green-v1-arm-new
```

ARM构建输出目录需为新目录，入口读取已有匹配SDK的 `build/` flags、link模板和静态库。构建产物保留在临时目录。

[源码与配置哈希](../config/baselines/v1.json)、[像素观测说明](PIXEL_MEASUREMENT_INTERFACE.md)、[模型说明](../models/README.md)
