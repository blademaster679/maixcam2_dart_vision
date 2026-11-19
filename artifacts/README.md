# 本地验证产物

日常开发使用 `main/`、`config/`、`tests/` 和 `tools/`。录像放在 `recordings/`，本目录保存当前复核所需的结果和压缩历史资料。

| 入口 | 内容 |
| --- | --- |
| [稳定V1说明](../docs/V1_BASELINE.md) | 首次ROI覆盖修复前的V1/V6源码、配置及接口契约 |
| [ROI覆盖修复版本地归档](archive/v1_roi_coverage_7441d06_local.zip) | 原提交7441d06的完整已跟踪源码、文件哈希及接口适配，本地分支archive/v1-roi-coverage-7441d06 |
| [原基线提交检查归档](archive/v1_baseline_commit_validation_20261119.zip) | ROI覆盖修复版本的历史主机回归和ARM编译记录 |
| [31–33号基线全片复测](baseline_three_replay_20261119/REPORT_zh.md) | 同步与连续异步回放、人工评分和逐帧ZIP |
| [ROI v2板端A/B报告](roi_board_masked_ab_20261118_204000/delivery/REPORT_zh.txt) | 完整对照、用户排除记录、原始日志ZIP及[视频索引](roi_board_masked_ab_20261118_204000/delivery/index.html) |
| [ROI阶段计时](input_replay_ab_20261119/REPORT_zh.md) | 同帧提取和排序计时，附复算脚本 |
| [ROI开发回归](green_roi_coverage_v2_20261118/REPORT_zh.txt) | 关键统计和[源码补丁](green_roi_coverage_v2_20261118/roi_selection_fix.patch)。完整图表见下方ZIP |
| [动态遮挡回放](masked_replay_20261118/REPORT_zh.md)与[31号片段复核](clip31_32_36_inspection_20261118/REPORT_zh.md) | 前一轮回放基准、冻结人审标签、失败截图及可复算日志 |
| [遮挡素材核验](competition_mask_sim_20261117/README_zh.txt) | 遮罩、输入哈希和人工目标避让检查 |
| [训练交接](training_handoff_20261111/)与[V6接手资料](v6_takeover_20261113/) | 训练说明、人工标注和排除记录 |

`roi_coverage_fix_20261118_171731/arm-final/` 和 `roi_coverage_v2_20261118_184816/arm/` 保存两版冻结 ARM 构建。另保留原片基线报告、构建依赖与共用工具需要的输入。ROI A/B 的 `videos/` 是指向 `delivery/videos/` 的兼容链接。

## 恢复历史资料

- [11月17日原片对照ZIP](competition_opt_20261117.zip)保存完整逐帧结果。临时解压后执行包里的 `recompute_metrics_from_bundle.py`。
- [ROI首版](archive/green_roi_coverage_fix_20261118.zip)、[ROI v2初版](archive/green_roi_coverage_v2_20261118.zip)和[人工复核后的ROI v2](archive/green_roi_coverage_v2_20261118_reviewed.zip)是原样保留的交付包。展开目录保留当前引用的文件。
- [旧测试和代码归档](archive/legacy_workspace_tests_20261119.zip)保存早期实验报告、源码快照、诊断日志及构建记录。归档中的 `ARCHIVED_SHA256.json` 可校验内容。
- [旧H.264恢复包](archive/recording_h264_recovery_20261119.zip)含16份旧录制码流的差分。对应 MP4 都保留在原拍摄目录。在项目根目录运行以下命令可恢复25号原始码流。省去 `--clip 25` 可列出所有可恢复录像。

```sh
restore_dir=$(mktemp -d /tmp/green-recording-restore.XXXXXX)
python3 -m zipfile -e artifacts/archive/recording_h264_recovery_20261119.zip "$restore_dir"
python3 "$restore_dir/restore.py" artifacts/archive/recording_h264_recovery_20261119.zip --clip 25
```

恢复脚本使用 `ffmpeg` 与 `rsync`，先校验 MP4，再逐字节校验恢复结果。其他历史资料见 [archive/README_zh.txt](archive/README_zh.txt)。

[2026-11-19清理清单](CLEANUP_20261119.json)记录删除、归档、恢复来源和空间变化。[上一轮清理](CLEANUP_20261117.json)仍可查询。

## 后续保留规则

1. 每轮保留一份正式结论、人工标签、源数据哈希和可复算的压缩日志。临时构建、展开结果和诊断中间文件放在 `/tmp/`。
2. 原始录像、人工审核和排除记录、训练权重及唯一训练数据需保留。删除重复封装前验证备份能恢复原始内容。
3. 完整交付ZIP按原哈希归档。需要查看历史资料时解压到独立目录。当前 `build/` 内的 ARM 构建依赖继续保留。
4. 归档只选明确依赖和证据文件。设备认证和凭据留在原配置目录。
