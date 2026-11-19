# 共用位置准确率计算

本目录保留两项仍被比赛版本使用的标准库工具：

```sh
replay_dir=$(mktemp -d /tmp/green-position-replay.XXXXXX)
python3 -m zipfile -e artifacts/competition_opt_20261117.zip "$replay_dir"
python3 tools/model_position/analyze.py --root "$replay_dir/competition_opt_20261117"
python3 tools/model_position/async_accuracy.py --root "$replay_dir/competition_opt_20261117"
```

`analyze.py`计算逐源帧同步回归和配对变化；`async_accuracy.py`按实际送入图像的时间区间评分异步输出。两者仅使用已有人工批准标签，预测、插值、重复窗口均不增加独立真值。

原模型独立建轨实验的完整证据与源码在 `artifacts/archive/model_position_unthrottled_20261117.zip`，旧的一次性上板、绘图、探针及打包脚本已归档。复算旧实验请解压至新目录并显式传入 `--root`。

`artifacts/model_position_unthrottled_20261117/`只保留对照程序、构建来源、SDK依赖清单和报告，用于当前工具引用。当前算法及比赛范围见 [competition_opt](../competition_opt/README_zh.md)，不要继续使用旧报告中的身份失效策略作为当前实现说明。
