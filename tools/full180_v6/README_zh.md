# 原生回放与ARM构建共用工具

本目录现在保留当前比赛版本仍使用的公共实现：`board_full_replay.cpp`、`range_lut.hpp`、`build.py`、`analyze.py`、严格SSH辅助及按SHA获取/上传输入的脚本。

当前算法及调度见 [比赛优化说明](../competition_opt/README_zh.md)。原“约33ms提交一次模型、模型仅确认传统身份”的实验已经结束，不是当前比赛配置。

```sh
python3 tools/full180_v6/build.py --out /tmp/green-full180-new-build
```

输出目录必须不存在。构建从根目录 `build/` 读取匹配SDK的flags/link模板及静态库，并重编译当前业务源码，不链接陈旧的main/libmain.a。不要删除这些构建依赖。

`analyze.py`的公共函数由当前评估脚本导入；独立命令用于原批次解压后的目录：

```sh
python3 tools/full180_v6/analyze.py --root /tmp/restored/full180_v6_20261117
```

原完整结果在 `artifacts/archive/full180_v6_20261117.zip`。根目录下同名展开目录只保留输入清单、报告及视频兼容链接，不能直接当成完整旧批次复算。

31/33为2500μs，32为3000μs，必须使用人工审核对应的准确编码版本。源片现保存在 `recordings/maixcam2/replay_sources_20261117/`；旧路径链接仍有效。`fetch_inputs.py`读取保留的V6协议，`stage_inputs.py`沿用既有严格SSH认证；IP与远端目录须在新测试前核实，旧脚本不能视为当前设备状态查询。
