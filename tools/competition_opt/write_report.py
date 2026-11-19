"""Write the measured report only after complete scoring and preservation checks."""
from pathlib import Path
import json,statistics
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/competition_opt_20261117'
def read(name):return json.loads((OUT/name).read_text())
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def val(x):return '—' if x is None else f'{x:.2f}'
def rate(d,k):
 v=d[k]['trials'];return f"{statistics.mean(v):.1f} ({min(v):.1f}–{max(v):.1f})"
m=read('METRICS.json');c=read('COMPARISON.json');a=read('ASYNC_AB.json')
review=read('ASYNC_REVIEW_METRICS.json');f=read('FUSION_DIAGNOSTICS.json');p=read('PRESERVATION_CHECK.json')
performance_accuracy=read('PERFORMANCE_WINDOW_ACCURACY.json')
assert m['complete'] and c['complete'] and a['complete'] and p['verification_complete']
lines=['# 比赛场景绿灯识别优化：代码与板端验证','',
'2026-11-17。测试板10.104.119.1 / maixcam2-e1fa，MaixPy 4.12.5。最终独立目录为`/root/green_competition_opt3_20261117`。未修改部署应用、SDK、启动配置或服务；未重训模型。','',
'用户确认比赛录像没有无叠加原片，仅作场景参考。实际比赛以小绿灯捕获、靠近时尺度变化、中心稳定和低延迟为主要目标。疏散标识及门上绿色标识保留为场外压力案例，未为它们增加模型分类分支、语义过滤器、ROI黑名单或额外建轨等待。','',
'## 已实现的变化','',
'- 传统跟踪ROI从灯直径12倍缩至2倍，保留128–384px边长界限。有关联传统尺寸时，模型ROI独立按8倍、128–384px准备；搜索且没有传统观测时沿用候选ROI（可为96px），建轨后未知尺寸ROI至少128px。网络仍为320。近景传统检测减少无关像素。',
'- 有新鲜位置观测的轨迹不再周期性做全图候选搜索；漏测或失轨时恢复搜索。',
'- 同一源帧的传统和模型中心相距不超过4px时等权融合；分歧时使用模型中心。模型可独立建轨，传统可在新鲜模型身份下补充位置更新。',
'- 一次模型漏测保留尚未过期的身份，不刷新其源时间；身份100ms、预测35ms和2次漏测预算保持。预测不能累计确认命中。',
'- 普通新帧只推进一次位置滤波；异步模型回填只重算源帧及其后缀。相同ROI复用已拥有的RGB数据，采集缓冲复用不会改写NPU输入。',
'- 原始传统测量、原始模型测量、跟踪预测和最终输出继续分开。新增`position_measurement_fused`说明最后一次位置观测是否由同源测量融合，输出仍可能是显式标记的预测。','',
'使用`config/green_detector_full180_competition.conf`的独立高帧率入口；默认配置未切换。V6模型、U16关键点头、点0浮点输出、SDK预处理/DFL/NMS、阈值和五关键点张量结构不变。仍为一个运行任务和一个可替换待运行任务，0ms提交间隔不等于每帧180Hz推理。','',
'## 同输入板端异步速度对照','',
'每组90帧缓存循环20秒，新旧程序各重复两次，交错运行。31/33号取30秒处，32号取20秒处。表内为均值（两次范围）。源图约180Hz送入，摄像头采集和软件视频解码不在计时内。','',
'| 视频 / 曝光 | 旧视觉处理Hz | 新视觉处理Hz | 旧模型结果Hz | 新模型结果Hz |',
'|---|---:|---:|---:|---:|']
for clip,exposure in [('31',2500),('32',3000),('33',2500)]:
 b=a['summary'][clip]['baseline'];n=a['summary'][clip]['optimized']
 lines.append(f"| {clip} / {exposure}μs | {rate(b,'processed_hz')} | {rate(n,'processed_hz')} | {rate(b,'model_result_hz')} | {rate(n,'model_result_hz')} |")
lines+=['','| 视频 | 旧当前帧位置观测Hz | 新当前帧位置观测Hz | 旧模型位置实际写入Hz | 新模型位置实际写入Hz |','|---|---:|---:|---:|---:|']
for clip in ('31','32','33'):
 b=a['summary'][clip]['baseline'];n=a['summary'][clip]['optimized']
 lines.append(f"| {clip} | {rate(b,'current_position_observation_hz')} | {rate(n,'current_position_observation_hz')} | {rate(b,'model_position_applied_hz')} | {rate(n,'model_position_applied_hz')} |")
lines+=['','“模型结果”含拒绝应用的结果；“位置观测/写入”含候选建轨，均不等于识别正确。每次运行的任务替换、漏帧和拒绝计数见ASYNC_AB.json及原始business.json。','',
'| 视频 | 旧输出所用处理帧年龄P95 ms（两次） | 新输出所用处理帧年龄P95 ms（两次） | 新有效输出的位置测量年龄P95 ms（两次） |','|---|---|---|---|']
for clip in ('31','32','33'):
 cells=[]
 for variant,field in [('baseline','output_processed_frame_age_ms'),('optimized','output_processed_frame_age_ms'),('optimized','valid_output_measurement_age_ms')]:
  prefix='async_'+('before_' if variant=='baseline' else '')
  cells.append(' / '.join(val(a['jobs'][prefix+repeat+'clip'+clip][field]['p95']) for repeat in ('','repeat_')))
 lines.append('| '+clip+' | '+' | '.join(cells)+' |')
lines+=['','处理帧年龄与位置测量年龄含义不同：前者是输出时距最后已处理图像的时间，后者是距最后真实位置测量的时间。表中无有效样本时显示“—”。约180Hz预测输出不是180Hz识别。','',
'## 全部源帧的同步参考回归','',
'完整处理31–33号39,957帧，步长1；人工标签463帧，来源、批准状态、源SHA及排除记录冻结。2500μs为31/33号，3000μs为32号。模型在此回放中没有异步延迟，因此以下是参考回归精度，不能称为实时比赛准确率。','',
'命中容差=max(4px,标注框最长边/2)，另列严格4px。旧版为上一轮已实现模型独立位置、0ms提交的版本，不是更早的33ms身份确认版本。','',
'| 曝光 | 旧命中 | 新命中 | 旧严格4px | 新严格4px | 旧阴性误报 | 新阴性误报 |','|---|---:|---:|---:|---:|---:|---:|']
for e in ('2500','3000'):
 b=c['exposures'][e]['before'];n=c['exposures'][e]['after']
 lines.append(f"| {e}μs | {b['hits']}/{b['positive']} ({pct(b['recall'])}) | {n['hits']}/{n['positive']} ({pct(n['recall'])}) | {b['strict4px_hits']}/{b['positive']} | {n['strict4px_hits']}/{n['positive']} | {b['negative_false_positives']}/{b['negative']} | {n['negative_false_positives']}/{n['negative']} |")
lines+=['','| 曝光 | 旧各自命中误差P95 px | 新各自命中误差P95 px | 两版共同命中帧数 | 共同帧旧/新误差P95 px |','|---|---:|---:|---:|---:|']
for e in ('2500','3000'):
 b=c['exposures'][e]['before'];n=c['exposures'][e]['after'];q=f['paired_final_errors'][e]
 lines.append(f"| {e}μs | {val(b['matched_error_p95'])} | {val(n['matched_error_p95'])} | {q['same_both_hit_frame_count']} | {val(q['before_error']['p95'])} / {val(q['after_error']['p95'])} |")
lines+=['','各自命中集合可能不同，因此同时给出共同命中帧的配对误差。原始中心融合子集见FUSION_DIAGNOSTICS.json，不将该筛选子集当作全视频召回。','',
'| 曝光 | 恢复旧漏检 | 新增漏检 | 消除旧误报 | 新增误报 |','|---|---:|---:|---:|---:|']
for e in ('2500','3000'):
 d=c['paired_changes'].get(e,{})
 lines.append('| '+e+'μs | '+' | '.join(str(len(d.get(k,[]))) for k in ('recovered_positive','lost_positive','removed_false_positive','new_false_positive'))+' |')
lines+=['','实验室标识仍计入上表，没有删除误报标签。素材曾参与训练/验证，属于回归集；不同曝光的场景组成不同，不能据此判断曝光的因果优劣。','',
'已复核的回退案例：31号3690帧，真实绿灯中心约(657.2,9.5)，新输出约(1299.7,143.8)，对应墙上的疏散图标；7155帧真实绿灯约(595.5,371.1)，新输出约(739.9,158.4)，对应远门上方小亮点，其文字无法辨认。见[evidence/partial_wrong_target_diagnostic.jpg](evidence/partial_wrong_target_diagnostic.jpg)。这证明目标保持更持续也会延长错误身份，不能将这类错锁解释为中心滤波变精确。按用户比赛范围保留证据和扣分，不增加针对这两个背景位置的专用过滤。','',
'## 实际异步输出的定向准确率诊断','',
'沿用先前冻结的六个困难/切换窗口，共10个不同人工标注帧。每窗口循环5秒，实际送入的启动阶段与循环接缝帧均计入。将输出与当时最新输入图像的标签对齐；没有插值、没有把旧模型源图标签冒充当前真值。送帧跳过的时隙单独记录，新旧分母可能略有不同。重复实例不增加人工样本量，且仍有帧区间内的时间偏差。','',
'| 曝光 | 旧阳性命中实例 | 新阳性命中实例 | 旧阴性误报实例 | 新阴性误报实例 |','|---|---:|---:|---:|---:|']
for e in ('2500','3000'):
 b=review['exposures'][e]['before']['counts_repeated_instances'];n=review['exposures'][e]['after']['counts_repeated_instances']
 lines.append(f"| {e}μs | {b['hits']}/{b['positive']} | {n['hits']}/{n['positive']} | {b['negative_false_positives']}/{b['negative']} | {n['negative_false_positives']}/{n['negative']} |")
lines+=['','这不是全视频实时准确率。详细无效原因（轨迹未确认、身份过期、35ms年龄或2次漏测预算）见ASYNC_REVIEW_METRICS.json。','',
'额外核对预先选定的20秒性能窗口内已有人工标签。31号含2个阳性帧，33号含1个阳性帧；32号性能窗口没有人工标签，不报告该窗口识别准确率。下表合并两次运行的重复实例，仅作为时效改进是否产生正确输出的诊断。','',
'| 性能窗口 | 不同人工阳性帧数 | 旧命中重复实例 | 新命中重复实例 |','|---|---:|---:|---:|']
for clip in ('31','33'):
 d=performance_accuracy['summary'][clip];b=d['baseline']['counts_repeated_instances'];n=d['optimized']['counts_repeated_instances']
 lines.append(f"| {clip} | {len(d['optimized']['distinct_human_frames'])} | {b['hits']}/{b['positive']} | {n['hits']}/{n['positive']} |")
lines+=['','33号唯一人工帧5400位于缓存起点，每轮紧接5489帧，造成输入位置跳回；输出在新图被处理前仍基于旧源帧。此处全部循环实例照常计分，没有剔除接缝失败。两处诊断窗口可能包含同一个人工帧，不可合并为更多独立真值。详见PERFORMANCE_WINDOW_ACCURACY.json。','',
'## 剩余问题与后续边界','',
'完整回放的失败分解如下；ROI包含中心不等于完整包含灯体或足够模型上下文。','',
'| 失败类别 | 2500μs | 3000μs |','|---|---:|---:|']
names={'negative_false_positive':'阴性误报','no_current_model_invocation':'当前帧未调用模型','model_roi_missed_target':'模型ROI未覆盖目标中心',
 'model_rejected_inside_roi':'ROI内有中心但模型无有效结果','model_selected_wrong_position':'模型选择错误位置',
 'model_correct_but_final_gate_invalid':'模型位置正确但最终门控无效','model_correct_but_final_position_error':'模型位置正确但滤波中心超限'}
for k,name in names.items():lines.append('| '+name+' | '+' | '.join(str(c['failure_causes'].get(e,{}).get(k,0)) for e in ('2500','3000'))+' |')
lines+=['','优先继续检查候选/ROI覆盖、目标离开画面后的重捕获和测量到达时效。现有常速度预测、帧间运动与相机运动仍需独立比赛素材验证。暂不据实验室标识误报重训模型；只有在真实比赛素材中反复出现“ROI正确、模型仍漏检/中心偏移”的人工确认样本后，再安排针对性数据训练。','',
'本轮没有覆盖1000μs等其他曝光的新回放，也没有开展新板VIN+ISP+NPU实时采集联测。其历史资料、原配置和入口保留。由于比赛原片带HUD，本轮没有可用于报告比赛准确率的独立真值。','',
'## 迭代与复核','',
'- 第一轮保留12倍传统ROI，32号有所提速，31号近景变慢；完整原始结果和源码存于iteration1。',
'- 第二轮4倍ROI增加31号有效位置观测，但输出时效仍不足；原始结果存于iteration2。两轮均在性能阶段结束，未冒充完整回归。',
'- 最终2倍ROI方案重新编译全部业务对象并执行完整测试。14项主机测试通过；ARM回放及VIN入口编译链接通过。实际运行的是视频回放，VIN入口仅编译。',
'- 24次异步测试逐条审计源帧归属、同源融合的两项原始测量、100ms身份时效、35ms/2次预测限额以及送帧/替换/消费计数，均通过。见ASYNC_PROTOCOL_VALIDATION.json。',
f"- {p['protected_file_count']}个受保护文件、服务状态、SSH主机密钥、SDK状态、三轮输入/二进制/配置哈希均核验通过，无测试进程残留。",
f"- 原进程PID连续性检查：{'通过' if p['original_processes_present'] else '未通过'}。launcher子进程PID发生变化，maixvision_server及launcher_daemon父进程未变；测试结束后只读复查仍观察到新的launcher子进程。没有查到内核OOM或launcher崩溃日志，原因未查明。未主动重启服务或修改部署来消除差异；PRESERVATION_CHECK.json保留passed=false，不能宣称所有设备状态验收通过。见LAUNCHER_RESTART_DIAGNOSTIC.json。",
'- 源码与实际测试二进制逐文件SHA对应；模型内容未改。色彩范围查表在板端穷举全部YUV组合并在真实源帧抽查等价，未改变模型预处理契约。',
'- 详细证据：COMPARISON.json、ASYNC_AB.json、ASYNC_REVIEW_METRICS.json、FUSION_DIAGNOSTICS.json、FAILURES.json、results/、evidence/、build-final/BUILD_PROVENANCE.json、PRESERVATION_CHECK.json。','',
'离线复算只需Python标准库：','',
'```sh','python3 tools/model_position/analyze.py --root artifacts/competition_opt_20261117',
'python3 tools/competition_opt/analyze_async.py --root artifacts/competition_opt_20261117',
'python3 tools/model_position/async_accuracy.py --root artifacts/competition_opt_20261117',
'python3 tools/competition_opt/fusion_diagnostics.py --root artifacts/competition_opt_20261117','```','']
summary=[]
for e in ('2500','3000'):
 b=c['exposures'][e]['before'];n=c['exposures'][e]['after']
 summary.append(f"{e}μs同步参考命中由{b['hits']}/{b['positive']}变为{n['hits']}/{n['positive']}")
lines[4:4]=['本轮已完成代码优化和独立板端验证。'+'；'.join(summary)+
 '。异步测试中仍有漏检和场外误报；该版本作为比赛场景候选配置保留，尚未完成实际比赛准确率或现场相机联测验收。','']
(OUT/'REPORT_zh.md').write_text('\n'.join(lines));print(OUT/'REPORT_zh.md')
