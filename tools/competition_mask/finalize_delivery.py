"""Freeze edited clips, original-frame correspondence, and reviewable edit evidence."""
from pathlib import Path
import hashlib,json,math,shutil,subprocess,zipfile
import cv2
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/competition_mask_sim_20261117'


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()


def pts(path):
 output=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
  '-show_entries','packet=pts','-of','csv=p=0',str(path)],text=True)
 return sorted(int(x.strip()) for x in output.splitlines() if x.strip())


def main():
 labels_path=ROOT/'artifacts/competition_opt_20261117/HUMAN_LABELS.json'
 labels=json.loads(labels_path.read_text());validation={};masks={}
 for clip in (31,32,33):
  record=json.loads((OUT/f'VIDEO_VALIDATION_clip{clip}.json').read_text())
  audit=json.loads((OUT/f'MASK_AUDIT_clip{clip}.json').read_text())
  mask_path=OUT/f'masks_clip{clip}.jsonl'
  assert sha(mask_path)==record['mask_sha256']
  assert sha(OUT/f'MASK_AUDIT_clip{clip}.json')==record['audit_sha256']
  source=ROOT/record['source'];dest=OUT/record['output']
  assert sha(source)==record['source_sha256']
  assert sha(dest)==record['output_sha256']
  before,after=pts(source),pts(dest)
  assert before==after and len(before)==record['frames_encoded_and_byte_verified']
  assert all(p==i*500 for i,p in enumerate(before)), 'Unexpected source timestamp cadence'
  rows=[json.loads(line) for line in mask_path.open()];masks[clip]=rows
  minimum=float('inf');positive=0
  for label in labels:
   if label['clip']!=clip:continue
   positive+=bool(label['targets'])
   for target in label['targets']:
    a=target['bbox']
    for region in rows[label['frame']]['regions']:
     b=region['box'];gap=math.hypot(max(a[0]-b[2],b[0]-a[2],0),max(a[1]-b[3],b[1]-a[3],0))
     minimum=min(minimum,gap)
  assert minimum>2 and audit['approved_target_overlap_count']==0
  validation[str(clip)]={'output':dest.name,'sha256':record['output_sha256'],
   'bytes':dest.stat().st_size,'frames':len(before),'exposure_us':3000 if clip==32 else 2500,
   'presentation_timestamps_identical':True,'timestamp_step':500,'time_base':'1/90000',
   'timestamp_sequence_sha256':hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest(),
   'outside_mask_decoded_yuv_unchanged':record['all_yuv_samples_outside_masks_unchanged'],
   'approved_positive_frames_checked':positive,'minimum_mask_to_approved_target_bbox_gap_px':minimum,
   'visual_anchors_covered':audit['visual_anchor_count'],
   'one_second_source_crop_review_count':len(json.loads((OUT/f'REVIEW_SAMPLES_clip{clip}.json').read_text())),
   'max_mask_area_fraction':audit['max_mask_area_fraction']}
  print('Validated timestamps and file hashes:',clip,flush=True)
 # The samples are illustrations, not target annotations or detector output.
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 figures=[]
 for clip,index in ((31,7155),(32,5400),(33,11700)):
  record=json.loads((OUT/f'VIDEO_VALIDATION_clip{clip}.json').read_text())
  canvas=Image.new('RGB',(2688,800),'#222')
  for col,(title,path) in enumerate((('ORIGINAL',ROOT/record['source']),('MASKED COPY',OUT/record['output']))):
   cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read()
   assert ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-index-1)<.01;cap.release()
   im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));canvas.paste(im,(col*1344,40))
   ImageDraw.Draw(canvas).text((col*1344+10,8),f'clip{clip} frame{index} | {title}',font=font,fill='white')
  name=f'clip{clip}_before_after.jpg';canvas.save(OUT/name,quality=95);figures.append(name)
 shutil.copyfile(labels_path,OUT/'HUMAN_LABELS_UNCHANGED.json')
 summary={'passed':True,'scope':'Offline synthetic background copies of clips31-33 only',
  'clips':validation,'total_frames':sum(x['frames'] for x in validation.values()),
  'approved_positive_frames_checked':sum(x['approved_positive_frames_checked'] for x in validation.values()),
  'human_labels_sha256':sha(labels_path),'target_labels_changed':False,
  'ground_truth_policy':'Editing anchors, optical-flow projections and interpolation are never target truth.',
  'visual_review':'Assistant reviewed source-context anchors, five-second full frames and one-second placement crops; not exhaustive human frame-by-frame approval.',
  'not_equivalent_to_real_competition_accuracy':True,'masked_board_accuracy_replay_performed':False,
  'runtime_blacklist_added':False,'model_training_performed':False}
 (OUT/'DELIVERY_VALIDATION.json').write_text(json.dumps(summary,indent=2)+'\n')
 lines=['31–33号视频：去除实验室绿色标识的模拟副本','',
 '已按用户要求，对门上方亮点、墙面疏散标识等已核对的背景干扰设置随画面移动的黑色遮罩。',
 '原视频保留；原片结果与模拟副本分开。用户提供的带HUD比赛录像仍仅作参考。','',
 '交付视频（无损H.264；帧序号从0开始）：']
 for clip,info in validation.items():
  lines.append(f"  {info['output']}：{info['exposure_us']}μs，{info['frames']}帧，{info['frames']/180:.3f}秒，{info['bytes']/1e9:.2f}GB")
 lines+=['','全部为1344×760、180fps、全范围YUV420，时间基准1/90000；没有抽帧或插帧。',
 '输出逐帧解码后的全部YUV样本，均与“原解码帧仅填黑明确遮罩”的预期结果逐字节一致。',
 '逐帧PTS与原片一致。无损文件比原有有损录像大；用于离线软件解码回放。','',
 '核验：301个既有人工批准阳性帧，遮罩均不与绿灯标注框相交；未更改人工标签。',
 '所有编辑锚点已覆盖，并做每秒一次局部画面、每5秒一次全图抽查；并非逐帧人工验收。',
 '远景门上亮点变白时补充了原图定位，修正了初版漏遮与追踪漂移。',
 '右侧门洞另有无法确认类别的小构件/反光，保留原样；并未按颜色把所有背景亮点都删除。见UNCERTAIN_BACKGROUND_REVIEW.json。',
 '背景运动预测和插值只用于放置离线遮罩，不能作绿灯位置真值。','',
 '这些副本只模拟移除指定干扰项。原场景光照、其他反射、透视和运动仍保留；黑块及边缘本身也是合成编辑。',
 '本次没有对遮挡版重新运行板端准确率统计，也没有用它们训练或增加运行时屏蔽区域。',
 '后续评估应分别列出原片和模拟片结果，不将模拟片结果等同实际比赛准确率。','',
 '查看与复核：',
 '  clip*_before_after.jpg：原片/副本的同帧对照。',
 '  masks_clip*.jsonl：每一源帧的遮罩坐标，box为左上包含、右下不包含的XYXY；坐标对齐2像素色度采样。',
 '  MASK_AUDIT_clip*.json：人工目标保护与编辑锚点覆盖核验。',
 '  VIDEO_VALIDATION_clip*.json：完整编码命令、输入/输出哈希、逐帧YUV验证。',
 '  DELIVERY_VALIDATION.json：全部PTS、文件哈希和目标间距复核。',
 '  clip*_expected_yuv_sha256.json：逐帧预期YUV哈希；并非模型预测。',
 '  FILES_SHA256.json：交付文件校验表。',
 '  reproduction/：最终使用的离线编辑脚本。',
 '  survey/：定位复核图。','',
 '可在项目根目录用 tools/competition_mask/export_lossless.py 31（或32/33）重新生成。',
 '需要FFmpeg/libx264、Python、NumPy，定位复核还使用OpenCV与Pillow；工具拒绝覆盖已有输出。',
 'metadata.zip包含脚本、遮罩与核验资料；大体积视频单独保留，不重复打包。','']
 (OUT/'README_zh.txt').write_text('\n'.join(lines))
 repro=OUT/'reproduction';repro.mkdir(exist_ok=True)
 for name in ('point_masks.py','finalize_masks.py','export_lossless.py','review_and_preview.py','finalize_delivery.py'):
  shutil.copyfile(ROOT/'tools/competition_mask'/name,repro/name)
 files=[OUT/'README_zh.txt',OUT/'MASK_PROTOCOL.json',OUT/'DELIVERY_VALIDATION.json',OUT/'HUMAN_LABELS_UNCHANGED.json',
        OUT/'UNCERTAIN_BACKGROUND_REVIEW.json',OUT/'OTHER_MARKER_CANDIDATES.json',OUT/'survey/other_markers_closeup.png']
 for pattern in ('clip*_competition_masked.mp4','masks_clip*.jsonl','MASK_AUDIT_clip*.json','VIDEO_VALIDATION_clip*.json',
                 'clip*_expected_yuv_sha256.json','clip*_before_after.jpg','manual_seeds_clip*.json','point_masks_clip*.json',
                 'REVIEW_SAMPLES_clip*.json','reproduction/*.py','survey/*final_masks*','survey/*one_second*'):
  files.extend(sorted(OUT.glob(pattern)))
 manifest={str(p.relative_to(OUT)):sha(p) for p in files}
 (OUT/'FILES_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
 metadata=OUT/'metadata.zip'
 with zipfile.ZipFile(metadata,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for path in files+[OUT/'FILES_SHA256.json']:
   if path.suffix!='.mp4':z.write(path,path.relative_to(OUT))
 with zipfile.ZipFile(metadata) as z:assert z.testzip() is None
 (OUT/'metadata.zip.sha256').write_text(sha(metadata)+'  metadata.zip\n')
 print('PASS:',summary['total_frames'],'frames,',summary['approved_positive_frames_checked'],'approved positive frames;',metadata,flush=True)


if __name__=='__main__':main()
