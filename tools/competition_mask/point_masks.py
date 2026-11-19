"""Bidirectional optical-flow placement from visually identified sign locations.

Only used to edit simulation videos. No predicted point becomes a target label.
"""
from pathlib import Path
import argparse,collections,json,math
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/competition_mask_sim_20261117';STEP=15
def prepare(clip):
 source=ROOT/f'artifacts/full180_v6_20261117/inputs/clip{clip}.mp4'
 cap=cv2.VideoCapture(str(source));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));frames=list(range(0,total,STEP))
 shape=(len(frames),380,672);cache=OUT/'cache';cache.mkdir(exist_ok=True)
 if all((cache/f'clip{clip}_{name}.u8').exists() and (cache/f'clip{clip}_{name}.u8').stat().st_size==math.prod(shape) for name in ('gray','green')):
  cap.release()
  return total,np.memmap(cache/f'clip{clip}_gray.u8',np.uint8,mode='r',shape=shape),np.memmap(cache/f'clip{clip}_green.u8',np.uint8,mode='r',shape=shape)
 gray=np.memmap(cache/f'clip{clip}_gray.u8',np.uint8,mode='w+',shape=shape)
 green=np.memmap(cache/f'clip{clip}_green.u8',np.uint8,mode='w+',shape=shape)
 for frame in range(total):
  assert cap.grab()
  if frame%STEP:continue
  ok,bgr=cap.retrieve();assert ok;k=frame//STEP
  gray[k]=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(672,380))
  b,g,r=[x.astype(np.float32) for x in cv2.split(bgr)]
  excess=np.maximum(g-np.maximum(r,b),0);contrast=np.maximum(g-cv2.GaussianBlur(g,(0,0),5),0)
  score=np.clip(np.sqrt(excess*contrast)*2,0,255).astype(np.uint8)
  green[k]=score.reshape(380,2,672,2).max(axis=(1,3))
 cap.release();gray.flush();green.flush()
 return total,gray,green
def background_motion(clip,gray):
 path=OUT/'cache'/f'clip{clip}_motion.npy'
 if path.exists():return np.load(path,mmap_mode='r')
 motion=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(gray)-1,300,4));motion[:]=np.nan
 for k in range(len(gray)-1):
  points=cv2.goodFeaturesToTrack(gray[k],300,.008,7)
  if points is None:continue
  forward,status,err=cv2.calcOpticalFlowPyrLK(gray[k],gray[k+1],points,None,winSize=(21,21),maxLevel=3)
  back,back_status,_=cv2.calcOpticalFlowPyrLK(gray[k+1],gray[k],forward,None,winSize=(21,21),maxLevel=3)
  keep=(status[:,0]>0)&(back_status[:,0]>0)&(err[:,0]<35)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<2.5)
  rows=np.hstack((points[keep,0],forward[keep,0]));motion[k,:len(rows)]=rows
 motion.flush();return motion
def project(motion,prev,k,point):
 pairs=motion[min(prev,k)];pairs=pairs[np.isfinite(pairs[:,0])]
 if len(pairs)<5:return None
 source=pairs[:,:2] if k>prev else pairs[:,2:];dest=pairs[:,2:] if k>prev else pairs[:,:2]
 distances=np.linalg.norm(source-point,axis=1);nearest=np.argsort(distances)[:30]
 matrix,inliers=cv2.estimateAffinePartial2D(source[nearest],dest[nearest],method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=500)
 if matrix is None or inliers.sum()<5:return None
 result=matrix[:,:2]@point+matrix[:,2]
 if np.linalg.norm(result-point)>200:return None
 return result.astype(np.float32)
def snap(green,point,radius=5):
 x,y=point;x0=max(0,round(x)-radius);y0=max(0,round(y)-radius)
 x1=min(672,round(x)+radius+1);y1=min(380,round(y)+radius+1)
 if x1<=x0 or y1<=y0:return point,0
 patch=green[y0:y1,x0:x1];iy,ix=np.unravel_index(patch.argmax(),patch.shape);value=float(patch[iy,ix])
 # Compact weighted neighborhood avoids jumping to the far edge of a glyph.
 a=max(0,ix-1);b=max(0,iy-1);small=patch[b:iy+2,a:ix+2].astype(float)
 weights=np.maximum(small-value*.65,0);ys,xs=np.indices(small.shape);total=weights.sum()
 return np.array([x0+a+(weights*xs).sum()/total,y0+b+(weights*ys).sum()/total],np.float32) if total else np.array([x0+ix,y0+iy],np.float32),value
def run(clip):
 total,gray,green=prepare(clip);motion=background_motion(clip,gray);seeds=[]
 white=None
 source=json.loads((ROOT/'artifacts/background_fp_inspection_20261117/VISUAL_CAUSE_ASSESSMENT.json').read_text())
 for s in source['frames']:
  if s['clip']==clip and s['visual_category']!='top_edge_clipped_round_green_light':
   seeds.append({'frame':s['frame'],'x':s['view_center'][0],'y':s['view_center'][1],'category':s['visual_category']})
 if clip==31:seeds += [{'frame':3690,'x':1299.7,'y':143.8,'category':'wall_egress_pictogram'},
                      {'frame':7155,'x':739.9,'y':158.4,'category':'rear_door_marker'}]
 extra=OUT/f'manual_seeds_clip{clip}.json'
 if extra.exists():seeds+=json.loads(extra.read_text())
 points=collections.defaultdict(list);ranges=[]
 for sid,seed in enumerate(seeds):
  if seed.get('white_refinement') and white is None:
   white=np.stack([cv2.subtract(g,cv2.GaussianBlur(g,(0,0),2)) for g in gray])
  start=seed['frame']//STEP;p0,strength=snap(green[start],np.array([seed['x']/2,seed['y']/2],np.float32),6)
  if strength<25:p0=np.array([seed['x']/2,seed['y']/2],np.float32)
  points[start].append({'x':float(p0[0]*2),'y':float(p0[1]*2),'seed':sid,'category':seed['category'],'score':strength,'placement':'visual_seed'})
  covered=[start];threshold=max(25,strength*.2)
  for direction in (-1,1):
   prev=start;point=p0;misses=0
   for k in range(start+direction,len(gray) if direction>0 else -1,direction):
    p=project(motion,prev,k,point)
    if p is None:break
    if not (0<=p[0]<672 and 0<=p[1]<380):break
    refined,value=snap(green[k],p,6)
    # The visually identified far door light becomes white at subpixel scale.
    # A compact bright spot may refine this editing anchor, never target truth.
    if seed.get('white_refinement') and value<threshold:
     bright,bv=snap(white[k],p,4)
     bx,by=np.rint(bright).astype(int)
     if bv>=18 and 1<=bx<671 and 1<=by<379:
      patch=white[k,max(0,by-4):by+5,max(0,bx-4):bx+5]
      if np.count_nonzero(patch>bv*.5)<=12:refined,value=bright,max(bv,threshold)
    if value>=threshold:
     p=refined;misses=0;covered.append(k)
    else:misses+=1
    if misses>seed.get('max_missed_samples',120):break
    points[k].append({'x':float(p[0]*2),'y':float(p[1]*2),'seed':sid,'category':seed['category'],'score':value,
     'placement':'color_refined_scene_motion' if value>=threshold else 'scene_motion_projection'})
    point=p;prev=k
  ranges.append({'seed':seed,'start':min(covered)*STEP,'end':max(covered)*STEP,'observed_samples':len(covered)})
  print('clip',clip,'seed',sid,'range',ranges[-1],flush=True)
 # Collapse repeated anchors following the same visible marker.
 samples={}
 for k,ps in sorted(points.items()):
  clusters=[]
  for p in sorted(ps,key=lambda p:-p['score']):
   matching=[g for g in clusters if math.hypot(g[0]['x']-p['x'],g[0]['y']-p['y'])<18]
   (matching[0] if matching else clusters.append([]) or clusters[-1]).append(p)
  samples[str(k*STEP)]=[{'x':float(np.median([p['x'] for p in group])),'y':float(np.median([p['y'] for p in group])),
   'seeds':sorted({p['seed'] for p in group}),'categories':sorted({p['category'] for p in group}),
   'radius':22 if any('wall_' in p['category'] or 'other_doorway' in p['category'] for p in group) else 15} for group in clusters]
 result={'clip':clip,'frames':total,'step':STEP,'seeds':seeds,'ranges':ranges,'samples':samples,
  'purpose':'offline simulated background masks only; not detector logic or truth',
  'geometry_method':'local affine from background optical-flow correspondences, color refinement when present; up to10s projected mask placement when dim',
  'source':f'artifacts/full180_v6_20261117/inputs/clip{clip}.mp4'}
 (OUT/f'point_masks_clip{clip}.json').write_text(json.dumps(result,indent=2)+'\n')
 print('DONE',clip,'samples_with_masks',len(samples),'/',len(gray),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('clip',type=int,choices=(31,32,33));a=p.parse_args();cv2.setNumThreads(1);run(a.clip)
