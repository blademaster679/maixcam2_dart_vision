"""Render source-based placement review and exact-frame before/after illustrations."""
from pathlib import Path
import argparse,json
import cv2
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/competition_mask_sim_20261117'
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)


def main(clip):
 masks=[json.loads(line) for line in (OUT/f'masks_clip{clip}.jsonl').open()]
 source=ROOT/f'artifacts/full180_v6_20261117/inputs/clip{clip}.mp4'
 cap=cv2.VideoCapture(str(source));tiles=[];reviewed=[]
 for frame in range(0,len(masks),180):
  if not masks[frame]['regions']:continue
  cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,bgr=cap.read();assert ok
  base=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
  for region in masks[frame]['regions']:
   x0,y0,x1,y1=region['box'];cx=(x0+x1)//2;cy=(y0+y1)//2
   left=max(0,min(1344-144,cx-72));top=max(0,min(760-104,cy-52))
   tile=Image.new('RGB',(216,194),'#222');crop=base.crop((left,top,left+144,top+104))
   draw=ImageDraw.Draw(crop);draw.rectangle((x0-left,y0-top,x1-left-1,y1-top-1),outline='#ff3333',width=1)
   tile.paste(crop.resize((216,156)),(0,38));draw=ImageDraw.Draw(tile)
   draw.text((2,1),f'{clip} frame {frame}',font=FONT,fill='white')
   draw.text((2,19),region['object'],font=FONT,fill='white');tiles.append(tile)
   reviewed.append({'frame':frame,**region})
 for page,start in enumerate(range(0,len(tiles),56)):
  canvas=Image.new('RGB',(1512,1552),'#222')
  for k,tile in enumerate(tiles[start:start+56]):canvas.paste(tile,((k%7)*216,(k//7)*194))
  canvas.save(OUT/'survey'/f'clip{clip}_one_second_review_{page}.jpg',quality=95)
 (OUT/f'REVIEW_SAMPLES_clip{clip}.json').write_text(json.dumps(reviewed,indent=2)+'\n')
 cap.release();print(clip,'placement crops',len(tiles),'pages',(len(tiles)+55)//56)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('clip',type=int,choices=(31,32,33));main(p.parse_args().clip)
