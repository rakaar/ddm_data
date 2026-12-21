# %% Label-free review sheets. One row per trial in the original random order.
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

here = Path(__file__).resolve().parent
cache = Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
dest = here.parents[1]/'docs/assets/results/2026-12-21/mv93_video_alignment'
dest.mkdir(exist_ok=True,parents=True)
font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'),15)
bold = ImageFont.truetype(font_manager.findfont('DejaVu Sans:weight=bold'),16)
q = pd.read_csv(here/'outputs/clip_requests.csv').query("split=='test'")
p = pd.read_csv(here/'outputs/predictions.csv',usecols=['trial','video_rt_ms'])
b = q.merge(p,on='trial',validate='1:1').sort_values('draw')
for k in range(10):
    page = Image.new('RGB',(1184,1380),'#f4f7f8')
    draw = ImageDraw.Draw(page)
    draw.rectangle((0,0,1184,53),fill='#142f42')
    for col,name in enumerate(['Scheduled sound','Exit − 50 ms','Estimated exit','Exit + 100 ms','Exit + 300 ms','Exit + 550 ms']):
        draw.text((204+col*178,26),name,'white',font=bold,anchor='mm')
    draw.text((13,26),'MV93  /  S7','white',font=bold,anchor='lm')
    for j,row in enumerate(b.iloc[10*k:10*k+10].itertuples()):
        y=59+131*j
        a=np.load(cache/f'{row.trial}.npy',mmap_mode='r')
        t=np.asarray(json.loads((cache/f'{row.trial}.json').read_text())['times'])
        draw.text((12,y+25),f'#{row.draw:02d}',font=bold,fill='#007669')
        draw.text((12,y+51),f'Trial {row.trial}',font=bold,fill='#142f42')
        draw.text((12,y+78),f'{row.video_rt_ms:.0f} ms',font=font,fill='#425969')
        for col,evt in enumerate([0,*list(row.video_rt_ms/1000+np.array([-.05,0,.1,.3,.55]))]):
            frame=a[abs(t-evt).argmin()]
            page.paste(Image.fromarray(np.clip(frame*3.25,0,255).astype('uint8')),(116+col*178,y))
    page.save(dest/f'review_{k+1:02d}.jpg',quality=92)
