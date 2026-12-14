"""Plot the N=4 analytical schedule as a standalone, scalable chart."""
import json
from pathlib import Path
import re
from xml.sax.saxutils import escape

here = Path(__file__).resolve().parent
result = json.loads((here/'cpm.json').read_text())['base4']
events = result['events']
ink, muted, faint = '#182F45', '#425E72', '#D9E5EB'
rot, proj, calc, lut, output, setup = '#2259A3','#7742AA','#006E69','#AE4B16','#A32757','#53687D'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="678" viewBox="0 0 1440 678" role="img">',
       '<title>Analytical schedule for four E8 strips</title>',
       '<desc>Two identical AIV schedules. Projection overlaps work on the next strip. Hatched FIX intervals signify producer credit gaps.</desc>',
       '<defs><pattern id="gap" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#FFF1C6"/><path d="M0 6L6 0" stroke="#E4B751"/></pattern></defs>',
       '<rect width="1440" height="678" fill="white"/>']


def label(x,y,s,size=15,color=ink,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Segoe UI,Arial,sans-serif" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(s)}</text>')


def rect(x,y,w,h,fill,title=''):
    svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"><title>{escape(title)}</title></rect>')


def left(t):
    return 183 + t*0.039


label(33,41,'E8   /   Four-strip schedule',28,ink,700)
label(1408,39,'MAX-PLUS   •   ANALYTICAL CYCLES',16,muted,600,'end')
label(33,71,'One AIC and two symmetric AIVs. The base case ends at 30,977 cycles. No device timing is shown.',17,muted)
for x,col,title in [(33,setup,'Setup / input'),(206,rot,'Rotation'),(357,proj,'Projection / select'),
                    (575,calc,'Normalize / pack'),(795,lut,'Restore / label'),(1001,output,'GM output'),(1177,'url(#gap)','FIX waits for both readers')]:
    rect(x,96,17,14,col)
    label(x+24,109,title,15)
tracks = [('MTE2','AIC   MTE2'),('MTE1','AIC   MTE1'),('M','AIC   Cube'),('FIX','AIC   Fixpipe'),
          ('input0','AIV0   MTE2'),('V0','AIV0   Vector'),('MTE3.0','AIV0   MTE3'),
          ('input1','AIV1   MTE2'),('V1','AIV1   Vector'),('MTE3.1','AIV1   MTE3')]
ypos = {pipe:166+i*40 for i,(pipe,_) in enumerate(tracks)}
for pipe,desc in tracks:
    y = ypos[pipe]
    label(33,y+18,desc,16,ink,600)
    rect(183,y,1208.1,26,'#F1F6F9')
for t in range(0,32000,2500):
    label(left(t),148,format(t,','),13,muted,400,'middle')
    rect(left(t),155,1,405,faint)
previous = 0
for key,obj in events.items():
    pipe,a,b = obj['pipe'],obj['start'],obj['end']
    if pipe not in ypos or b==a:
        continue
    y = ypos[pipe]
    if pipe=='FIX':
        k = key[3:]
        last = 3 if k.startswith('R') else 0
        ready = max(previous, events[f'm{k}.{last}']['end']+30)
        if ready<a:
            rect(left(ready),y,(a-ready)*.039,26,'url(#gap)',f'Credit gap {a-ready} cycles')
        previous = b
        label(left((a+b)/2),y-2,k,12,ink,600,'middle')
    col = proj if 'P' in key or key.startswith('q') else rot
    caption = ''
    if key.startswith(('pi','x','weight','tables')):
        col = setup
    if key.startswith(('norm','prep','select','codec')):
        caption = re.search(r'[PR]\d',key)[0]
        if key.startswith('codec'):
            col = lut
        if key.startswith(('norm','prep')):
            col = calc
    if key.startswith('out'):
        col = output
    width = (b-a)*.039
    rect(left(a),y,max(.7,width-.65),26,col,f'{key}  [{a}, {b})   {b-a} cycles')
    if caption and width>32:
        label(left((a+b)/2),y+18,caption,13,'white',600,'middle')
rect(33,572,1375,1,faint)
label(33,604,'R0 → R1 → P0 → R2 → P1 → R3 → P2 → P3',19,ink,700)
label(33,632,'P0 lands at cycle 9,054 while both AIVs normalize R1. They start selecting P0 at 12,369, then free the landing for R2 before coding labels.',16,muted)
label(33,657,'The hatched intervals delay the producer. With equal lane budgets they leave no late READY on the AIV path after R0.',16,muted)
svg.append('</svg>')
(here/'schedule.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')
