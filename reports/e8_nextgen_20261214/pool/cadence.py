"""Render directly from logged retirement times. No model of engine utilization."""
from pathlib import Path
import json
from statistics import mean
here=Path(__file__).resolve().parent
read=lambda f:json.loads((here/f).read_text())
meas=read('MEASUREMENTS.json')
allseries={k:read(k+'-n8-analysis.json') for k in ('late','early','p16')}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="850" viewBox="0 0 1240 850" font-family="Segoe UI, sans-serif"><rect width="100%" height="100%" fill="#f7fafb"/>']
def text(x,y,s,size=14,w=400,c='#102f44',a='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{size}" fill="{c}" font-weight="{w}">{s}</text>')
def rect(x,y,width,height,c,t=''):
    svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="1" fill="{c}"><title>{t}</title></rect>')
text(40,40,'E8    /    Eight-strip cadence',27,700)
text(40,66,'Ascend 950PR   ·   One Cube and two vector cores   ·   Model ticks   ·   16 × 256 BF16 per strip',16)
text(40,111,'Mean time between final label VFs',19,600)
text(40,134,'Ten lane intervals ending at strips 2–6. Segments group reported VF durations by function.',14)
pal=['#446491','#007d71','#d58d2d','#854b91','#abbcc6']
def bands(m):
    return [sum(v for k,v in m.items() if k.startswith('Normalize') or k in ['SigmaPackVF','QuerySoAVF','SnapshotVF']),m['CanonicalVF'],sum(m.get(k,0) for k in ['MipsVF','PackVF','SelectVF']),m['RestoreVF']+m['LookupVF'],m['outside']]
bars={'Wave 6':[2622.6,929.6,4512.8,4399.2,809.8]}
names={'late':'Direct · late','early':'Direct · early','p16':'Projection'}
for k,s in allseries.items():bars[names[k]]=bands(s['mean_vf'])
for i,(k,values) in enumerate(bars.items()):
    x,y=180,154+i*36
    text(40,y+19,k,15,600)
    for v,c in zip(values,pal):
        width=v/15
        rect(x,y,width,27,c,f'{v:,.1f} ticks')
        if width>49:text(x+width/2,y+18,f'{v:,.0f}',13,600,'#ffffff' if c in [pal[0],pal[1],pal[3]] else '#102f44','middle')
        x+=width
    text(1190,y+19,f'{sum(values):,.1f}',15,600,a='end')
for x,l,c in zip([40,329,528,786,1030],['Snapshot, norm and layout','Canonical sort','Search or pack + select','Restore and label','Outside VFs'],pal):
    rect(x,310,13,13,c)
    text(x+21,322,l)
text(40,375,'Retirement events by strip',19,600)
text(40,397,'Each mark is one event, measured from the first role start in its own FULLLOG run. The two AIVs run concurrently.')
for t in range(0,120001,20000):
    x=180+t/120
    rect(x,428,1,351,'#d7e2e8')
    text(x,422,f'{t//1000}k',13,500,a='middle')
for i,(k,s) in enumerate(allseries.items()):
    y=454+117*i
    text(40,y,names[k],15,600)
    start=min(r['start'] for r in meas[k]['trace']['8']['roles'])
    c=s['cube']
    for dy,key,events,col in [(0,'R',c['rotation'],pal[0]),(22,'Q',[max(a[0],b[0]) for a,b in zip(*[lane['q'] for lane in s['lanes']])],pal[1]),(44,'P',c['projection'],pal[2]),(66,'Labels',s['paired_labels'],pal[3])]:
        if not events:continue
        text(164,y+dy,key,13,600,a='end')
        rect(180,y+dy-5,1000,1,'#d7e2e8')
        for j,t in enumerate(events):
            x=180+(t-start)/120
            rect(x-2,y+dy-13,4,16,col,f'{key}{j} at {t-start:,}')
            if key=='Labels':text(x+5,y+dy,str(j),12,500)
text(40,805,'R = rotation FIX to UB     ·     Q = later of the two L1 writes     ·     P = score FIX to UB     ·     Labels = later of the two label writes',14,600)
text(40,829,'The final projection drains without another rotation, shortening its last label interval. Use LOGOFF runs to compare marginal cost.',14)
svg.append('</svg>')
(here/'CADENCE.svg').write_text('\n'.join(svg),encoding='utf-8')
