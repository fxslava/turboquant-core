"""Paired view of marginal and interior ticks derived from the verified measurements."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
data=json.loads((here/'MEASUREMENTS.json').read_text())
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="760" viewBox="0 0 1240 760" font-family="Segoe UI, sans-serif">']
def rect(x,y,w,h,fill):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}"/>')
def label(x,y,s,size=15,color='#18364a',weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')
rect(0,0,1240,760,'#f8fafc')
label(42,49,'E8 direct delivery    /    AIV optimization',29,weight=700)
label(42,78,'Ascend 950PR   ·   One Cube and two vector cores   ·   16 × 256 BF16 per strip   ·   Lower ticks are better',17)
label(42,128,'Active ticks per additional strip',20,weight=600)
label(1192,128,'LOGOFF    (N8 − N4) / 4',15,anchor='end')
pal=['#446491','#007d71','#d58d2d','#854b91','#abbcc6']
for i,(k,d) in enumerate(data.items()):
    title=k.capitalize() if i else 'Direct late'
    x,y=190,148+i*31
    c='#007d71' if i==6 else ('#203f5b' if i==0 else '#91acbf')
    label(42,y+16,title,16,weight=600 if i in (0,6) else 400)
    rect(x,y,d['marginal']/14.5,20,c)
    label(1090,y+16,f"{d['marginal']:,.2f}",16,weight=600,anchor='end')
    label(1192,y+16,f"{-d['percent_saved']:+.2f}%" if i else 'base',15,'#007d71' if i==6 else '#294860',600,'end')
    y=454+i*31
    label(42,y+16,title,16,weight=600 if i in (0,6) else 400)
    m=d['stages']
    for val,c in zip([m['snapshot']+m['norm'],m['canonical'],m['mips'],m['restore']+m['lookup'],m['outside']],pal):
        w=val/14.5
        rect(x,y,w,20,c)
        if w>=38:label(x+w/2,y+15,f'{val:,.0f}',13,'#fff' if c in pal[:2]+[pal[3]] else '#102c41',600,'middle')
        x+=w
    label(1090,y+16,f"{m['interval']:,.1f}",16,weight=600,anchor='end')
    label(1192,y+16,str(d['vfs'])+' VFs',15,anchor='end')
label(42,402,'Interior ticks per vector core',20,weight=600)
label(1192,402,'FULLLOG    Mean of ten intervals',15,anchor='end')
for x,name,c in zip([42,374,552,764,1030],['Snapshot, normalization and layout','Stable sort','SIMD20 search','Restore and lookup','Outside VFs'],pal):
    rect(x,421,14,14,c)
    label(x+22,434,name)
label(42,704,'Interior bars use intervals between final label VFs ending at strips 2–6. Within fused VFs, store retirements separate the stages.',15)
label(42,730,'Ticks include scheduling effects. The chart compares simulator runs on the same inputs and does not estimate silicon throughput.',15)
svg.append('</svg>')
(here/'COMPARISON.svg').write_text('\n'.join(svg),encoding='utf-8')
