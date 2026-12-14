"""Recheck every passed measurement against both the frozen data and Wave 6 device output."""
from pathlib import Path
import json
import numpy as np
from run import BASE,HERE,read,verify,save,sha
wave=Path('/home/dmin/work/e8_pipeline_evolution_20261210/wave6/slot-02/rot-hybrid-host-v1/runs')
wave8,=wave.glob('strips8-rot-hybrid-logoff-*/actual')
fixtures=BASE/'fixtures'
data={}
for f in sorted((HERE/'results').glob('*/*/RESULT.json')):
    r=read(f)
    if r['status']!='PASS':continue
    lib=r['elf']
    tag=r['name']
    n=r['n']
    z=data.setdefault(tag,dict(elf=lib,primary={},trace={}))
    assert lib==z['elf']
    audit=verify(f.parent,n)
    assert audit==r['audit']
    sigma=np.fromfile(f.parent/'actual_sigma_f32.bin',np.uint32).astype(np.int64)
    delta=sigma-np.fromfile(fixtures/'sigma_f32.bin',np.uint32)[:n*16].astype(np.int64)
    audit['sigma_ulp']={str(i):int(delta[i]) for i in np.flatnonzero(delta)}
    for fn in ['actual_labels_u16.bin','actual_sigma_f32.bin']:
        assert (f.parent/fn).read_bytes()==(wave8/fn).read_bytes()[:(f.parent/fn).stat().st_size]
    r['matches_wave6_target_prefix']=True
    assert audit['bf16_diff']==audit['label_diff']==0
    assert r['outer']['shared_outer']=='PASS' and r['exit']==0
    r['audit']=audit
    r['evidence']=str(f.relative_to(HERE))
    bucket=z['trace' if r['trace'] else 'primary']
    assert n not in bucket
    bucket[n]=r
    print(tag,n,'trace' if r['trace'] else 'primary',r['active'],r['total'],audit['sigma_ulp'],[round(x,6) for x in r['phase_s'].values()][:3])
for tag,z in data.items():
    p=z['primary']
    if 8 in p:
        slope=(p[8]['active']-p[4]['active'])/4
        z.update(marginal=slope,percent_lower=100*(1-slope/13195.25),inclusive_mean=p[8]['active']/8,
                 n8_gain_percent=100*(1-p[8]['active']/126003))
        print(tag,slope,z['percent_lower'],z['inclusive_mean'],z['n8_gain_percent'])
    for n,r in z['trace'].items():
        r['trace_minus_primary_active']=r['active']-p[n]['active']
save(HERE/'MEASUREMENTS.json',data)
