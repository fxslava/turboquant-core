"""Assemble the release decision only from successful measured receipts."""
from replay import *
from collections import Counter
import gzip,os
repo=here.parents[2]
text=(here/'cpu.log').read_text()
cpu=json.loads(text[text.index('{\n  "e8_python_model"'):])
cases={}
for family in ('prefill','scatter'):
    files=repo/'golden/dumps'/family
    expected={line.split()[-1] for line in (files/'manifest.txt').read_text().splitlines() if line.startswith('tensor ')}
    assert expected=={p.name for p in files.glob('*.bin')}
    checks={k:sha(files/k) for k in sorted(expected)}
    assert all(v==cpu['native_python_fixtures'][family+'/'+k] for k,v in checks.items())
    cases[family]=checks
save(here/'FIXTURES.json',dict(sha256=cases,e8_model=cpu['e8_python_model'],torch=cpu['torch'],numpy=cpu['numpy']))
lm4={}
for suite in ('prefill_strip','prefill_nz','scatter'):
    path,=(here/'slot-01').glob(f'lm4-{suite}-*/RESULT.json')
    r=read(path)
    assert r['status']=='PASS' and r['exit']==0
    data='\n'.join(r['summary'])
    assert 'PASS ' in data
    if suite=='scatter':
        assert data.count('524288/524288')==4 and data.count('32768/32768')==2
    else:
        assert data.count('1179648/1179648')==2 and '18424/18432' in data and '8 zero-row' in data
    lm4[suite]=str(path.relative_to(here))
rows=[]
scans={}
for slot,name,active in [('slot-06','sorted',[16232,22707,34869,59341]),('slot-07','scatter',[16607,23169,35404,59232])]:
    findings=read(here/slot/'findings.json')
    assert len(findings['items'])==50 and all(x['disposition']=='false positive' for x in findings['items'])
    assert findings['raw_sha256']==sha(here/slot/'raw.json.gz')
    scans[slot]=dict(elf=findings['elf'],classification=Counter(x['basis'] for x in findings['items']))
    for n,want in zip((1,2,4,8),active):
        path,=(here/slot).glob(f'golden-{name}-{n}-*/RESULT.json')
        r=read(path)
        assert r['status']=='PASS' and r['outer']['shared_outer']=='PASS' and r['elf']==findings['elf']
        assert r['audit']['cosine']>=.995 and r['audit']['bf16_diff']==r['audit']['label_diff']==r['audit']['max_relative_l2']==r['guard_errors']==0
        assert r['scale']==([[112,-1,'0x3f805790','0x3f80578f']] if n==8 else [])
        assert r['frozen_device_bytes'] and r['active']==want and r['full_packet']==(name=='scatter')
        for file in path.parent.glob('actual_*.bin'):assert sha(file)==sha(Path(r['native'])/file.name)
        rows.append(dict(receipt=str(path.relative_to(here)),**r))
decision=dict(date='2026-12-14',reference='Sorted slot 06',status='UNHELD',scope='frozen dav-3510 CAModel encoder candidate',commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),image=read(polish/'slot-06/BUILD_RECEIPT.json')['image'],exact_execution_overlap='unverified',hardware_release=False,production_ingress_changed=False,diagnostics=scans,lm4=lm4,replays=rows)
assert decision['image']==read(release/'slot-07/BUILD_RECEIPT.json')['image']
smoke=list((here/'slot-02').glob('serving-*/RESULT.json'))
if smoke:
    p,=smoke
    assert read(p)['status']=='PASS'
    decision['prepared_scatter_test']=str(p.relative_to(here))
save(here/'UNHOLD.json',decision)
print(decision['status'],len(rows),min(x['audit']['cosine'] for x in rows),[len(x) for x in cases.values()])
with (here/'REPLAYS.md').open('w') as stream:
    print('# Fresh encoder replay ledger\n\nEach linked receipt records both role times and frozen runner identity. All rows passed. Wall time excludes the runner preparation column. Frozen fixture creation was offline.\n',file=stream)
    print('| Case | N | Active | Total | Wall s | Device s | Runner prep ms | Min cosine |',file=stream)
    print('|---|---:|---:|---:|---:|---:|---:|---:|',file=stream)
    for r in rows:
        print('| [{name}]({receipt}) | {n} | {active:,} | {total:,} | {wall_no_oracle_s:.3f} | {device_s:.3f} | {prep:.3f} | {cos} |'.format(**r,prep=r['oracle_prepare_s']*1000,cos=r['audit']['cosine']),file=stream)
    for k,p in lm4.items():print(f'\n[LM4 {k}]({p}) · [stdout]({Path(p).with_name("console.log")})',file=stream)
    if smoke:print(f'\n[Prepared E8 scatter and decode]({decision["prepared_scatter_test"]})',file=stream)
