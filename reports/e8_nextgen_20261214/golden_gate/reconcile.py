"""Verify the frozen scope and reconcile every raw fatal diagnostic by class and source."""
from replay import *
from collections import Counter
import gzip
repo=here.parents[2]
review=release/'review'
prior=read(review/'audit.json')
tokens=read(release/'tokens.json')
assert len(tokens['runs'])==9 and len(tokens['rejections'])==7
traces=[]
for path in sorted((release/'full_log').glob('*.json')):
    x=read(path)
    n=x['n']
    for lane in x['aiv']:
        local=lane['local']
        pairs=local['MTE3-VEC-0']
        assert len(pairs)==1+(n+1)//2
        assert len(local.get('MTE3-VEC-1',[]))==(0 if n==1 else 1+n//2)
        assert len(local['VEC-SCALAR-3'])==18*n==len(lane['dsb'])
        assert lane['retired']['PUSHQ VF']==18*n
        for seq in local.values():
            assert all((i==0 or seq[i-1][4]<=row[2]) and row[2]<=row[4] for i,row in enumerate(seq))
        assert pairs[-1][-1]<=lane['end']
    traces.append(path.name)
assert len(traces)==17
for name,slot,folder,archive in [('sorted','slot-06',polish,polish/'sorted-analyzer.json.gz'),('scatter','slot-07',release,review/'scatter-analyzer.json.gz')]:
    raw=here/slot/'raw.json.gz'
    obj=json.load(gzip.open(raw))
    src=folder/slot/'source'
    recorded=read(folder/slot/'BUILD_RECEIPT.json')
    for f,h in recorded['source_files'].items():assert sha(src/f)==h
    def diagnostics(report):
        return [(Path(f['source']['path'].replace('\\','/')).name,d['location']['line'],d['location']['column'],d['code'],d['hardware_domain'],d['message']) for f in report['files'] for d in f['diagnostics'] if d['severity']=='FATAL']
    fatal=diagnostics(obj)
    assert Counter(fatal)==Counter(diagnostics(json.load(gzip.open(archive))))
    assert Counter(x[3] for x in fatal)=={'AKA1004':43,'AKA2012':6,'AKA2001':1}
    isa=folder/slot/('isa-'+name)
    rec=read(isa/'isa.json')
    proof=prior[name]
    assert rec['so_sha256']==proof['elf'] and rec['vec']['dis_sha256']==sha(isa/'vec.dis')
    assert all(prior['same_body_bytes']) and proof['max_stack_args_stack_vreg_preg']==[0,0,21,8]
    dis=(isa/'vec.dis').read_text()
    inst=re.findall(r'^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(\S+)([^\n]*)',dis,re.M)
    assert len([1 for _,op,_ in inst if op=='VF'])==90==len([1 for _,op,t in inst if op=='DSB' and '#2 ' in t])
    assert not any('SIMT' in op for _,op,_ in inst)
    norm=dis.split('NormalizeSchedule',1)[-1]
    norm=re.split(r'^0+[0-9a-f]+ <.+>:$',norm,flags=re.M)[0]
    pc={op:re.findall(r'^\s*([0-9a-f]+):\s+[0-9a-f]+\s+'+op,norm,re.M) for op in ('VMULS','VAND','VGATHER2','VDUPS','VSEL')}
    assert all(pc.values()),pc
    native=repo/'src/turboquant/ingress/native'
    paths=list(src.rglob('*.h'))+list(src.rglob('*.cpp'))+list(native.glob('*.hpp'))+list(native.glob('*.cpp'))+[repo/'src/turboquant/decode/e8/e8_serving.cpp']
    for f in paths:
        assert not re.search(r'DataSyncBarrier\s*<[^>]*\bALL\b',f.read_text()),f
    rows=[]
    for i,(file,line,col,code,domain,msg) in enumerate(fatal,1):
        if code=='AKA1004' and domain=='REG':
            op={'Gather':'VGATHER2','Muls':'VMULS','Select':'VSEL','And':'VAND','Duplicate':'VDUPS'}[msg.split('(')[0].split('::')[-1]]
            var=re.search(r"but '(\w+)' is in REG",msg)[1]
            assert var in 'scale accumulator halfIndex seven sourceIndex axis halfOffset values'.split()
            assert file in ('e8_normalize.h','e8_vector_rotation.h')
            basis='R'
        elif code=='AKA1004':
            assert domain=='UB' and 'VECCALC' in msg and 'GetPhyAddr' in (src/'tests/sim/kernel/e8_pipeline.cpp').read_text().splitlines()[line-1]
            basis='U'
        elif code=='AKA2012':
            assert 'dim3' in msg and 'asc_vf_call' in next(src.rglob(file)).read_text().splitlines()[line-1]
            basis='V'
        else:
            assert code=='AKA2001' and 'MTE3_V' in msg
            basis='E'
        rows.append(dict(index=i,source=file,line=line,column=col,code=code,message=msg,basis=basis,disposition='false positive'))
    assert Counter(x['basis'] for x in rows)=={'R':42,'V':6,'U':1,'E':1}
    save(here/slot/'findings.json',dict(elf=proof['elf'],raw_sha256=sha(raw),normalization_instruction_families=pc,checked_files=[str(x.relative_to(repo)) for x in paths],traces=traces,items=rows))
    print(name,len(rows),'reconciled',len(traces),'traces',Counter(d['severity'] for f in obj['files'] for d in f['diagnostics']))
