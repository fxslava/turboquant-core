import datetime, os, sys, json, pathlib
root=pathlib.Path(__file__).resolve().parent
p=pathlib.Path('C:/Ascend/ascend-wsl-registry.json')
raw=p.read_bytes()
reg=json.loads(raw)
owner='codex_e8_polish_20261214'
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
mode=sys.argv[1]
tasks=['Direct norm prep','Direct sort cluster','Direct combined']
names=['slot-01','slot-02','slot-03']
if mode not in ('claim','roles'):
    tasks.append('Direct balanced SIMD and drain')
    names.append('slot-04')
if mode in ('finalist','admit-slot-05','release','isolate','admit-slot-06'):
    tasks.append('Direct norm with ID0 terminal drains')
    names.append('slot-05')
if mode in ('isolate','admit-slot-06','release'):
    tasks.append('Direct isolated stable canonical network')
    names.append('slot-06')
if mode in ('extend','finalist','isolate'):
    names=names[-1:]
    tasks=tasks[-1:]
for slot in reg['slots']:
    if slot['id'] not in names: continue
    idx=names.index(slot['id'])
    parent='/home/dmin/work/e8_polish_20261214/'+slot['id']
    if mode in ('claim','extend','finalist','isolate'):
        assert slot['state']=='free' and not slot['owner']
        slot.update(state='busy',owner=owner,task=tasks[idx],claimed_at_utc=now,generation=9,isolated_wave_path=parent,active_source_path=parent+'/source',active_build_path=parent+'/build',active_run_path=parent+'/runs',active_review_path=str(root/slot['id']),model_admission=False,coder_effort='medium',reviewer_effort='high')
    elif mode=='roles':
        assert slot['owner']==owner and slot['generation']==9
        slot.update(coder_effort='medium',reviewer_effort='high')
    elif mode.startswith('admit-'):
        if slot['id']!=mode[6:]:continue
        assert slot['owner']==owner and slot['generation']==9
        assert all(len(s)==64 for s in sys.argv[2:]) and sys.argv[2:]
        slot.update(model_admission=True,reviewed_pool_elf=sys.argv[2:],admitted_utc=now)
    elif mode=='release':
        assert slot['owner']==owner and slot['generation']==9
        slot.update(state='free',owner=None,last_owner=owner,released_at_utc=now,model_admission=False,last_e8_evolution_result=str(root/'RESULTS.md'))
        if 'reviewed_pool_elf' in slot:slot['last_reviewed_pool_elf']=slot.pop('reviewed_pool_elf')
    else: raise ValueError(mode)
reg['e8_polish_20261214']=dict(owner=owner,generation=9,slots=names,phase=mode,updated_utc=now,report=str(root))
tmp=p.with_suffix('.e8pool.tmp')
with tmp.open('x') as out: json.dump(reg,out,indent=2)
assert raw==p.read_bytes()
os.replace(tmp,p)
(root/(mode+'.json')).write_text(json.dumps(reg['e8_polish_20261214'],indent=2))


