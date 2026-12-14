import datetime, os, sys, json, pathlib
root=pathlib.Path(__file__).resolve().parent
p=pathlib.Path('C:/Ascend/ascend-wsl-registry.json')
raw=p.read_bytes()
reg=json.loads(raw)
owner='codex_e8_golden_20261214'
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
mode=sys.argv[1]
tasks=['Sorted frozen E8 golden replay','Grouped scatter E8 golden replay','Stock LM4 strip NZ and scatter goldens']
names=['slot-06','slot-07','slot-01']
if mode!='claim':
    names.append('slot-02')
    tasks.append('Stock E8 prepared serving scatter')
for slot in reg['slots']:
    if slot['id'] not in names: continue
    idx=names.index(slot['id'])
    parent='/home/dmin/work/e8_golden_20261214/'+slot['id']
    if mode=='extend' and slot['id']!='slot-02':
        assert slot['owner']==owner and slot['generation']==11
        continue
    if mode in ('claim','extend'):
        assert slot['state']=='free' and not slot['owner']
        slot.update(state='busy',owner=owner,task=tasks[idx],claimed_at_utc=now,generation=11,isolated_wave_path=parent,active_source_path=parent+'/source',active_build_path=parent+'/build',active_run_path=parent+'/runs',active_review_path=str(root/slot['id']),model_admission=False,golden_replay_only=True)
    elif mode=='roles':
        assert slot['owner']==owner and slot['generation']==11
        slot.update(golden_replay_only=True)
    elif mode.startswith('admit-'):
        if slot['id']!=mode[6:]:continue
        assert slot['owner']==owner and slot['generation']==11
        assert all(len(s)==64 for s in sys.argv[2:]) and sys.argv[2:]
        slot.update(model_admission=True,reviewed_pool_elf=sys.argv[2:],admitted_utc=now)
    elif mode=='release':
        assert slot['owner']==owner and slot['generation']==11
        slot.pop('golden_replay_only',None)
        slot.update(state='free',owner=None,last_owner=owner,released_at_utc=now,model_admission=False,last_e8_evolution_result=str(root/'RESULTS.md'))
        if 'reviewed_pool_elf' in slot:slot['last_reviewed_pool_elf']=slot.pop('reviewed_pool_elf')
    else: raise ValueError(mode)
reg['e8_golden_20261214']=dict(owner=owner,generation=11,slots=names,phase=mode,updated_utc=now,report=str(root))
tmp=p.with_suffix('.e8pool.tmp')
with tmp.open('x') as out: json.dump(reg,out,indent=2)
assert raw==p.read_bytes()
os.replace(tmp,p)
(root/(mode+'.json')).write_text(json.dumps(reg['e8_golden_20261214'],indent=2))




