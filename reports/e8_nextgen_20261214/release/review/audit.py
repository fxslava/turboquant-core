"""Use python3 -B on Ubuntu-22.04. Read builds and fixtures without launching a model."""
from collections import Counter
from pathlib import Path
import gzip, hashlib, json, re, struct, sys

here = Path(__file__).resolve().parent
release = here.parent
polish = release.parent/'polish'
native = Path('/home/dmin/work')
work = native/'e8_release_20261214'
sys.path.insert(0,str(polish))
import fifo

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def scan(path):
    files = json.load(gzip.open(path))['files']
    assert len(files)==9 and all(not f['source']['had_parse_errors'] for f in files)
    findings = [d for f in files for d in f['diagnostics']]
    return Counter(f"{d['code']} {d['severity']}" for d in findings)

def device(folder, nfolder, name, expected):
    receipt = load(folder/'BUILD_RECEIPT.json')
    assert receipt['status']=='STRICT_BUILD_PASS' and receipt['exit_code']==0
    for k,v in receipt['source_files'].items():
        assert sha(nfolder/'source'/k)==sha(folder/'source'/k)==v
    log = folder/'build.log'
    assert sha(log)==receipt['log_sha256']
    reports = re.findall(r'Total stack argument size: (\d+) bytes, Stack size: (\d+) bytes, VReg number: (\d+), MaskReg\(PReg\) number: (\d+)',log.read_text())
    peaks = [max(map(int,x)) for x in zip(*reports)]
    assert len(reports)==90 and peaks==[0,0,21,8]
    build = nfolder/('build-'+name)/'cmake'
    obj = build/'CMakeFiles/e8_candidate.dir'
    flags = (obj/'flags.make').read_text()
    for flag in '--npu-arch=dav-3510 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off --cce-ftz=false --cce-use-fast-math=false'.split():
        assert flag in flags.split()
    isa = folder/('isa-'+name)
    record = load(isa/'isa.json')
    assert sha(build/'lib/libe8_candidate.so')==record['so_sha256']==expected
    for role in ['cube','vec']:
        binary, = (obj/'tests/sim/kernel').glob('*-'+role+'.o')
        assert sha(binary)==record[role]['sha256']
        assert sha(isa/(role+'.dis'))==record[role]['dis_sha256']
    dis = (isa/'vec.dis').read_text()
    # Include 64-bit VF instructions as well as 32-bit opcodes in this count.
    inst = re.findall(r'^\s*([0-9a-f]+):\s+([0-9a-f]{8}(?:[0-9a-f]{8})?)\s+(\S+)([^\n]*)',dis,re.M)
    ops = Counter(x[2] for x in inst)
    assert ops['VF']==ops['DSB']==90 and ops['SEND']==8
    assert all('#2 ' in tail for _,_,op,tail in inst if op=='DSB')
    assert ops['LD.b32']==(5 if name=='scatter' else 0)
    assert ops['MOV_UB_TO_OUT_ALIGN_V2']==10
    join = ['VF','SET_FLAG_V.S','WAIT_FLAG.V.S','DSB']
    step = ['WAIT_FLAG_DEV.S'] + join + ['SET_CROSS_CORE_V','WAIT_FLAG_V.MTE3'] + join*17
    step += ['SET_FLAG_V.MTE3'] + ['LD.b32']*(name=='scatter') + ['WAIT_FLAG.V.MTE3']
    step += ['MOV_UB_TO_OUT_ALIGN_V2']*2 + ['SET_FLAG.MTE3.V']
    filtered = [(pc,op) for pc,_,op,_ in inst if op in step]
    starts = [i for i,(_,op) in enumerate(filtered) if op==step[0]]
    assert len(starts)==5
    for i in starts:
        assert [op for _,op in filtered[i:i+len(step)]]==step
    bodies = re.split(r'^0+[0-9a-f]+ <.+>:$',dis,flags=re.M)[2:]
    assert len(bodies)==8
    body_hashes = [hashlib.sha256(bytes.fromhex(''.join(re.findall(r'^\s*[a-f0-9]+:\s+([a-f0-9]+)\s+',s,re.M)))).hexdigest() for s in bodies]
    return dict(elf=expected,cube=record['cube']['sha256'],vec=record['vec']['sha256'],body_hashes=body_hashes,
                vf_sites=len(reports),max_stack_args_stack_vreg_preg=peaks,
                phase_start_pcs=[filtered[i][0] for i in starts],
                descriptor_pcs=[pc for pc,_,op,_ in inst if op=='LD.b32'],
                store_pcs=[pc for pc,_,op,_ in inst if op=='MOV_UB_TO_OUT_ALIGN_V2'])

def packet_spans(region,slot):
    # Count 32-byte blocks from the beginning of the cache.
    packet, run = divmod(slot//8,8)
    origin = (region*4+packet)*136
    return (origin+run*16)*32, (origin+128+run)*32

def placement():
    full = bytearray(139264)
    for region in range(8):
        for slot in range(0,256,8):
            for start,size in zip(packet_spans(region,slot),(512,32)):
                assert start%32==0 and start+size<=len(full) and not any(full[start:start+size])
                full[start:start+size] = b'\x01'*size
    assert all(full)
    cases = load(release/'FIXTURES.json')['cases']
    for name,c in cases.items():
        fixtures = work/'fixtures'/name
        for key,digest in c['sha256'].items():
            assert sha(fixtures/key)==digest
        data = struct.unpack('<3072I',(fixtures/'metadata.bin').read_bytes())
        n = c['n']
        slots = data[:2*n]
        assert data[16:19]==(c['region'],int(c['scatter']),n) and list(slots)==c['slots']
        assert 1<=n<=8 and 0<=c['region']<8 and len(set(slots))==2*n and all(x<256 and x%8==0 for x in slots)
        expected = bytearray([0x5a])*139264
        labels = (fixtures/'labels_u16.bin').read_bytes()
        sigma = (fixtures/'sigma_f32.bin').read_bytes()
        for k,slot in enumerate(slots):
            a,b = packet_spans(c['region'],slot)
            if not c['scatter']:
                x,y = packet_spans(c['region'],slots[0])
                assert a==x+k*512 and b==y+k*32 and slot//64==slots[0]//64
            expected[a:a+512] = labels[k*512:k*512+512]
            expected[b:b+32] = sigma[k*32:k*32+32]
        assert expected==(fixtures/'expected_cache.bin').read_bytes()
    return dict(runs=256,cache_bytes=len(full),fixtures=list(cases))

result = {}
result['sorted'] = device(polish/'slot-06',native/'e8_polish_20261214/slot-06','sorted','f6bda582eff98ebe0deac64c4018af818ab290530dd4df2760c57b028de20704')
result['scatter'] = device(release/'slot-07',work/'slot-07','scatter','26dd8d078bb777035bb65631172836da2d58f6651c6c4a7f4dfaaa5922b05b21')
assert result['sorted']['cube']==result['scatter']['cube']
result['same_body_bytes'] = [a==b for a,b in zip(result['sorted']['body_hashes'],result['scatter']['body_hashes'])]
host = load(release/'slot-08/HOST_BUILD_RECEIPT.json')
assert host['status']=='STRICT_HOST_BUILD_PASS'
for k,key in [('e8_fullorbit_runner_rot_hybrid.cpp','source_sha256'),('e8_fullorbit_abi.h','abi_sha256')]:
    assert sha(release/'slot-08'/k)==sha(work/'slot-08'/k)==host[key]
assert sha(work/'slot-08/e8_fullorbit_runner_rot_hybrid')==host['runner_sha256']=='74804e6c172be5b7196b867654cc2eff1c92bb7c5a0de0d02f12b59852f4b4bc'
result['runner'] = host['runner_sha256']
result['diagnostics_each'] = scan(polish/'sorted-analyzer.json.gz')
assert result['diagnostics_each']==scan(here/'scatter-analyzer.json.gz')
result['packets'] = placement()
result['fifo_replay'] = [fifo.replay(n,'sorted') for n in range(9)]
try:
    fifo.replay(2,'sorted',missing=True)
except AssertionError as error:
    result['omitted_reuse_wait_rejected'] = str(error)
else:
    raise RuntimeError('missing wait escaped')
(here/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS',result['same_body_bytes'])
