from pathlib import Path
import re, json, hashlib
root=Path('isa-cluster')
receipt=json.loads(Path('BUILD_RECEIPT.json').read_text())
for name,sha in receipt['source_files'].items():
    assert hashlib.sha256((Path('source')/name).read_bytes()).hexdigest()==sha
rows=[]
for group in re.split(r'(?m)^(?=[0-9a-f]{16} <)',(root/'vec.dis').read_text()):
    if 'EncodeSchedule' not in group.split('\n')[0]: continue
    def pcs(op):
        return re.findall(r'(?m)^\s*([0-9a-f]+):\s+[0-9a-f]+\s+'+op,group)
    st=pcs('VSTI ')
    bar=pcs('SMEM_BAR.VST_VLD')
    sc=pcs('VSCATTER')
    gt=pcs('VGATHER')
    assert [len(x) for x in (st,bar,sc,gt)]==[10,3,8,12]
    rows.append('| '+' | '.join([hex(int(group[:16],16)),st[0]+'–'+st[7],st[8],bar[0],sc[0]+'–'+sc[-1],bar[1],gt[8]+'–'+gt[-1],st[-1],bar[-1]])+' |')
assert len(rows)==8
print('''# Stable SIMD20 cluster, round 2

The strict build of '''+json.loads((root/'isa.json').read_text())['so_sha256']+''' keeps 58,368 B per AIV. A four-batch VF loop had a 128 B frame and was set aside in rejected-loop. This build calls one VF per batch of 64, four times per AIV strip. All SIMD stack reports are zero. The VF schedule owns three local store-to-load fences, the outer schedule keeps V_S and UB joins and the output V_MTE3 dependency.

Each axis starts at 24672 + 1056 × axis + 256 × batch. All addresses are 32 B aligned. The 28 strict adjacent compare-exchanges preserve input order on ties. The sign flag uses value < 0, including clear for negative zero. Host stable.py passed 40,320 permutations and 390,625 signed and repeated input combinations including both zeros. The canonical magnitudes stay in registers through the original 20 score trees. Restore and exact lookup use the existing scratch ranges. No CAModel timing or output equivalence inferred.

## EncodeScheduleVF markers in isa-cluster/vec.dis

All addresses are hexadecimal. Each range shows the first and last matching instruction, allowing interleaved work.

| Entry | Permutation stores | Winner store | Fence | Restore scatters | Fence | Lookup gathers | Label store | Fence |
|---|---|---|---|---|---|---|---|---|''')
print(*rows,sep='\n')
