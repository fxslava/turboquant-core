"""Reconcile local and WSL artifacts, count static instructions. Run under Ubuntu-22.04."""
import hashlib, json, re, sys
from pathlib import Path
from collections import Counter

here = Path(__file__).resolve().parent
base = here.parents[1] / 'pool/slot-01'
slot, name, *archive = sys.argv[1:]
local = here.parent / slot
native = Path('/home/dmin/work/e8_polish_20261214') / slot
if archive:
    local, native = local / archive[0], native / archive[0]
build = native / ('build-' + name)
isa = local / ('isa-' + name)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
receipt = read(local / 'BUILD_RECEIPT.json')
ref = read(base / 'BUILD_RECEIPT.json')
manifest = read(isa / 'isa.json')
assert receipt == read(build / 'BUILD_RECEIPT.json')
assert receipt['status'] == 'STRICT_BUILD_PASS' and receipt['exit_code'] == 0
assert receipt['image'] == ref['image'] and receipt['cleanup_confirmed']
assert sha(local / 'build.log') == sha(build / 'build.log') == receipt['log_sha256']
for directory in (local, native):
    source = directory / 'source'
    assert receipt['source_files'] == {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()}
delta = [file for file, digest in receipt['source_files'].items() if ref['source_files'].get(file) != digest]
assert not set(delta).intersection({'e8_safe_native.h', 'CMakeLists.txt', 'e8_fullorbit_abi.h', 'e8_wave5_vector_layout.h'})
if slot == 'slot-06':
    drain_dir = here.parent/'slot-05'
    balanced_dir = here.parent/'slot-04'
    drain_files = read(drain_dir/'BUILD_RECEIPT.json')['source_files']
    assert set(receipt['source_files']) == set(drain_files)
    assert [k for k in drain_files if receipt['source_files'][k] != drain_files[k]] == ['e8_codec.h']
    split = 'template<unsigned Axis> __simd_callee__ __attribute__((always_inline)) inline void RestoreAxisMicro'
    head = (balanced_dir/'source/e8_codec.h').read_text().split(split)[0]
    tail = (drain_dir/'source/e8_codec.h').read_text().split(split)[1]
    assert (source/'e8_codec.h').read_text() == head + split + tail
elif slot == 'slot-05':
    norm_dir = here.parent/'slot-01'
    norm_files = read(norm_dir/'BUILD_RECEIPT.json')['source_files']
    assert set(norm_files) == set(receipt['source_files'])
    edits = {'e8_rot_cube.h':['M_S','MTE2_S','FIX_S'], 'tests/sim/kernel/e8_pipeline.cpp':['MTE3_S','V_S']}
    for file, digest in norm_files.items():
        prev = (norm_dir/'source'/file).read_bytes()
        assert hashlib.sha256(prev).hexdigest() == digest
        for route in edits.get(file,[]):
            event = f'Flag<HardEvent::{route}>'.encode()
            assert prev.count(event+b'(5)') == 2
            prev = prev.replace(event+b'(5)',event+b'(0)')
        assert (source/file).read_bytes() == prev
elif slot == 'slot-04':
    expected = (base/'source/e8_rot_cube.h').read_text()
    for route in ['M_S','MTE2_S','FIX_S']:
        event = f'Flag<HardEvent::{route}>'
        assert expected.count(event) == 2
        expected = expected.replace(event+'(5)',event+'(0)')
    assert (source/'e8_rot_cube.h').read_text() == expected
    dispatch = (source/'tests/sim/kernel/e8_pipeline.cpp').read_text()
    for route in ['MTE3_S','V_S']:
        assert dispatch.count(f'Flag<HardEvent::{route}>(0)') == 2
    for header in ['e8_normalize.h','e8_vector_rotation.h']:
        assert receipt['source_files'][header] == read(here.parent/'slot-01/BUILD_RECEIPT.json')['source_files'][header]
    assert 'e8_score.h' not in delta
    cluster = (here.parent/'slot-02/source/e8_codec.h').read_text()
    codec = (source/'e8_codec.h').read_text()
    assert codec.split('template<class Layout> __simd_callee__')[0] == cluster.split('template<class Layout> __simd_callee__')[0]
    compare_net = lambda x: x[x.index('    Indices order;'):x.index('    R::StoreAlign(permutation+7*64')]
    assert compare_net(codec) == compare_net(cluster)
    restore = lambda x: x[x.index('template<unsigned Axis> __simd_callee__ __attribute__((always_inline)) inline void RestoreAxisMicro'):x.index('    R::StoreAlign(output+firstQuery')]
    assert restore(codec) == restore(cluster)
else:
    assert 'e8_rot_cube.h' not in delta
if name == 'combined':
    norm_files = read(here.parent / 'slot-01/BUILD_RECEIPT.json')['source_files']
    cluster_files = read(here.parent / 'slot-02/BUILD_RECEIPT.json')['source_files']
    changes = {key: value for key,value in norm_files.items() if value != ref['source_files'][key]}
    assert all(cluster_files[k] == ref['source_files'][k] for k in changes)
    assert receipt['source_files'] == {**cluster_files, **changes}
obj = build / 'cmake/CMakeFiles/e8_candidate.dir'
flags = (obj / 'flags.make').read_text().split()
for f in '--npu-arch=dav-3510 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off --cce-res-usage -fstack-size-section --cce-ftz=false --cce-use-fast-math=false'.split():
    assert f in flags
log = (build / 'build.log').read_text()
frames = re.findall(r'Total stack argument size: (\d+) bytes, Stack size: (\d+) bytes, VReg number: (\d+), MaskReg\(PReg\) number: (\d+)', log)
assert frames and len(frames) == log.count('SIMD VF Function properties')
assert all(a == '0' for a,b,_,_ in frames)
assert 'spill' not in log.lower() and 'warning:' not in log.lower()
assert sha(build / 'cmake/lib/libe8_candidate.so') == manifest['so_sha256']
report = dict(slot=slot, variant=name, elf=manifest['so_sha256'], changed_files=delta, vf_frames_bytes=Counter(f[1] for f in frames),
              peak_vreg=max(int(f[2]) for f in frames), peak_preg=max(int(f[3]) for f in frames))
report['ub_bytes_per_lane'] = int(re.search(r'kDynamicUbBytes=(\d+)', (source / 'e8_wave5_vector_layout.h').read_text()).group(1))
assert 55040 + 8*288 + 256 <= report['ub_bytes_per_lane'] <= 221184
for role in ('cube', 'vec'):
    path, = (obj / 'tests/sim/kernel').glob('*-' + role + '.o')
    assert sha(path) == manifest[role]['sha256']
    dis = isa / (role + '.dis')
    assert sha(dis) == manifest[role]['dis_sha256']
    code = dis.read_text()
    decoded = re.findall(r'^\s*([a-f0-9]+):\s+(?:[a-f0-9]{8}\s+){1,2}([^\s]+)', code, re.M)
    ops = Counter(o for a,o in decoded)
    assert dict(ops) == manifest[role]['ops']
    assert not any('f64' in o or 'SIMT' in o for o in ops)
    pcs = lambda op: [hex(int(a,16)) for a,o in decoded if o == op]
    if role == 'cube':
        report['cube_dis_identical'] = sha(dis) == sha(base / 'isa-late/cube.dis')
        if slot in ('slot-05','slot-06'):
            assert sha(dis) == sha(here.parent/'slot-04/isa-balanced/cube.dis')
            report['identical_cube_to_balanced'] = True
        elif slot == 'slot-04':
            def cube_stream(text):
                ops = re.findall(r'^\s*[a-f0-9]+:\s+(?:[a-f0-9]{8}\s+){1,2}([^\s]+)', text, re.M)
                return [op for op in ops if re.search('FLAG|CROSS|MMAD|FIX|L0|L1|DCCI|DSB',op)]
            assert cube_stream(code) == cube_stream((base / 'isa-late/cube.dis').read_text())
            report['identical_cube_transfer_compute_sync_order'] = True
        else:
            assert ops == read(base / 'isa-late/isa.json')['cube']['ops']
            assert report['cube_dis_identical']
        report['fourth_mmad_boot_first_fix'] = [pcs('MMAD.bf162f32')[3], *pcs('WAIT_FLAG_DEV.S'), pcs('FIX_L0C_TO_UB.f32')[0]]
    else:
        assert ops['WAIT_FLAG.V.S'] == ops['SET_FLAG_V.S'] == ops['DSB'] + 1
        assert code.count('DSB') == len(re.findall(r'DSB\s+#2\b', code))
        assert ops['VDIV.f32'] and ops['VSQRT.f32']
        groups = re.split(r'^[0-9a-f]+ <([^>]+)>:\s*$', code, flags=re.M)
        if slot in ('slot-05','slot-06'):
            def vector_programs(text):
                parts = re.split(r'^[0-9a-f]+ <([^>]+)>:\s*$', text, flags=re.M)
                return {tag: re.findall(r'^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+',body, re.M)
                        for tag,body in zip(parts[1::2],parts[2::2]) if '.vector.thread' in tag}
            if slot == 'slot-05':
                reference = (norm_dir/'isa-norm/vec.dis').read_text()
                assert vector_programs(code) == vector_programs(reference)
                report['identical_simd_bodies_to_norm'] = len(vector_programs(code))
            else:
                reference = (drain_dir/'isa-drain/vec.dis').read_text()
                balanced = vector_programs((balanced_dir/'isa-balanced/vec.dis').read_text())
                original = vector_programs(reference)
                actual = vector_programs(code)
                assert {tag for tag in actual if 'CanonicalVF' not in tag} == {tag for tag in original if 'CanonicalVF' not in tag}
                assert sum('CanonicalVF' in tag for tag in actual) == 1
                report['sort_bodies_original_vs_sorted'] = [sum('CanonicalVF' in tag for tag in group) for group in (original,actual)]
                for tag, words in actual.items():
                    if 'CanonicalVF' in tag:
                        assert words == balanced[tag]
                    else:
                        assert words == original[tag]
                report['identical_simd_bodies_to_drain_except_sort'] = sum('CanonicalVF' not in tag for tag in actual)
                report['identical_sort_to_balanced'] = True
            def vector_events(text):
                return re.findall(r'^\s*[a-f0-9]+:\s+(?:[a-f0-9]{8}\s+){1,2}(\S*(?:FLAG|CROSS|DSB|DCCI|MOV_UB_TO|MOV_OUT_TO)\S*)',text,re.M)
            assert vector_events(code) == vector_events(reference)
            report['identical_vector_event_order_to_norm' if slot == 'slot-05' else 'identical_vector_event_order_to_drain'] = True
        if slot == 'slot-04':
            def vector_functions(text):
                parts = re.split(r'^[0-9a-f]+ <([^>]+)>:\s*$', text, flags=re.M)
                return {tag: re.findall(r'^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+', body.split('SEND',1)[0], re.M)
                        for tag,body in zip(parts[1::2],parts[2::2]) if '.vector.thread' in tag}
            actual = vector_functions(code)
            norm = vector_functions((here.parent/'slot-01/isa-norm/vec.dis').read_text())
            late = vector_functions((base/'isa-late/vec.dis').read_text())
            checked = Counter()
            for tag, words in actual.items():
                for function, reference in [('SnapshotVF',late), ('NormalizeSchedule',norm), ('MipsVF',late)]:
                    if function in tag:
                        assert words == reference[tag]
                        checked[function] += 1
            assert checked == dict(SnapshotVF=2, NormalizeSchedule=2, MipsVF=1)
            report['identical_vector_function_counts'] = checked
            for label, body in zip(groups[1::2], groups[2::2]):
                if 'CanonicalVF' in label:
                    assert body.count('VCMP.GT.f32') == 28
                if 'RestoreLookupVF' in label:
                    assert body.count('SMEM_BAR.VST_VLD') == 2
                    assert body.count('VSCATTER.b32') == 8
        if not archive:
            assert all(f[1] == '0' for f in frames)
            assert not (ops['PSTI'] or ops['PLDI'])
            for label, body in zip(groups[1::2], groups[2::2]):
                if 'EncodeScheduleVF' in label:
                    assert body.count('SMEM_BAR.VST_VLD') == 3
                    assert body.count('VSCATTER.b32') == 8
                    assert body.count('VCMP.GT.f32') == 28
                    assert body.count('VSUB.f32') == 20
                if 'NormalizeSchedule' in label:
                    assert body.count('SMEM_BAR.VST_VLD') == 2
                    assert body.count('VSCATTER.b32') == 1
                    assert body.count('VCPADD.f32') == 4
                    assert body.count('VSQRT.f32') == 1
        report['boot_ready_join_return'] = [pcs('SET_CROSS_CORE_V')[0], pcs('WAIT_FLAG_DEV.S')[0], pcs('DSB')[0], pcs('SET_CROSS_CORE_V')[1]]
        report['output_acquire_publish_wait_stores'] = [pcs('WAIT_FLAG_V.MTE3')[0], pcs('SET_FLAG_V.MTE3')[0], pcs('WAIT_FLAG.V.MTE3')[0], *pcs('MOV_UB_TO_OUT_ALIGN_V2')[:2]]
        report['static_vec_sites'] = {o:n for o,n in ops.items() if re.search('PSTI|PLDI|FLAG|CROSS|DCCI|DSB|SMEM_BAR|VDIV|VSQRT|VMULA|VSCATTER|MOV_UB_TO_OUT|MOV_OUT_TO_UB', o)}
print(json.dumps(report,indent=2))
suffix = '-' + archive[0] if archive else ''
(here / (slot + '-' + name + suffix + '.json')).write_text(json.dumps(report,indent=2) + '\n')
