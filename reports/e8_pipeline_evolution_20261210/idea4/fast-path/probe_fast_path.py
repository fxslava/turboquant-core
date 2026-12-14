"""Host-only finite E8 membership and conservative nearest fast-path research."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('e8_oracle',HERE.parents[1]/'precision/verify_precision.py')
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
F32=np.float32
SEED=20261210


def inverse_candidates(q2):
    q=np.asarray(q2,np.int32)
    a=((q[...,0]+2)&3)-2
    phase=((q[...,0]-a)&7)
    p=q-phase[...,None]
    r=((p-a[...,None])//2)&3
    b=r[...,1]
    c=(r[...,2]+b)&3
    d=(r[...,3]+c)&3
    e=(r[...,4]+d)&3
    f=(r[...,5]+e)&3
    high=(r[...,6]+f+r[...,7])&3
    h=high//2
    def label_for(h):
        g=(r[...,6]+f-h)&3
        result=((a+2)//2)<<14 | ((a+2)&1)<<15
        for value,shift in zip((b,c,d,e,f,g,h),range(0,14,2)):
            result|=((value+2)&3)<<shift
        return result.astype(np.uint16)
    labels=np.stack((label_for(h),label_for((h+2)&3)),-1)
    valid=np.all(((q-q[...,:1])&1)==0,axis=-1) & ((q.sum(-1)&3)==0) & ((high&1)==0)
    return labels,valid


def finite_membership(q2):
    q=np.asarray(q2,np.int32)
    labels,valid=inverse_candidates(q)
    generated=oracle.decode_q2(labels.reshape(-1)).reshape(*labels.shape,8).astype(np.int32)
    matches=np.all(generated==q[...,None,:],axis=-1)&valid[...,None]
    member=matches.any(-1)
    label=np.where(matches,labels.astype(np.int32),65536).min(-1)
    return member,label,np.sum(matches,axis=-1)


def distance(q,p):
    delta=np.asarray(q,F32)-np.asarray(p,F32)
    return oracle.pair_sum(delta*delta)


def two_coset(query):
    """One nearest D8 point/coset plus real-distance runner-up certificate.

    Host float64 is used only to audit geometry and certificate margin. A target
    implementation needs the documented conservative FP32 interval equivalent.
    """
    x=np.asarray(query,F32).astype(np.float64)
    points=[];best=[];second=[]
    for offset in (0.,.5):
        y=x-offset
        z=np.rint(y).astype(np.int32)
        residual=y-z
        increment=1-2*np.abs(residual)
        order=np.argsort(increment,axis=-1,kind='stable')
        smallest=np.take_along_axis(increment,order[...,:2],axis=-1)
        odd=(z.sum(-1)&1)!=0
        axis=order[...,0]
        direction=np.where(np.take_along_axis(residual,axis[...,None],axis=-1)[...,0]>=0,1,-1)
        adjusted=z.copy()
        rows=np.arange(len(x))
        adjusted[rows,axis]+=np.where(odd,direction,0)
        base=(residual*residual).sum(-1)
        first=base+np.where(odd,smallest[...,0],0)
        runner=base+np.where(odd,smallest[...,1],smallest.sum(-1))
        points.append(adjusted.astype(np.float64)+offset)
        best.append(first);second.append(runner)
    points=np.stack(points,axis=1)
    best=np.stack(best,axis=1);second=np.stack(second,axis=1)
    choice=np.argmin(best,axis=1)
    rows=np.arange(len(x))
    p=points[rows,choice]
    first=best[rows,choice]
    runner=np.minimum(second[rows,choice],best[rows,1-choice])
    # For exact real subtraction/square/sum compared with native FP32 distance:
    # a conservative absolute bound for each of the 8 nonnegative terms.
    # Finite book p in[-4,3.5], infinite competitor within distance<=4 of x;
    # every relevant squared distance <=64*(max|x|+5)^2, using broad guard.
    # The intentionally loose margin covers subtraction, multiplication and3sum levels.
    eps=np.finfo(np.float32).eps
    magnitude=np.max(np.abs(x),axis=-1)
    error_bound=64*eps*(magnitude+5)**2
    safe=(runner-first)>2*error_bound
    q2=np.rint(p*2).astype(np.int32)
    member,label,_=finite_membership(q2)
    return dict(q2=q2,label=label,member=member,safe=safe,accept=member&safe,
                gap=runner-first,error_bound=error_bound,real_nearest_distance=first)


def roots_q2():
    roots=[]
    for a in range(8):
        for b in range(a+1,8):
            for sa in (-2,2):
                for sb in (-2,2):
                    q=np.zeros(8,np.int32);q[a]=sa;q[b]=sb;roots.append(q)
    for bits in range(128):
        signs=[-1 if (bits>>axis)&1 else 1 for axis in range(7)]
        signs.append(-1 if sum(value<0 for value in signs)&1 else 1)
        roots.append(np.array(signs,np.int32))
    result=np.stack(roots)
    assert len(result)==240 and len(np.unique(result,axis=0))==240
    assert np.all((result*result).sum(-1)==8)
    return result


def refine(query,base_q2):
    x=np.asarray(query,F32)
    candidates=base_q2[:,None,:]+np.r_[np.zeros((1,8),np.int32),roots_q2()][None,:,:]
    member,labels,_=finite_membership(candidates)
    scores=distance(x[:,None,:],candidates.astype(F32)*F32(.5))
    scores=np.where(member,scores,np.inf)
    minimum=scores.min(-1)
    winners=np.where((scores==minimum[:,None])&member,labels,65536).min(-1)
    return winners,np.isfinite(minimum),member.sum(-1),minimum


def fixtures():
    rng=np.random.default_rng(SEED)
    random=oracle.bf16(rng.normal(size=(64,256)).astype(F32)*np.exp2(np.arange(64)%9-4)[:,None])
    sparse=np.zeros((8,256),F32)
    sparse[np.arange(8),[0,1,7,31,32,63,127,255]]=[1,-1,.5,-2,4,-.25,8,-8]
    pi=oracle.rotate(np.eye(256,dtype=F32)).T
    basis=np.zeros((8,256),F32)
    basis[np.arange(8),[0,1,7,31,32,63,127,255]]=[1,-1,.5,-2,4,-.25,8,-8]
    cache_sparse=oracle.bf16((basis*16)@pi/F32(256))
    cancellation=oracle.bf16(rng.normal(size=(4,256)).astype(F32))
    cancellation[:,0]=F32(65536);cancellation[:,1]=F32(-65536)
    qbook=oracle.decode_q2(np.arange(65536)).astype(F32)*F32(.5)
    norm=(qbook*qbook).sum(-1)
    origin=int(np.flatnonzero(norm==0)[0]);neighbor=int(np.flatnonzero(norm==norm[norm>0].min())[0])
    mid=(qbook[origin]+qbook[neighbor])*F32(.5)
    below,above=mid.copy(),mid.copy();axis=int(np.flatnonzero(mid)[0])
    below[axis]=np.nextafter(mid[axis],F32(0));above[axis]=np.nextafter(mid[axis],F32(np.copysign(np.inf,mid[axis])))
    edge=np.zeros((3,256),F32);edge[:,:8]=np.stack((mid,below,above));edge[:,8:245]=1;edge[:,245:247]=3;edge[:,247:249]=.5
    raw_edge=oracle.bf16((edge*16)@pi/F32(256))
    raw=np.r_[np.zeros((1,256),F32),random,sparse,cache_sparse,cancellation,raw_edge]
    families=np.array(['zero']+['random']*64+['raw_sparse']*8+['cache_basis_sparse']*8+['cancellation']*4+['bf16_midpoint_rows']*3)
    return raw,families,np.stack((mid,below,above)),origin,neighbor


def main():
    start=time.perf_counter()
    qbook=oracle.decode_q2(np.arange(65536)).astype(np.int32)
    member,label,matches=finite_membership(qbook)
    assert np.all(member) and np.array_equal(label,np.arange(65536)) and np.all(matches==1)
    raw,families,edge,origin,neighbor=fixtures()
    queries,scales=oracle.normalize(oracle.rotate(raw))
    fast=two_coset(queries)
    points=qbook.astype(F32)*F32(.5)
    reference=oracle.nearest(queries,points)
    assert np.all(fast['label'][fast['accept']]==reference[fast['accept']])
    exact=np.where(fast['accept'],fast['label'],reference).astype(np.uint16)
    approximate,exists,valid_count,stencil_score=refine(queries,fast['q2'])
    bounded=np.where(fast['accept'],fast['label'],np.where(exists,approximate,reference)).astype(np.uint16)
    radius=np.sqrt(np.sum((queries.astype(np.float64)-fast['q2']*.5)**2,axis=-1))
    outside_lower=np.maximum(0,2-radius)**2
    stencil_safe=exists & ((stencil_score.astype(np.float64)+2*fast['error_bound']) < outside_lower)
    exact_stencil_accepted=fast['accept']|stencil_safe
    certified=np.where(fast['accept'],fast['label'],np.where(stencil_safe,approximate,reference)).astype(np.uint16)
    assert np.array_equal(certified,reference)
    expected=oracle.reconstruct(reference,scales,points)
    out=oracle.reconstruct(exact,scales,points)
    bounded_out=oracle.reconstruct(bounded,scales,points)
    edge_fast=two_coset(edge)
    edge_reference=oracle.nearest(edge,points)
    assert not edge_fast['accept'].any()
    edge_bounded,edge_exists,_,_=refine(edge,edge_fast['q2'])
    edge_bounded=np.where(edge_exists,edge_bounded,edge_reference)
    assert np.array_equal(edge_bounded,edge_reference)
    assert edge_reference[0]==min(origin,neighbor)
    report=dict(status='HOST_FAST_PATH_PROOF_AND_PRECISION_COMPLETE',seed=SEED,
                inverse_roundtrip={'labels':65536,'member_failures':int(np.count_nonzero(~member)),
                                   'label_mismatches':int(np.count_nonzero(label!=np.arange(65536))),
                                   'unique_inverse_match':bool(np.all(matches==1))},
                rows=len(raw),queries=len(queries),
                exact_fast_path={'accepted_queries':int(fast['accept'].sum()),'fast_hit_fraction':float(fast['accept'].mean()),
                                 'fallback_fraction':float((~fast['accept']).mean()),
                                 'member_fraction':float(fast['member'].mean()),'margin_safe_fraction':float(fast['safe'].mean()),
                                 'accepted_label_mismatches':int(np.count_nonzero(fast['label'][fast['accept']]!=reference[fast['accept']])),
                                 'precision':oracle.metrics(out,expected),
                                 'distance_candidate_evaluations_per_query_upper_bound':float(2+65536*(~fast['accept']).mean()),
                                 'membership_decoder_calls_per_query':2},
                bounded_241={'label_mismatches':int(np.count_nonzero(bounded!=reference)),
                             'precision':oracle.metrics(bounded_out,expected),
                             'no_finite_stencil_fraction':float((~exists).mean()),
                             'fallback_fraction':float(((~exists)&(~fast['accept'])).mean()),
                             'distance_candidate_evaluations_per_query_upper_bound':float(2+241*(~fast['accept']).mean()+65536*((~exists)&(~fast['accept'])).mean()),
                             'minimum_finite_stencil_candidates':int(valid_count.min()),
                             'median_finite_stencil_candidates':float(np.median(valid_count)),
                             'universal_exactness_proven':False},
                certified_241={'fast_or_stencil_accept_fraction':float(exact_stencil_accepted.mean()),
                               'fallback_fraction':float((~exact_stencil_accepted).mean()),
                               'label_mismatches':int(np.count_nonzero(certified!=reference)),
                               'precision':oracle.metrics(oracle.reconstruct(certified,scales,points),expected),
                               'distance_candidate_evaluations_per_query_upper_bound':float(2+241*(~fast['accept']).mean()+65536*(~exact_stencil_accepted).mean()),
                               'certificate':'Outside {center plus 240roots}, E8 displacement norm>=2; real squared-distance lower bound max(2-||query-center||,0)^2. Accept strict score+2errorbound<lowerbound; otherwise exhaustive.'},
                boundary={'reference_labels':edge_reference.tolist(),'fast_accepted':edge_fast['accept'].tolist(),
                          'bounded_labels':edge_bounded.tolist(),'minimum_label_tie_preserved':True},
                family_results=[], device_verified=False,device_ticks=None,
                error_certificate='Conservative real nearest/runner-up gap > 2*(64*eps32*(maxabs(query)+5)^2); native implementation must reproduce outward-conservative FP32 interval bounds.',
                source_sha256={'script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               'precision_oracle':hashlib.sha256((HERE.parents[1]/'precision/verify_precision.py').read_bytes()).hexdigest()},
                host_seconds=time.perf_counter()-start)
    for family in np.unique(families):
        rows=families==family;mask=np.repeat(rows,32)
        report['family_results'].append(dict(family=family,rows=int(rows.sum()),queries=int(mask.sum()),
                exact_fast_hit_fraction=float(fast['accept'][mask].mean()),
                bounded_label_mismatches=int(np.count_nonzero(bounded[mask]!=reference[mask])),
                certified_stencil_accept_fraction=float(exact_stencil_accepted[mask].mean()),
                bounded_no_finite_stencil_fraction=float((~exists[mask]).mean()),
                bounded_cosine=oracle.metrics(bounded_out[rows],expected[rows])['cosine_similarity']))
    mismatch=np.flatnonzero(bounded!=reference)
    controls=[]
    for index in mismatch[:8]:
        controls.append(dict(query_index=int(index),query=queries[index].tolist(),expected_label=int(reference[index]),
                             bounded_label=int(bounded[index]),nearest_infinite_q2=fast['q2'][index].tolist()))
    (HERE/'counterexamples.json').write_text(json.dumps(controls,indent=2)+'\n')
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('status','inverse_roundtrip','rows','queries','exact_fast_path','bounded_241','certified_241','host_seconds')}))


if __name__=='__main__':main()
