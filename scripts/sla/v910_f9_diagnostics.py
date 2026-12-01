"""Allocated F7B-on-new-corrections and four reused G02 feature diagnostics."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned

def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def append(p,v):
    with p.open('a')as f:f.write(json.dumps(dict(epoch=time.time(),**v))+'\n');f.flush()


def run(root):
    import jax
    jax.config.update('jax_enable_x64',True);assert jax.default_backend()=='cpu'
    from f6_head_train import restore as oldrestore
    import f7_bounded_decoder as oldhead
    from v97_f9_pair_train import restore
    from v97_pose_math import head_logits
    from v96_f9_full_action_cpu import decode
    out=root/'V910/F9_DIAGNOSTICS_01';assert not out.exists();out.mkdir(mode=0o700)
    behavior=read(root/'V97/D9_ROSTER.json')['behavior']
    b=pinned(behavior['head_binding']);assert sha(Path(oldhead.__file__))==behavior['decoder_SHA256']
    (oldparams,_),step=oldrestore(b.parent/'STEP0250',sha(b));assert step==250
    with np.load(root/'V910/F9_DATA_01/DATA.npz')as f:a={k:f[k].copy()for k in f.files}
    rows=read(root/'V910/F9_DATA_01/ROWS.json');base=[]
    for i in range(1,4):
        with np.load(root/f'V910/F9_CACHE_0{i}/CACHE.npz')as f:base.append(f['base'].copy())
    base=np.concatenate(base);assert len(base)==54
    baseline=[]
    for j,i in enumerate(range(360,len(rows))):
        append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='F7B_NEW_CORRECTION_BASELINE',row=i))
        logits=np.asarray(oldhead.head_logits(oldparams,a['x'][i:i+1]))
        value=oldhead.numpy_decode(base[j:j+1],a['previous'][i:i+1],logits)['physical_H40'][0]
        p=out/f'F7B_{i:03d}.npz'
        with p.open('xb')as f:np.savez_compressed(f,physical_H40=value,logits=logits)
        append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='F7B_NEW_CORRECTION_BASELINE',row=i,output_SHA256=sha(p)))
        target=a['target_width'][i];width=.002+.040*value[:,9]
        baseline.append(dict(row=i,head_train=rows[i]['head_train'],episode=rows[i]['episode'],
            P10_jaw_MAE_mm=float(1000*abs(width[:10]-target[:10]).mean()),
            P10_jaw_progress_mm=float(1000*(width[9]-a['previous'][i])),
            motion_raw_Control_bitwise_equal=bool(np.array_equal(value[:,:9],base[j,:,:9]))))
    # Same four G02 temporal anchors as the immutable V99 replay roster. No
    # candidate-driven anchor selection and no new Control/prefix inference.
    source=root/'V96/ENTRY_02';case=source/'V95X_F7B_DATA_11'
    preset=next(r for r in read(root/'V99/CPU_REPLAY_01/REPLAY_REGISTRY.private.json')if r['id']==case.name)
    assert preset['queries']==[1,20,40,60]
    anchors=[]
    for q in preset['queries']:
        matches=[p for p in(source/'NEURAL_INTERMEDIATES').glob('*.json')if read(p)['actual_native_noise_id']==531970000+q]
        assert len(matches)==1;p=matches[0];receipt=read(p);npz=p.with_suffix('.npz');assert sha(npz)==receipt['file_SHA256']
        with np.load(npz)as f:v={k:f[k].copy()for k in f.files}
        input_path=case/'native-01/g7-queries'/f'{q:04d}'/'INPUT.npz'
        meta=read(input_path.parent/'INPUT_META.private.json');assert sha(input_path)==meta['input']['sha256']
        assert v['x'][0,-1]==np.float32((meta['previous_reference']['width_m']-.022)/.020)
        anchors.append(dict(query=q,neural_archive=str(npz),archive_SHA256=sha(npz),input=meta['input']))
    write(out/'G02_LOCKED_ANCHORS.json',dict(anchors=anchors,source_roster_sha256=sha(root/'V99/CPU_REPLAY_01/REPLAY_REGISTRY.private.json'),head_calls=0))
    states=root/'V910/F9_STATES_01';bind=sha(states/'HOPPER_BINDING.json')
    for role in ['J','M']:
        for step in [100,250]:
            (p,_),_=restore(states/role/f'STEP{step:04d}',bind,role,'FORMAL')
            for anchor in anchors:
                q=anchor['query']
                with np.load(anchor['neural_archive'])as f:v={k:f[k].copy()for k in f.files}
                append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='F9_G02_ANCHOR',role=role,step=step,query=q))
                z=np.array(head_logits(p,v['x']),copy=True)[0]
                if role=='J':z[:,:6]=0
                value=decode(v['raw_Control_H40'],z)
                if role=='J':value[:,:9]=v['raw_Control_H40'][:,:9]
                path=out/f'G02_{role}{step:04d}_q{q:04d}.npz'
                with path.open('xb')as f:np.savez_compressed(f,physical_H40=value,normalized=v['normalized'])
                append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='F9_G02_ANCHOR',role=role,step=step,query=q,output_SHA256=sha(path)))
    events=[json.loads(l)for l in(out/'COMPONENT_CALLS.jsonl').open()]
    assert sum(e['kind']=='START'for e in events)==sum(e['kind']=='COMPLETE'for e in events)==70
    write(out/'ACTUAL.json',dict(schema='V910_F9_FIXED_DIAGNOSTIC_OUTPUTS_ACTUAL',F7B_new_correction_calls=54,
        G02_head_calls=16,component_START=70,component_COMPLETE=70,baseline=baseline,
        new_Control_or_prefix_calls=0,physics_ticks=0,optimizer_updates=0,
        geometry_and_full_L1_separate_CPU_audit_pending=True))
    print('V910_F7B54_AND_G02_16_COMPLETE_NO_NEW_SLA_OR_PHYSICS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
