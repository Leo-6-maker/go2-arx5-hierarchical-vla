"""Reuse qualified old360 physical targets/features; no network or optimizer."""
import argparse
from pathlib import Path
import numpy as np
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import read,ref,sha,write


def run(root):
    out=root/'V97/F9_OLD_READER_01';assert not out.exists()
    grant=read(root/'V97/USER_ALLOCATION_ACTUAL.json');assert grant['actual_grant']and grant['formal_J']==grant['formal_M']==250
    source=root/'V96/F9_CPU_03';audit=read(source/'ACTUAL.json');assert audit['original_teacher_mapping_verified_rows']==360
    target=source/'CANDIDATE_LABELS.npz';assert sha(target)==audit['candidate_labels']['sha256']
    cache=root/'F6/CACHE_02';cache_audit=read(cache/'ACTUAL.json')
    assert sha(cache/'CACHE.npz')==cache_audit['cache_SHA256']and sha(cache/'ROWS.json')==cache_audit['row_manifest_SHA256']
    rows=read(cache/'ROWS.json');assert len(rows)==360 and sum(r['head_train']for r in rows)==282
    behavior=read(root/'V97/D9_ROSTER.json')['behavior'];binding=read(Path(behavior['head_binding']['path']))
    previous_path=root/'V93/F7_CPU_03/PREVIOUS_ACTUAL64.npy'
    assert sha(previous_path)==binding['previous_actual64_SHA256'] # Exact Core copy of Hopper-bound bytes.
    previous=np.load(previous_path,allow_pickle=False);assert previous.shape==(360,)and previous.dtype==np.float64
    with np.load(cache/'CACHE.npz',allow_pickle=False)as f:x=f['x'].copy();base=f['base'].copy();oldmask=f['mask'].copy()
    with np.load(target,allow_pickle=False)as f:teacher=f['teacher_policy_H40'].copy();support=f['original_support'].copy();represented=f['candidate_representable'].copy()
    assert x.shape==(360,2336)and np.count_nonzero(x[:,-1])==0
    assert np.array_equal(oldmask,support)
    x[:,-1]=((previous-.022)/.020).astype(np.float32)
    assert np.isfinite(x).all()and x.dtype==np.float32
    bp=np.empty((360,40,3),np.float64);bR=np.empty((360,40,3,3),np.float64)
    tp=bp.copy();tR=bR.copy()
    for i in range(360):
        for k in range(40):
            b=matrix10(base[i,k]);bp[i,k]=b[:3,3];bR[i,k]=b[:3,:3]
            if support[i,k]:
                t=matrix10(teacher[i,k]);tp[i,k]=t[:3,3];tR[i,k]=t[:3,:3]
            else:tp[i,k]=bp[i,k];tR[i,k]=bR[i,k]
    bg=.002+.040*base[...,9];tg=np.where(support,.002+.040*teacher[...,9],bg)
    fit=support&represented
    groups={(g,f):[i for i,r in enumerate(rows)if r['head_train']and r['group']==g and r['family']==f]
        for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']for f in ['F1','F2']}
    assert all(len(v)>=6 for v in groups.values())
    assert all(np.isfinite(a).all()for a in [bp,bR,tp,tR,bg,tg])
    out.mkdir(mode=0o700)
    path=out/'OLD360.npz'
    with path.open('xb')as f:np.savez_compressed(f,x=x,base_position=bp,base_rotation=bR,base_width=bg,
        target_position=tp,target_rotation=tR,target_width=tg,original_mask=support,common_fit_mask=fit,
        original_head_train=np.asarray([r['head_train']for r in rows],bool),previous=previous)
    write(out/'ROWS.json',rows)
    write(out/'PUBLIC_ACTUAL.json',dict(schema='V97_F9_ORIGINAL360_CPU_READER_ACTUAL',client_date_sgt='2026-12-01',
        old_rows=360,TRAIN=282,OTHER=78,original_role_unchanged=True,same_common_mask_J_and_M=True,
        original_supported_points=int(support.sum()),common_representable_points=int(fit.sum()),
        out_of_support_points_reported_not_label_clipped=int((support&~represented).sum()),
        actual_previous_float64_replaces_existing_reserved_slot=True,no_new_state_factor=True,
        old8_groups=[dict(group=g,family=f,TRAIN_rows=len(v))for(g,f),v in groups.items()],
        source_cache_SHA256=sha(cache/'CACHE.npz'),source_labels_SHA256=sha(target),
        numeric_SHA256=sha(path),rows_SHA256=sha(out/'ROWS.json'),source_SHA256=sha(Path(__file__)),
        D9_new_supervision_ready=False,new_model_calls=0,optimizer_updates=0,physics_ticks=0,
        no_refit_stats_or_label_clip_or_loss_change=True))
    print('V97_F9_OLD360_READER_REUSE',int(support.sum()),int(fit.sum()),'NO_NEW_FORWARD')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
