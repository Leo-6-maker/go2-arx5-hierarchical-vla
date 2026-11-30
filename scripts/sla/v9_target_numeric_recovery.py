"""Reuse the completed8245 real RGB reads; seal exact original numeric labels.

The failed normalized-space diagnostic is retained. No source labels, physics
or gates change. Numeric extraction follows each pinned original reader leaf;
five boundary inputs are independently checked against the completed journal.
"""
import argparse,importlib,json,os,time
from collections import Counter
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha
from scripts.pi0292.durable import write
from v71_c1_combined_reader import build,fingerprint

JOURNAL='3deff1861a329de7d227703e188049e08e46a79e747d0306df382f3110c96956'
ORIGINAL_CODE='78c611fcdab89b20a2ca259fdbdafbf270dc75716a3c37923332bd03ef380e5c'

def numeric(reader,index):
    while hasattr(reader,'member'):reader,index=reader.member(index)
    ep,anchor=reader.rows[index];payload=reader.labels[ep['id']]
    state=np.asarray(payload['state7'][anchor])
    if hasattr(reader,'actual'):action=reader.actual[ep['id']][0][anchor]
    elif hasattr(reader,'corrected'):action=reader.corrected[ep['id']]['action'][anchor]
    else:action=payload['action'][anchor]
    return state,np.asarray(action),np.asarray(reader.support(index))

def run(work,root):
    out=root/'P2_TARGET_NUMERIC_RECOVERY';out.mkdir(mode=0o700);start=time.monotonic()
    old=root/'P2_TARGET';pin(root/'CODE/v9_target_data.py',ORIGINAL_CODE)
    path=pin(old/'FULL_READER_ROWS.jsonl',JOURNAL);rows=[json.loads(s)for s in path.read_text().splitlines()]
    assert len(rows)==8245 and [r['row']for r in rows]==list(range(8245))
    write(out/'START.json',dict(pid=os.getpid(),code_sha256=sha(Path(__file__)),original_full_read_journal_sha256=JOURNAL))
    target,previous,c1,receiver=build(work)
    from scripts.sla.hopper_site import pinned
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles,pad32
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer,observation
    old_stats=dict(state=pinned(pinned(receiver['input'])['target_D1']['statistics'])['state'],actions=pinned(receiver['action'])['actions'])
    q={k:Quantiles(v['q01'],v['q99'])for k,v in old_stats.items()}
    n=len(target);assert n==8245 and len(previous)==8031
    state=np.empty((n,7),np.float64);action=np.zeros((n,40,7),np.float64);support=np.empty((n,40),bool)
    narrow_error=0.;physical_errors={'state':np.zeros(7),'actions':np.zeros(7)}
    for i,row in enumerate(rows):
        ep,anchor=target.rows[i];s,a,m=numeric(target,i)
        assert(ep['id'],anchor,ep['split'])==(row['episode'],row['anchor'],row['split'])
        assert s.shape==(7,)and a.shape==(40,7)and m.shape==(40,)and m.dtype==bool and m[:10].all()and m.sum()==row['support']
        assert np.isfinite(s).all()and np.isfinite(a).all()and not a[~m].any()
        state[i]=s;action[i,m]=a[m];support[i]=m
        for role,value in(('state',s),('actions',a[m])):
            normalized=q[role].normalize(value).astype(np.float32);recovered=q[role].unnormalize(normalized)
            physical_errors[role]=np.maximum(physical_errors[role],np.max(np.atleast_2d(np.abs(recovered-value)),axis=0))
            narrow_error=max(narrow_error,float(np.max(np.abs(q[role].normalize(recovered)-normalized))))
    tokenizer=Tokenizer(str(pin(receiver['tokenizer']['path'],receiver['tokenizer']['sha256'])))
    boundary=[]
    for i in(0,4450,7916,8031,8244):
        item=target[i];obs,_=observation(item,tokenizer,drop_state=False)
        assert np.array_equal(item['state'],pad32(q['state'].normalize(state[i])).astype(np.float32))
        expected=np.where(support[i,:,None],pad32(q['actions'].normalize(action[i])).astype(np.float32),0.)
        assert np.array_equal(item['actions'],expected)
        actual=dict(state=np.asarray(obs.state),tokens=np.asarray(obs.tokenized_prompt),token_mask=np.asarray(obs.tokenized_prompt_mask),
            images={k:np.asarray(v)for k,v in obs.images.items()},image_masks={k:np.asarray(v)for k,v in obs.image_masks.items()},
            image_padding_masks={k:np.asarray(v)for k,v in obs.image_padding_mask.items()},actions=item['actions'],support=support[i],prompt=item['prompt'])
        assert fingerprint(actual)==rows[i]['actual_input_sha256'];boundary.append(i)
    assert support[:8031].sum()==315480
    fitted={}
    for role,values in(('state',state),('actions',action[support])):
        new=Quantiles.fit(values);rt=new.unnormalize(new.normalize(values));maximum=float(np.max(np.abs(rt-values)))
        assert maximum<1e-10
        fitted[role]=dict(new.summary(values),samples=len(values),new_roundtrip_physical_max_abs=maximum,
            old_q01=q[role].q01.tolist(),old_q99=q[role].q99.tolist(),
            old_state_token_clip_fraction_by_channel=(np.abs(q[role].normalize(values))>1).mean(0).tolist(),
            new_state_token_clip_fraction_by_channel=(np.abs(new.normalize(values))>1).mean(0).tolist())
    write(out/'STATISTICS.json',dict(schema='V9_GO2_TRAIN_ONLY_QUANTILES',roles=fitted,epsilon=1e-6,
        fit_split='TRAIN_AND_TRAIN_RECOVERY_ONLY',source_labels='ORIGINAL_CORRECTED_FLOAT32_PREIMAGE_BYTES',inverse_world_transport_reapplied=False))
    p=out/'NUMERIC.npz'
    with p.open('xb')as f:np.savez_compressed(f,state7=state,actions7=action,support=support,
        episode=np.asarray([r['episode']for r in rows]),phase=np.asarray([r['phase_audit_only']for r in rows]),
        split=np.asarray([r['split']for r in rows]),scene=np.asarray([str(r['scene_group_sha256'])for r in rows]))
    write(out/'ACTUAL.json',dict(status='FULL98_REAL_READ_REUSED_EXACT_NUMERIC_AND_TRAIN_STATISTICS_SEALED',
        plan_sha='9df4a3a999890a02ae43fec7292b7f143c1500ef',code_sha256=sha(Path(__file__)),
        original_read_journal=dict(path=str(path),sha256=JOURNAL,rows=8245),original_failed_worker_sha256=ORIGINAL_CODE,
        exact_original_leaf_numeric_extraction=True,real_RGB_boundary_rechecks=boundary,all_boundary_input_hashes_identical=True,
        episodes=98,complete_teacher_episodes=93,recovery_suffixes=5,windows=n,support_points=int(support.sum()),
        original96_support_points=int(support[:8031].sum()),partial_windows=int((~support.all(1)).sum()),
        old_normalized_roundtrip_error_observed=narrow_error,old_float32_normalization_physical_errors={k:v.tolist()for k,v in physical_errors.items()},
        mathematical_diagnostic_does_not_change_physics_gates=True,numeric_sha256=sha(p),statistics_sha256=sha(out/'STATISTICS.json'),
        phase_counts=dict(Counter(r['phase_audit_only']for r in rows)),
        camera_slot_contract='ORIGINAL_GO2_BASE_AND_LOGICAL_LEFT_WRIST_ACTIVE_RIGHT_SLOT_MASK_FALSE',
        full98_command_replay=False,H200_assembly_qualified=False,optimizer_updates=0,model_forwards=0,physics_ticks=0,
        wall_seconds=time.monotonic()-start))
    print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
