"""Qualify causal measurement extraction at all archived real query boundaries."""
import argparse
import copy
import hashlib
import inspect
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,pinned,sha
from v911_study import Inputs
from v913_cpu import write,ref
from v913_base6 import from_record,from_current_history,normalize,ORDER


def run(root):
    from v98_execution_replay import measure
    db=Inputs(root);out=root/'V913/BASE6_PREPARED_01';out.mkdir(mode=0o700)
    values=[];proof=[]
    for i in range(414):
        B,n,c=db.values(i);sample=next(s for s in c['two_samples']if s['native_end_step']==c['native_step'])
        v=from_record(sample,c['native_step']);original=measure(sample)[[3,4,5,0,1,2]]
        assert np.array_equal(v,original)
        if i in(0,61,360,381,402):
            path=out/(db.key(i)+'_CURRENT_SAMPLE.private.jsonl')
            path.write_text(__import__('json').dumps(sample)+'\n')
            assert np.array_equal(from_current_history(path,c['native_step']),v)
            for wrong in (c['native_step']-25,c['native_step']+25):
                try:from_current_history(path,wrong)
                except ValueError as e:assert str(e)=='BASE6_CURRENT_OBSERVATION_TICK_MISMATCH'
                else:raise AssertionError('NONCURRENT_BASE6_ACCEPTED')
            proof.append(dict(id=db.key(i),actual_native_tick=c['native_step'],same_original_measurement=True,
                field_source_hash=hashlib.sha256(__import__('json').dumps({k:sample[k]for k in ['native_end_step','measured_MPC_mount','qvel']},sort_keys=True).encode()).hexdigest()))
        values.append(v)
    values=np.stack(values);train=np.array([r['head_train']for r in db.rows],bool);assert train.sum()==324
    mean=values[train].mean(axis=0);std=np.maximum(values[train].std(axis=0),1e-6);features=normalize(values,mean,std)
    b=read(root/'V913/PREPARED_02/CORE_BINDING.json');old=read(root/'V912/PREPARED_01/CORE_BINDING.json')
    roster=read(pinned(old['evaluation_roster']))['rows'];ev=[]
    for row in roster:
        if row['dataset_row']is not None:ev.append(features[row['dataset_row']])
        else:
            B,n,c=db.values(row['id']);sample=next(s for s in c['two_samples']if s['native_end_step']==c['native_step'])
            ev.append(normalize(from_record(sample,c['native_step']),mean,std))
    with(out/'BASE6.private.npz').open('xb')as f:np.savez_compressed(f,all414=features,evaluation136=np.stack(ev),mean=mean,std=std)
    parent=next(m for m in b['methods']if m['id']=='M3');assert parent['eligible']
    with np.load(pinned(parent['dataset']))as f:a={k:f[k].copy()for k in f.files}
    a['x']=np.concatenate([a['x'],features],axis=1)
    with(out/'DATA.npz').open('xb')as f:np.savez_compressed(f,**a)
    spec=read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json')
    native_source=Path(spec['source_root'])/'scripts/wm02/mobile_boundary_runner_v1.py'
    s=native_source.read_text();assert "qvel=sample['qvel'].tolist()"in s and 'measured_MPC_mount=measured_mpc_mount.tolist()'in s
    qualification=dict(passed=True,online_causal_port_qualified=True,
        qualification_scope='Original live boundary writer plus exact archived real current-boundary packet extraction; no fresh World or task qualification',
        actual414_current_samples=True,all414_exact_V98_reordering=True,archived_boundary_roundtrips=proof,
        writer_source=ref(native_source),measurement_definition_source=ref(Path(inspect.getsourcefile(measure))),
        source_order=list(ORDER),units=['m','rad','rad','m/s','m/s','rad/s'],IMU_lever_arm_m=[-.02557,0.,.04232],
        current_MPC_observation_can_have_original_ROS_delay=True,no_future_ACK_or_finite_differenced_velocity=True,
        normalizer_fit_TRAIN324_only=True,normalizer_mean=mean.tolist(),normalizer_std=std.tolist(),std_floor=1e-6,
        raw_historical_fields_not_new_physically_measured_samples=True,native_method_cold_qualification_still_required=True,
        model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(out/'BASE6_QUALIFICATION_ACTUAL.json',qualification)
    cpu=read(root/'V913/CPU_QUALIFICATION_ACTUAL.json')
    write(out/'CPU_QUALIFICATION_ACTUAL.json',dict(passed=True,qualified_roles=['M4'],reuse_unchanged_M3_latent_loss=ref(root/'V913/CPU_QUALIFICATION_ACTUAL.json'),
        original_qualified_M3=next(c for c in cpu['checks']if c['role']=='M3'),new_columns_zero_initialization_requires_real_GPU_qual2_before_formal=True,
        no_CPU_network_calls_or_optimizer=True,base6=ref(out/'BASE6_QUALIFICATION_ACTUAL.json')))
    m=dict(parent,id='M4',input_dim=2342,base6=True,dataset=ref(out/'DATA.npz'),precursor='M3',
        only_added_factor='CAUSAL_CURRENT_BASE6',init_seed=539700)
    binding=dict(b,methods=[m],base6_qualification=ref(out/'BASE6_QUALIFICATION_ACTUAL.json'),
        base6_arrays=ref(out/'BASE6.private.npz'),CPU_qualification=ref(out/'CPU_QUALIFICATION_ACTUAL.json'),
        sources={p.name:sha(p)for p in Path(__file__).parent.glob('v913*.py')})
    write(out/'CORE_BINDING.json',binding)
    print('V913_CAUSAL_BASE6_REAL414_BOUNDARIES_AND136_EVALUATION_READY',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
