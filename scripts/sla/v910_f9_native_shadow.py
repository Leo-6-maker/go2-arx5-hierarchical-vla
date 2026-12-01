"""Original L1 and same-state wrist geometry for sealed predictions; no World."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned


def run(root):
    spec0=read(root/'V910/COLLECTION_ENTRY_01B/V99_D9_F1_COLLECT_ONLY_QUAL_01/EXECUTION_SPEC.json')
    from v97_d9_native_entry import entry
    entry().bind_native(spec0)
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    from scripts.pi0292.eval_contract import matrix10
    from scripts.sla.m38_native_link_v1 import compile_link
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    out=root/'V910/F9_NATIVE_SHADOW_01';assert not out.exists();out.mkdir(mode=0o700)
    def pose7(p):
        T=np.eye(4);T[:3,3]=p[:3];T[:3,:3]=quat_to_matrix(p[3:]);return T
    jobs=[];data=root/'V910/F9_DATA_01'
    with np.load(data/'DATA.npz')as f:features=f['x'].copy()
    rows=read(data/'ROWS.json')
    for role in ['J','M']:
        for step in [100,250]:
            for i,row in enumerate(rows):
                if row['origin']!='D9'or row['head_train']:continue
                q=row['query'];case=root/'V910/COLLECTION_ENTRY_03B'/row['episode']
                source=root/f'V910/F9_EVAL_02/{role}{step:04d}_{i:03d}.npz'
                normalized=np.zeros((1,40,32),np.float32);normalized[0,:,:7]=features[i,2048:2328].reshape(40,7)
                jobs.append(dict(role=role,step=step,query=q,case=case,prediction=source,normalized=normalized,
                    scope='CORRECTION_HELDOUT',normalization='RECOVERED_EXACT_ACTIVE7_FROM_FROZEN_FEATURES_PADDING25_UNUSED_BY_GEOMETRY_GATE'))
            for q in [1,20,40,60]:
                source=root/f'V910/F9_DIAGNOSTICS_01/G02_{role}{step:04d}_q{q:04d}.npz'
                with np.load(source)as f:normalized=f['normalized'].copy()
                jobs.append(dict(role=role,step=step,query=q,case=root/'V96/ENTRY_02/V95X_F7B_DATA_11',
                    prediction=source,normalized=normalized,scope='G02_PRIOR_TRAIN_DIAGNOSTIC',normalization='ORIGINAL_ALL32_ARCHIVED'))
    results=[];contexts={}
    with forbid_integration(mujoco)as effects:
        for number,job in enumerate(jobs):
            case=job['case'];n=case/'native-01'
            if case not in contexts:
                spec=read(case/'EXECUTION_SPEC.json');model=mujoco.MjModel.from_binary_path(spec['model_path']);d=mujoco.MjData(model)
                assert sha(Path(spec['model_path']))==spec['frozen_files'][spec['model_path']]
                samples={s['native_end_step']:s for s in map(json.loads,(n/'MOBILE_SAMPLES.private.jsonl').open())}
                hold=next(np.asarray(e['poses'][0][7:])for c in map(json.loads,(n/'COMMANDS.private.jsonl').open())
                    if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
                contexts[case]=(spec,model,d,samples,hold)
            spec,model,d,samples,hold=contexts[case];q=job['query'];query=n/'g7-queries'/f'{q:04d}'
            meta=read(query/'INPUT_META.private.json')
            with np.load(pinned(meta['input']))as f:v={k:f[k].copy()for k in f.files}
            actual=np.linalg.inv(v['policy_from_world'])@matrix10(v['state_eef10']);tick=meta['native_step']
            consumed=read(n/'g7-queries'/f'{q-1:04d}'/'QUERY_ACTUAL.private.json')
            intervals=consumed['confirmed_intervals'][-2:]
            assert [z['native_end_step']for z in intervals]==[tick-25,tick]
            work=out/f'CPU_{number:03d}';work.mkdir()
            with(work/'MOBILE_SAMPLES.private.jsonl').open('x')as f:
                for t in [tick-25,tick]:f.write(json.dumps(samples[t])+'\n')
            adapter=SimpleNamespace(spec=spec,output=work,base_pose_hold=hold,
                reference_history=[dict(pose=pose7(z['accepted_boundary']['accepted_pose7']),end_native_step=z['native_end_step'])for z in intervals])
            prepared=dict(observation=SimpleNamespace(values_for=lambda pin:v),metadata=meta,previous_reference=meta['previous_reference'])
            with np.load(job['prediction'])as f:value=f['physical_H40'].copy()
            p=work/'PREDICTION_FOR_ORIGINAL_CPU_GATE.npz'
            with p.open('xb')as f:np.savez(f,physical_H40=value,normalized=job['normalized'])
            row={k:job[k]for k in ['role','step','query','scope','normalization']}
            row.update(prediction_SHA256=sha(job['prediction']),input_SHA256=meta['input']['sha256'],
                exact_two_past_ACK_intervals=True,live_receiver_or_physics_qualification=False)
            try:
                program,evidence,margin=compile_link(adapter,prepared,dict(tcp=actual),v['accepted_reference_TCP'],
                    dict(action=dict(path=str(p),sha256=sha(p))))
                program.validate_envelope();compiled=np.stack([matrix10(program.preview(k)[1])for k in range(10)])
                for cursor in [0,7]:
                    view=SimpleNamespace(spec={'mobile_stage':'L1'},mobile_program=program,mobile_program_start_step=tick,observe=lambda:dict(step=tick+25*cursor))
                    transport.validate_preview(view,program.preview(cursor),actual)
                row.update(original_full_L1_H40_G7_CPU_pass=True,retimed=bool(evidence.get('link_retiming_qualified')),
                    compiled_reference_P10=compiled.tolist())
            except (ValueError,RuntimeError)as error:
                row.update(original_full_L1_H40_G7_CPU_pass=False,rejection=str(error));compiled=None
            # Same-state raw pose-only Oracle probe independent of jaw legality.
            # It does not become an executable trajectory when the gate rejects.
            sample=samples[tick];d.qpos[:]=sample['qpos'];mujoco.mj_fwdPosition(model,d)
            wrist=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name=='x5_link6']
            target=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name=='task_blue_cube']
            assert wrist and target
            pos={i:d.geom_xpos[i].copy()for i in wrist};mat={i:d.geom_xmat[i].reshape(3,3).copy()for i in wrist}
            raw=np.linalg.inv(v['policy_from_world'])@matrix10(value[:10]);gaps=[]
            for T in raw:
                delta=T@np.linalg.inv(actual)
                for i in wrist:d.geom_xpos[i]=delta[:3,:3]@pos[i]+delta[:3,3];d.geom_xmat[i]=(delta[:3,:3]@mat[i]).reshape(9)
                gaps.append(min(float(mujoco.mj_geomDistance(model,d,i,j,.5,None))for i in wrist for j in target))
            row.update(raw_P10_pose_only_Oracle_min_gap_mm=1000*min(gaps),
                raw_pose_probe_not_executable_or_collision_certificate=True,
                selected_MPC_policy_ID='NOT_EXPORTED',no_integration=True)
            results.append(row)
        assert not effects
    public=dict(schema='V910_F9_ORIGINAL_NATIVE_CPU_SHADOW_ACTUAL',rows=results,
        per_role_step=[dict(role=role,step=step,scope=scope,
            cases=sum(x['role']==role and x['step']==step and x['scope']==scope for x in results),
            original_L1_pass=sum(x['role']==role and x['step']==step and x['scope']==scope and x['original_full_L1_H40_G7_CPU_pass']for x in results))
            for role in ['J','M']for step in [100,250]for scope in ['CORRECTION_HELDOUT','G02_PRIOR_TRAIN_DIAGNOSTIC']],
        additional_head_or_SLA_calls=0,optimizer_updates=0,physics_ticks=0,
        original_L1_no_A2_or_guard_change=True,geometry_scope='CURRENT_OBJECTS_FROZEN_RIGID_WRIST_COUNTERFACTUAL',
        not_native_consumption_or_task_success=True,source_SHA256=sha(Path(__file__)))
    with(out/'ACTUAL.json').open('x')as f:json.dump(public,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(public['per_role_step']),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
