"""Same-tick archived tracking and wrist-clearance counterfactuals; no stepping."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read, sha


def ref(p): return dict(path=str(p),sha256=sha(p))


def pose7(v):
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    T=np.eye(4);T[:3,3]=v[:3];T[:3,:3]=quat_to_matrix(v[3:]);return T


def evaluate(case):
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    spec=read(case/'EXECUTION_SPEC.json');result=read(case/'RESULT.private.json');n=case/'native-01'
    assert result['shutdown_clean'] and read(case/'control/LEASE.json')['status']=='CLOSED'
    samples=[json.loads(l)for l in(n/'MOBILE_SAMPLES.private.jsonl').open()]
    samples=[s for s in samples if s.get('ticks')==25 and s.get('safety_valid')]
    queries=[read(p)for p in sorted(n.glob('g7-queries/*/QUERY_ACTUAL.private.json'))]
    accepted={a['native_end_step']:a['accepted_boundary']for q in queries for a in q['confirmed_intervals']}
    roles=read(n/'V97_ROLE_PROGRESS.private.json')
    role_at={a['native_end_step']:next((r for r in roles if r['query']==q['query']),None)
        for q in queries for a in q['confirmed_intervals']}
    # Archived samples are immutable. MjData below is a separate kinematic copy;
    # integration is forbidden for the entire diagnostic.
    model=mujoco.MjModel.from_binary_path(spec['model_path']);data=mujoco.MjData(model)
    assert sha(Path(spec['model_path']))==spec['frozen_files'][spec['model_path']]
    wrist=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name=='x5_link6']
    targets=[i for i in range(model.ngeom)if model.body(int(model.geom_bodyid[i])).name=='task_blue_cube']
    assert wrist and targets
    rows=[]
    with forbid_integration(mujoco)as effects:
        for sample in samples:
            tick=sample['native_end_step']
            if tick not in accepted:continue
            boundary=accepted[tick]
            assert boundary['native_step']==tick and boundary['exact_receiver_knot']
            assert boundary['accepted_wire_sha256']==sample['installed_reference_sha256']
            assert abs(boundary['native_time_s']-.002*tick)<1e-8
            tcp=np.asarray(sample['actual_TCP']);mount=np.asarray(sample['measured_MPC_mount'])
            reference=pose7(boundary['accepted_pose7'])
            local=np.linalg.inv(mount)@tcp
            assert np.max(np.abs(mount@local-tcp))<1e-12
            data.qpos[:]=sample['qpos'];mujoco.mj_fwdPosition(model,data)
            actual_gap=min(float(mujoco.mj_geomDistance(model,data,a,b,.25,None))for a in wrist for b in targets)
            # Rigidly move wrist collision geometry from achieved TCP to the
            # accepted receiver pose. This is NOT a dynamically attainable FK
            # state, not the selected MPC reference, and not collision admission.
            delta=reference@np.linalg.inv(tcp)
            for a in wrist:
                data.geom_xpos[a]=delta[:3,:3]@data.geom_xpos[a]+delta[:3,3]
                data.geom_xmat[a]=(delta[:3,:3]@data.geom_xmat[a].reshape(3,3)).reshape(9)
            reference_gap=min(float(mujoco.mj_geomDistance(model,data,a,b,.25,None))for a in wrist for b in targets)
            role=role_at[tick]or{}
            rows.append(dict(tick=tick,role=role.get('role','UNKNOWN'),phase=role.get('Teacher_stage','UNKNOWN'),
                actual_TCP_z_m=float(tcp[2,3]),accepted_receiver_z_m=float(reference[2,3]),
                mount_z_m=float(mount[2,3]),arm_world_vertical_m=float(tcp[2,3]-mount[2,3]),
                TCP_mount_local_xyz_m=local[:3,3].tolist(),arm_q=np.asarray(sample['qpos'])[19:25].tolist(),
                jaw_command_m=.044*float(sample['installed_EEF10'][9]),
                actual_TCP_minus_accepted_xyz_m=(tcp[:3,3]-reference[:3,3]).tolist(),
                actual_wrist_gap_m=actual_gap,accepted_pose_rigid_wrist_counterfactual_gap_m=reference_gap,
                clock_error_s=abs(boundary['native_time_s']-.002*tick),
                selected_policy_ID='NOT_EXPORTED'))
        assert not effects
    assert rows
    windows=[];bytick={x['tick']:x for x in rows};last=rows[-1]
    for span in (250,500,1000):
        if last['tick']-span not in bytick:continue
        first=bytick[last['tick']-span]
        delta=lambda k:1000*(last[k]-first[k])
        tcp=delta('actual_TCP_z_m');mount=delta('mount_z_m');arm=delta('arm_world_vertical_m')
        assert abs(tcp-mount-arm)<1e-10
        windows.append(dict(start_tick=first['tick'],end_tick=last['tick'],duration_s=.002*span,
            actual_TCP_delta_z_mm=tcp,mount_translation_delta_z_mm=mount,
            arm_relative_world_vertical_delta_mm=arm,
            accepted_reference_delta_z_mm=delta('accepted_receiver_z_m'),
            exact_same_window_algebra_not_causal_attribution=True))
    phases={}
    for phase in sorted({r['phase']for r in rows}):
        group=[r for r in rows if r['phase']==phase];e=np.asarray([r['actual_TCP_minus_accepted_xyz_m']for r in group])
        phases[phase]=dict(intervals=len(group),RMS_axis_error_mm=(1000*np.sqrt(np.mean(e*e,axis=0))).tolist(),
            minimum_actual_wrist_gap_mm=1000*min(r['actual_wrist_gap_m']for r in group),
            minimum_accepted_rigid_counterfactual_gap_mm=1000*min(r['accepted_pose_rigid_wrist_counterfactual_gap_m']for r in group),
            accepted_counterfactual_contact_rows=sum(r['accepted_pose_rigid_wrist_counterfactual_gap_m']<=0 for r in group),
            actual_contact_rows=sum(r['actual_wrist_gap_m']<=0 for r in group))
    return dict(card=case.name,unsafe=result['unsafe'],auxiliary_success=bool((result.get('detail')or{}).get('task_success')),
        autonomous_success=False,source_result=ref(case/'RESULT.private.json'),model=ref(Path(spec['model_path'])),
        samples=ref(n/'MOBILE_SAMPLES.private.jsonl'),observed_safe_complete_intervals=len(rows),
        final_full_tick=last['tick'],windows=windows,phases=phases,
        final_complete_interval=last,selected_policy_ID='UNKNOWN_NOT_EXPORTED',distance_query_cap_m=.25,
        full_safety_STOP_tick=result['physics_stops'],rows=rows)


def run(root):
    out=root/'V910/TRACKING_01';assert not out.exists()
    cases=[root/'V99/A2_NATIVE_ENTRY_01/V99_D9_F1_A2_QUAL_01',
        root/'V99/NATIVE_ENTRY_03/V99_D9_F1_T1_QUAL_01',
        root/'V910/COLLECTION_ENTRY_01B/V99_D9_F1_COLLECT_ONLY_QUAL_01']
    results=[evaluate(c)for c in cases]
    out.mkdir(mode=0o700)
    with(out/'ALIGNED_ROWS.private.json').open('x')as f:json.dump(results,f,allow_nan=False)
    public=dict(schema='V910_SAME_CLOCK_TRACKING_AND_GEOMETRY_ACTUAL',epoch=time.time(),
        source=ref(Path(__file__)),episodes=[{k:v for k,v in r.items()if k!='rows'}for r in results],
        aligned_rows=ref(out/'ALIGNED_ROWS.private.json'),
        accepted_reference_not_controller_selected=True,
        counterfactual_scope='RIGID_WRIST_AT_ACCEPTED_POSE_WITH_OBJECTS_AT_ACTUAL_STATE_NOT_DYNAMIC_FK_OR_SAFETY_PROOF',
        same_scene_different_seed_role_and_termination_not_matched_causal_AB=True,
        no_WBC_or_MPC_or_PD_or_model_or_guard_change=True,
        physics_ticks=0,model_calls=0,optimizer_updates=0)
    with(out/'ACTUAL.json').open('x')as f:json.dump(public,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({r['card']:r['phases']for r in results}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
