"""Prespecified full-entry A1 timing replay on existing real Student proposals."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p): return dict(path=str(p),sha256=sha(p))
def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2);f.write('\n')


def prepare(root):
    out=root/'V99/ACCEL_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    registry=read(root/'V99/CPU_REPLAY_01/REPLAY_REGISTRY.private.json')
    rows=[]
    for case in registry:
        if case['kind']=='STUDENT':
            rows.extend(dict(case=case['case'],id=case['id'],query=q,split=case['split'])for q in case['queries'])
        elif case['kind']=='ACTUAL_FAILED_HANDOFF':
            rows.append(dict(case=case['case'],id=case['id'],query=2,split='KNOWN_REGRESSION'))
    case=root/'V99/NATIVE_ENTRY_03/V99_D9_F1_T1_QUAL_01'
    rows.extend(dict(case=str(case),id=case.name,query=q,split='KNOWN_REGRESSION')for q in [2,4,6])
    assert len(rows)==29 and len({(r['case'],r['query'])for r in rows})==29
    for row in rows:
        folder=Path(row['case'])/'native-01/g7-queries'/f"{row['query']:04d}"
        row['inputs']={name:ref(folder/name)for name in ['INPUT.npz','INPUT_META.private.json','model-response/ACTION.npz']}
        row['spec']=ref(Path(row['case'])/'EXECUTION_SPEC.json')
        row['previous_ACK']=ref(folder.parent/f"{row['query']-1:04d}"/'QUERY_ACTUAL.private.json')
    write(out/'REGISTRY.private.json',rows)
    write(out/'PRESPEC.json',dict(schema='V99_A1_FIXED_CPU_REPLAY',rows=29,
        split_counts=dict(DEVELOPMENT=8,AUDIT=16,KNOWN_REGRESSION=5),
        original_24_boundary_registry=ref(root/'V99/CPU_REPLAY_01/REPLAY_REGISTRY.private.json'),
        actual_registry=ref(out/'REGISTRY.private.json'),
        candidate_source=ref(Path(__file__).with_name('v99_acceleration_candidate.py')),
        replay_source=ref(Path(__file__)),extra_stretch_factors=[4,8],
        old_PASS_must_be_identical=True,old_non_EEF_rejection_must_remain_rejected=True,
        no_threshold_or_interpolation_or_role_change=True,original_phase_lag_limit_atoms=9,
        raw_H40_all40_waypoints_preserved=True,
        q6_known_regression_not_independent_validation=True,
        no_scientific_native_grant=True,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0))
    print('A1_PRESPEC_SEALED',len(rows))


def run(root):
    out=root/'V99/ACCEL_CPU_01';assert not(out/'RESULT.private.json').exists()
    prespec=read(out/'PRESPEC.json');rows=read(out/'REGISTRY.private.json')
    assert sha(out/'REGISTRY.private.json')==prespec['actual_registry']['sha256']
    assert sha(Path(__file__).with_name('v99_acceleration_candidate.py'))==prespec['candidate_source']['sha256']
    from v97_d9_native_entry import entry
    entry().bind_native(read(Path(rows[0]['case'])/'EXECUTION_SPEC.json'))
    import numpy as np
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    from scripts.sla import m38_native_link_v1 as link
    from scripts.sla import m38_command_continuity_v1 as continuity
    from scripts.pi0292.eval_contract import matrix10
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    from v99_acceleration_candidate import compile_link_candidate
    def pose(a):
        v=np.eye(4);v[:3,3]=a[:3];v[:3,:3]=quat_to_matrix(a[3:]);return v
    def base(case):
        for line in (case/'native-01/COMMANDS.private.jsonl').open():
            v=json.loads(line)
            for e in v.get('evidence',[])if v.get('phase')=='installed'else[]:
                if e.get('kind')=='installed'and len(e['poses'][0])==14:return np.asarray(e['poses'][0][7:])
        raise ValueError('REAL_BASE_HOLD_MISSING')
    result=[];started=time.monotonic()
    with forbid_integration(mujoco)as effects:
        for item in rows:
            for r in list(item['inputs'].values())+[item['spec'],item['previous_ACK']]:
                assert sha(Path(r['path']))==r['sha256']
            case=Path(item['case']);spec=read(case/'EXECUTION_SPEC.json')
            assert Path(sys.executable).resolve()==Path(spec['python']).resolve()
            q=case/'native-01/g7-queries'/f"{item['query']:04d}"
            meta=read(q/'INPUT_META.private.json');ack=read(Path(item['previous_ACK']['path']))
            assert ack['full_P10']and ack['terminal_native_step']==meta['native_step']
            previous,reference=[pose(v['accepted_boundary']['accepted_pose7'])for v in ack['confirmed_intervals'][-2:]]
            widths=[v['emitted_gripper_width_m']for v in ack['confirmed_intervals'][-2:]]
            assert abs(widths[-1]-meta['previous_reference']['width_m'])<1e-12
            with np.load(q/'INPUT.npz',allow_pickle=False)as a:state=a['state_eef10']
            observation=SimpleNamespace(values_for=lambda r:dict(state_eef10=state))
            prepared=dict(observation=observation,metadata=meta,previous_reference=meta['previous_reference'])
            sample=dict(tcp=np.linalg.inv(spec['policy_from_world'])@matrix10(state))
            adapter=SimpleNamespace(spec=spec,base_pose_hold=base(case))
            response=dict(action=dict(path=str(q/'model-response/ACTION.npz'),sha256=sha(q/'model-response/ACTION.npz')))
            old_history=link.consumed_history
            # Rebind only the original file-tail reader to this real archived
            # boundary's ACK records, not to the episode's later terminal tail.
            link.consumed_history=lambda *args:(previous,widths)
            outcomes=[]
            try:
                for method in [link.compile_link,compile_link_candidate]:
                    begin=time.monotonic()
                    try:program,evidence,speed=method(adapter,prepared,sample,reference,response)
                    except Exception as error:
                        if not isinstance(error,link.StudentProposalRejected):raise
                        outcomes.append(dict(status='REJECTED',reason=str(error),CPU_wall_s=time.monotonic()-begin));continue
                    envelope=program.validate_envelope()
                    wires=[hashlib.sha256(json.dumps(transport.document(program.preview(i),mode='M_FREE',base_poses=None),separators=(',',':')).encode()).hexdigest()for i in [0,7]]
                    value=dict(status='PASS',wire_SHA256=wires,CPU_wall_s=time.monotonic()-begin,
                        full_H40_G7_original_gate=True,original_execution_jaw_gate_pass=not speed['original_execution_speed_exceeded']or evidence.get('link_retiming_qualified',False),
                        A1_applied=evidence.get('A1_candidate',False))
                    if value['A1_applied']:
                        factor=evidence['source_time_stretch'];n=round(evidence['bridge_s']/.05)
                        full=program.full;peak={}
                        for i in [0,7]:
                            geom=transport._geometry(program.preview(i),reference)
                            for k,v in geom.items():
                                if k.startswith('maximum_'):peak[k]=max(peak.get(k,0),v)
                        value.update(stretch=factor,bridge_atoms=n,source_progress_at_P10_atoms=(10-n)/factor,
                            first_original_source_knot_s=n*.05,first_original_source_interval_end_s=(n+factor)*.05,
                            full_source_end_s=(len(full)-1)*.05,complete_schedule_atoms=len(full),
                            candidate_peak_first_two_previews=peak,extra_trials=evidence['A1_extra_timing']['trials'])
                    outcomes.append(value)
            finally:link.consumed_history=old_history
            if outcomes[0]['status']=='PASS':assert outcomes[1]['status']=='PASS'and outcomes[0]['wire_SHA256']==outcomes[1]['wire_SHA256']
            result.append(dict(id=item['id'],query=item['query'],split=item['split'],original=outcomes[0],A1=outcomes[1],actual_input_SHA256=item['inputs']['INPUT.npz']['sha256']))
        assert not effects
    write(out/'RESULT.private.json',dict(schema='V99_A1_ORIGINAL_FULL_ENTRY_CPU_MATCHED',prespec=ref(out/'PRESPEC.json'),rows=result,
        CPU_wall_s=time.monotonic()-started,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        real_legacy_interpreter=True,physical_or_task_qualification=False,
        original_compiler_history_reader_rebound_to_exact_archived_ACK_only=True))
    print('A1_MATCHED_CPU_COMPLETE',len(result),sum(v['original']['status']=='PASS'for v in result),sum(v['A1']['status']=='PASS'for v in result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
