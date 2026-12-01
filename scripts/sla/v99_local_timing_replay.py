"""Reuse the fixed 29-case baseline; evaluate A2 without rerunning models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2);f.write('\n')


def prepare(root):
    out=root/'V99/ACCEL_CPU_02';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'PRESPEC.json',dict(schema='V99_A2_PRE_RESULT_FIXED_CPU_PROTOCOL',
        prior_registry=ref(root/'V99/ACCEL_CPU_01/REGISTRY.private.json'),
        prior_actual_baseline=ref(root/'V99/ACCEL_CPU_01/RESULT.private.json'),
        candidate=ref(Path(__file__).with_name('v99_local_timing_candidate.py')),source=ref(Path(__file__)),
        cases=29,splits=dict(DEVELOPMENT=8,AUDIT=16,KNOWN_REGRESSION=5),
        source_segment_factors=[1,2,4,8],
        select_smallest_factor_for_each_source_segment=True,
        sufficient_translation_step='original_acceleration * DT**2 / 2',
        sufficient_rotation_step='original_angular_acceleration * DT**2 / 2',
        jaw_original_rate_limit=True,bridge_atoms=list(range(1,9)),original_max_phase_lag_atoms=9,
        original_PASS_preserved_byte_exact=True,only_original_EEF_exhaustion_eligible=True,
        no_waypoint_edit_or_new_interpolator_or_threshold_or_role_change=True,
        q6_known_regression_not_independent_rescue_evidence=True,
        audit_after_A1_results_is_regression_audit_not_unseen_method_selection=True,
        native_scientific_allocation=False,new_model_calls=0,new_physics_ticks=0,new_optimizer_updates=0))
    print('A2_PROTOCOL_SEALED')


def run(root):
    out=root/'V99/ACCEL_CPU_02';p=read(out/'PRESPEC.json');assert not(out/'RESULT.private.json').exists()
    for r in [p['prior_registry'],p['prior_actual_baseline'],p['candidate']]:assert sha(Path(r['path']))==r['sha256']
    rows=read(Path(p['prior_registry']['path']));old=read(Path(p['prior_actual_baseline']['path']))
    baseline={(v['id'],v['query']):v for v in old['rows']}
    from v97_d9_native_entry import entry
    entry().bind_native(read(Path(rows[0]['case'])/'EXECUTION_SPEC.json'))
    import numpy as np
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    from scripts.sla import m38_native_link_v1 as link
    from scripts.sla import m38_command_continuity_v1 as c
    from scripts.pi0292.eval_contract import matrix10
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    from v99_local_timing_candidate import compile_link_candidate
    def pose(a):
        v=np.eye(4);v[:3,3]=a[:3];v[:3,:3]=quat_to_matrix(a[3:]);return v
    def base(case):
        for line in(case/'native-01/COMMANDS.private.jsonl').open():
            a=json.loads(line)
            for e in a.get('evidence',[])if a.get('phase')=='installed'else[]:
                if e.get('kind')=='installed'and len(e['poses'][0])==14:return np.asarray(e['poses'][0][7:])
        raise ValueError('ARCHIVED_BASE_HOLD_MISSING')
    begin=time.monotonic();results=[]
    with forbid_integration(mujoco)as effects:
        for row in rows:
            for r in list(row['inputs'].values())+[row['spec'],row['previous_ACK']]:assert sha(Path(r['path']))==r['sha256']
            case=Path(row['case']);spec=read(case/'EXECUTION_SPEC.json');q=case/'native-01/g7-queries'/f"{row['query']:04d}"
            assert Path(sys.executable).resolve()==Path(spec['python']).resolve()
            meta=read(q/'INPUT_META.private.json');ack=read(Path(row['previous_ACK']['path']))
            assert ack['full_P10']and ack['terminal_native_step']==meta['native_step']
            previous,reference=[pose(a['accepted_boundary']['accepted_pose7'])for a in ack['confirmed_intervals'][-2:]]
            widths=[a['emitted_gripper_width_m']for a in ack['confirmed_intervals'][-2:]]
            assert abs(widths[-1]-meta['previous_reference']['width_m'])<1e-12
            with np.load(q/'INPUT.npz')as a:state=a['state_eef10']
            prepared=dict(observation=SimpleNamespace(values_for=lambda r:dict(state_eef10=state)),
                metadata=meta,previous_reference=meta['previous_reference'])
            sample=dict(tcp=np.linalg.inv(spec['policy_from_world'])@matrix10(state))
            adapter=SimpleNamespace(spec=spec,base_pose_hold=base(case))
            response=dict(action=dict(path=str(q/'model-response/ACTION.npz'),sha256=sha(q/'model-response/ACTION.npz')))
            saved=link.consumed_history;link.consumed_history=lambda *args:(previous,widths)
            start=time.monotonic()
            try:
                try:program,evidence,speed=compile_link_candidate(adapter,prepared,sample,reference,response)
                except link.StudentProposalRejected as error:value=dict(status='REJECTED',reason=str(error))
                else:
                    program.validate_envelope()
                    wires=[hashlib.sha256(json.dumps(transport.document(program.preview(i),mode='M_FREE',base_poses=None),separators=(',',':')).encode()).hexdigest()for i in [0,7]]
                    value=dict(status='PASS',wire_SHA256=wires,A2_applied=evidence.get('A2_candidate',False))
                    if value['A2_applied']:
                        full=program.full;peak={};windows=0
                        prefix=c.pose10(previous,widths[0]/c.native.MECHANICAL_TRAVEL_M)
                        checks=[np.vstack((prefix,full[:39]))]
                        checks.extend(full[np.minimum(i+np.arange(40),len(full)-1)]for i in range(len(full))if i%10 in(0,7))
                        for check in checks:
                            geometry=transport.full_eef_gate(check,reference);windows+=1
                            for k,v in geometry.items():
                                if k.startswith('maximum_'):peak[k]=max(peak.get(k,0),v)
                        with np.load(q/'model-response/ACTION.npz')as a:command=c.declared_command(a['physical_H40'],a['normalized'],spec['policy_from_world'],state,reference)
                        timing=evidence['A2_local_timing'];indices=timing['bridge_trials'][-1]['bridge_atoms']+np.asarray(timing['source_indices'])
                        value.update(local_timing=timing,full_gate_windows=windows,full_gate_maxima=peak,
                            all40_waypoint_max_error=float(np.max(np.abs(full[indices]-command))),
                            first_P10_reference_path_m=float(np.linalg.norm(np.diff(full[:11,:3],axis=0),axis=1).sum()),
                            first_P10_reference_net_m=float(np.linalg.norm(full[10,:3]-full[0,:3])),
                            scalar_stretch_absent='source_time_stretch'not in evidence)
            finally:link.consumed_history=saved
            value['CPU_wall_s']=time.monotonic()-start
            original=baseline[row['id'],row['query']]['original']
            if original['status']=='PASS':assert value['status']=='PASS'and value['wire_SHA256']==original['wire_SHA256']
            results.append(dict(id=row['id'],query=row['query'],split=row['split'],original=original,A2=value))
        saved=link.compile_link;denied=[]
        for reason in ['G7_ACTUAL_PREVIOUS_COMMAND_SPEED_REJECTED','MISSING_ACTUAL_HISTORY',
            'ORIGINAL_FINITE_AND_GRIP_RANGE','ORIGINAL_CLOCK_REJECTED',
            'L1_BOUNDED_TRANSPORT_REJECTED: BOUNDED_CONTINUITY_EXHAUSTED: ORIGINAL_G7_RATE']:
            def reject(*args,**kwargs):raise link.StudentProposalRejected(reason)
            link.compile_link=reject
            try:
                try:compile_link_candidate(None,None,None,None,None)
                except link.StudentProposalRejected as error:assert str(error)==reason;denied.append(reason)
                else:raise AssertionError('NON_EEF_GUARD_WRONGLY_ADMITTED')
            finally:link.compile_link=saved
        assert not effects
    write(out/'RESULT.private.json',dict(schema='V99_A2_MATCHED_ORIGINAL_NATIVE_CPU',prespec=ref(out/'PRESPEC.json'),rows=results,
        five_guard_routing_fixtures=denied,CPU_wall_s=time.monotonic()-begin,
        new_model_calls=0,new_physics_ticks=0,new_optimizer_updates=0,
        exact_archived_history_only=True,physical_qualification=False))
    print('A2_COMPLETE',len(results),sum(v['A2']['status']=='PASS'for v in results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);a=p.parse_args();globals()[a.mode](a.root)
