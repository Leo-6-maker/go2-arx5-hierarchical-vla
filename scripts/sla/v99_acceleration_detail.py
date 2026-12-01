"""Additional timing/acceleration diagnostics, not additional replay samples."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def run(root):
    case=root/'V99/NATIVE_ENTRY_03/V99_D9_F1_T1_QUAL_01';spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes())
    from v97_d9_native_entry import entry
    entry().bind_native(spec)
    import numpy as np
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as transport
    from scripts.sla import m38_native_link_v1 as link
    from scripts.sla import m38_command_continuity_v1 as c
    from scripts.pi0292.eval_contract import matrix10
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    from v99_acceleration_candidate import extended_candidate,compile_link_candidate
    native=case/'native-01';q=native/'g7-queries/0006'
    ack=json.loads((native/'g7-queries/0005/QUERY_ACTUAL.private.json').read_bytes())
    def pose(a):
        v=np.eye(4);v[:3,3]=a[:3];v[:3,:3]=quat_to_matrix(a[3:]);return v
    previous,reference=[pose(v['accepted_boundary']['accepted_pose7'])for v in ack['confirmed_intervals'][-2:]]
    widths=[v['emitted_gripper_width_m']for v in ack['confirmed_intervals'][-2:]]
    with np.load(q/'INPUT.npz')as a:state=a['state_eef10']
    with np.load(q/'model-response/ACTION.npz')as a:raw,normalized=a['physical_H40'],a['normalized']
    command=c.declared_command(raw,normalized,spec['policy_from_world'],state,reference)
    with forbid_integration(mujoco)as effects:
        candidate,trials=extended_candidate(command,previous,widths[0],reference,widths[1])
        peak={};failed=[];checks=0
        # Include exactly the old first splice and all complete rolling renewals.
        prefix=c.pose10(previous,widths[0]/c.native.MECHANICAL_TRAVEL_M)
        windows=[np.vstack((prefix,candidate.scheduled[:39]))]
        windows.extend(candidate.scheduled[np.minimum(i+np.arange(40),len(candidate.scheduled)-1)]
                       for i in range(len(candidate.scheduled))if i%10 in (0,7))
        for window in windows:
            value=transport.full_eef_gate(window,reference);checks+=1
            for k,v in value.items():
                if k.startswith('maximum_'):peak[k]=max(peak.get(k,0),v)
        velocity=np.diff(command[:,:3],axis=0)/.05
        acceleration=np.diff(np.vstack((np.zeros(3),velocity,np.zeros(3))),axis=0)/.05
        norms=np.linalg.norm(acceleration,axis=1)
        # Guard routing fixtures are synthetic software checks, not native cases.
        saved=link.compile_link;denied=[]
        for reason in ['G7_ACTUAL_PREVIOUS_COMMAND_SPEED_REJECTED','MISSING_ACTUAL_HISTORY',
                       'ORIGINAL_FINITE_AND_GRIP_RANGE','ORIGINAL_CLOCK_REJECTED',
                       'L1_BOUNDED_TRANSPORT_REJECTED: BOUNDED_CONTINUITY_EXHAUSTED: ORIGINAL_G7_RATE']:
            def reject(*args,**kwargs):raise link.StudentProposalRejected(reason)
            link.compile_link=reject
            try:
                try:compile_link_candidate(None,None,None,None,None)
                except link.StudentProposalRejected as error:assert str(error)==reason;denied.append(reason)
                else:raise AssertionError('NON_EEF_REFUSAL_WRONGLY_ADMITTED')
            finally:link.compile_link=saved
        assert not effects
    prefix=candidate.scheduled[:11,:3]
    detail=dict(schema='V99_A1_Q6_TIMING_DIAGNOSTIC_NOT_NEW_SAMPLES',
        raw_translation_acceleration_peak_original_index=int(np.argmax(norms)),
        raw_translation_acceleration_peak_m_s2=float(np.max(norms)),
        raw_acceleration_index_semantics='0 launch from assumed zero; 1..38 internal;39 brake to assumed zero',
        raw_translation_internal_peak_m_s2=float(np.max(norms[1:-1])),
        full_schedule_original_gate_windows=checks,full_schedule_original_gate_maxima=peak,
        first_P10_scheduled_reference_path_m=float(np.linalg.norm(np.diff(prefix,axis=0),axis=1).sum()),
        first_P10_scheduled_reference_net_m=float(np.linalg.norm(prefix[-1]-prefix[0])),
        original_waypoints_all40_max_error=float(np.max(np.abs(candidate.scheduled[candidate.raw_knot_indices]-command))),
        source_progress_P10_original_intervals=(10-candidate.bridge_atoms)/candidate.stretch,
        source_schedule_end_s=(len(candidate.scheduled)-1)*.05,
        original_maximum_P10_phase_lag_atoms=c.MAX_P10_PHASE_LAG_ATOMS,
        actual_P10_phase_lag_atoms=10-(10-candidate.bridge_atoms)/candidate.stretch,
        five_non_EEF_guard_routing_fixtures_rejected=denied,
        no_native_guards_changed=True,new_model_calls=0,new_physics_ticks=0,new_optimizer_updates=0,
        hypothetical_reference_not_executed_or_training_label=True)
    out=root/'V99/ACCEL_CPU_01/Q6_DETAIL_ACTUAL.json';assert not out.exists()
    out.write_text(json.dumps(detail,indent=2)+'\n');print(json.dumps(detail))


if __name__=='__main__':run(Path(sys.argv[1]))
