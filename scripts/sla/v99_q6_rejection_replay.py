"""Replay the rejected real q6 command with the original compiler, CPU only."""
import hashlib
import json
from pathlib import Path
import sys


def run(root):
    case = root / 'V99/NATIVE_ENTRY_03/V99_D9_F1_T1_QUAL_01'
    native = case / 'native-01'
    spec = json.loads((case/'EXECUTION_SPEC.json').read_text())
    from v97_d9_native_entry import entry
    entry().bind_native(spec)
    import numpy as np
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from go2arx5_vla.world_model import mobile_wbc_reference_v1 as m
    from scripts.sla import m38_command_continuity_v1 as c
    from go2arx5_vla.trajectory.so3 import quat_to_matrix
    from scripts.pi0292.eval_contract import matrix10
    def pose(p):
        x=np.eye(4);x[:3,3]=p[:3];x[:3,:3]=quat_to_matrix(p[3:]);return x
    q = native/'g7-queries/0006'
    rejected=json.loads((q/'V97_REJECTED_STUDENT_CANDIDATE.private.json').read_text())
    path=Path(rejected['action']['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rejected['action']['sha256']
    prior=json.loads((native/'g7-queries/0005/QUERY_ACTUAL.private.json').read_text())['confirmed_intervals']
    previous, consumed=[pose(v['accepted_boundary']['accepted_pose7']) for v in prior[-2:]]
    widths=[v['emitted_gripper_width_m']for v in prior[-2:]]
    with np.load(q/'INPUT.npz',allow_pickle=False)as a:
        state=a['state_eef10']
    with np.load(path,allow_pickle=False)as a:
        raw,normalized=a['physical_H40'],a['normalized']
    limits=dict(maximum_translation_speed_m_s=c.native.MAX_TRANSLATION_SPEED_M_S,
        maximum_angular_speed_rad_s=c.native.MAX_ANGULAR_SPEED_RAD_S,
        maximum_finger_speed_m_s=c.native.MAX_FINGER_SPEED_M_S,
        maximum_discrete_translation_acceleration_m_s2=c.native.MAX_TRANSLATION_ACCELERATION_M_S2,
        maximum_discrete_angular_acceleration_rad_s2=c.native.MAX_ANGULAR_ACCELERATION_RAD_S2)
    geometry=[];original_gate=c.full_eef_gate
    def observed_gate(action,anchor):
        value=m._geometry(np.asarray(action,float),np.asarray(anchor,float))
        geometry.append(dict(observed=value,limits=limits,
            violations={k:dict(observed=value[k],threshold=v)for k,v in limits.items()if value[k]>v*(1+1e-10)}))
        return original_gate(action,anchor)
    with forbid_integration(mujoco)as effects:
        command=c.declared_command(raw,normalized,spec['policy_from_world'],state,consumed)
        declared=m._geometry(command,consumed)
        c.full_eef_gate=observed_gate
        try:
            try:c.compile_rejected_reference(command,previous,widths[0],consumed,widths[1])
            except ValueError as error:reason=str(error)
            else:raise AssertionError('Previously rejected q6 unexpectedly compiled')
        finally:c.full_eef_gate=original_gate
        assert reason=='BOUNDED_CONTINUITY_EXHAUSTED: MOBILE_ORIGINAL_FULL40_EEF_GATE'
        assert not effects
    out=root/'V99/T1_NATIVE_SETTLEMENT_01/Q6_EEF_REJECTION_REPLAY_ACTUAL.json'
    assert not out.exists()
    value=dict(schema='V99_REAL_Q6_ORIGINAL_COMPILER_CPU_DIAGNOSTIC',actual_native_python=True,
        rejected_action_SHA256=rejected['action']['sha256'],query=6,native_step=7203,
        original_rejection_reproduced=reason,declared_command_geometry=declared,limits=limits,
        evaluated_EEF_windows=geometry,original_compiler_unchanged=True,
        no_new_policy_or_physics=True,model_calls=0,physics_ticks=0,optimizer_updates=0,
        not_a_new_physical_qualification=True)
    out.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        reason=reason,declared=declared,checks=len(geometry),
        violations=[g['violations']for g in geometry]),ensure_ascii=False))


if __name__=='__main__':run(Path(sys.argv[1]))
