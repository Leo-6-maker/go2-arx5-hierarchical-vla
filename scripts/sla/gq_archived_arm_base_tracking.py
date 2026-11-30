"""Archive-only whole-body tracking diagnostics at confirmed50ms atoms.

Requested endpoint is not called direct controller-selected reference. This
cannot qualify a new controller, deployment, fixed-base mode or tracking gate.
"""
import argparse,bisect,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from v91_runtime_audit import sha,write


def summary(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),RMS=float(np.sqrt(np.mean(a*a))),p95=float(np.quantile(a,.95)),maximum=float(a.max()))


def run(root):
    import mujoco
    from scripts.pi0292.eval_contract import matrix10
    output=root/'GQ/GQ_ARCHIVED_ARM_BASE_TRACKING_ACTUAL.json';assert not output.exists()
    cases=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases')
    all_cases=[]
    for case in sorted(cases.iterdir()):
        if not case.is_dir():continue
        spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());result_path=case/'RESULT.private.json'
        result=json.loads(result_path.read_bytes());cap=result['detail']['capture'];assert sha(Path(cap['path']))==cap['sha256']
        capture=json.loads(Path(cap['path']).read_bytes());labels=Path(capture['labels']['path']);assert sha(labels)==capture['labels']['sha256']
        queries=json.loads(labels.read_bytes());query_ticks=[q['native_step']for q in queries]
        model=mujoco.MjModel.from_binary_path(spec['model_path'])
        joints=[model.joint('x5_joint'+str(i))for i in range(1,7)]
        arm_q=[int(model.jnt_qposadr[j.id])for j in joints];arm_v=[int(model.jnt_dofadr[j.id])for j in joints]
        groups=defaultdict(lambda:defaultdict(list));atoms=case/'native-01/MOBILE_SAMPLES.private.jsonl'
        prior_end=None;confirmed=0;missing_selected=0;received=0
        for line in atoms.read_text().splitlines():
            row=json.loads(line);start=row['native_start_step'];end=row['native_end_step']
            assert end-start==row['ticks']==25
            if prior_end is not None:assert start==prior_end
            prior_end=end;confirmed+=25
            phase='WARMUP'if start<query_ticks[0]else queries[bisect.bisect_right(query_ticks,start)-1]['phase']
            nominal=matrix10(np.asarray(row['target_endpoint_EEF10'],dtype=float))
            actual=np.asarray(row['actual_TCP']);mount=np.asarray(row['actual_mount']);mpc=np.asarray(row['measured_MPC_mount'])
            assert nominal.shape==actual.shape==mount.shape==mpc.shape==(4,4)
            p=actual[:3,3]-nominal[:3,3]
            angle=Rotation.from_matrix(actual[:3,:3]@nominal[:3,:3].T).magnitude()
            g=groups[phase];g['nominal_endpoint_TCP_error_norm_mm'].append(1000*np.linalg.norm(p))
            g['nominal_endpoint_TCP_vertical_signed_mm'].append(1000*p[2])
            g['nominal_endpoint_SO3_error_deg'].append(np.degrees(angle))
            g['mount_z_m'].append(mount[2,3]);g['mount_pitch_rad'].append(np.arcsin(np.clip(-mount[2,0],-1,1)))
            g['mount_roll_rad'].append(np.arctan2(mount[2,1],mount[2,2]))
            g['MPC_mount_translation_difference_mm'].append(1000*np.linalg.norm(mount[:3,3]-mpc[:3,3]))
            q=np.asarray(row['qpos']);v=np.asarray(row['qvel'])
            for i,(qa,va)in enumerate(zip(arm_q,arm_v),1):
                g[f'arm{i}_q_rad'].append(q[qa]);g[f'arm{i}_abs_actual_velocity_rad_s_at50ms'].append(abs(v[va]))
            for i in range(3):g[f'base{i}_abs_actual_velocity_at50ms'].append(abs(v[i]))
            missing_selected+=row['controller_selected_reference']=='DERIVED_ONLY_NO_SELECTED_POLICY_ID_EXPORTED'
            received+=bool(row['solver_exact_installed_targets'])
        all_cases.append(dict(case=case.name,result_SHA256=sha(result_path),labels_SHA256=sha(labels),
            atom_log_SHA256=sha(atoms),confirmed_atoms=confirmed//25,confirmed_atom_ticks=confirmed,
            original_actual_total_ticks=result['actual_native_integrations'],
            ticks_before_first_atom=2503,all_remaining_ticks_covered=confirmed+2503==result['actual_native_integrations'],
            receiver_target_identity_present_atoms=received,direct_controller_selected_unobserved_atoms=missing_selected,
            phases={phase:{metric:summary(values)for metric,values in metrics.items()}for phase,metrics in groups.items()}))
    assert len(all_cases)==6 and all(x['all_remaining_ticks_covered']for x in all_cases)
    write(output,dict(status='SIX_ARCHIVED_TEACHER_CONFIRMED_ATOM_ARM_BASE_NOMINAL_TRACKING_DIAGNOSTIC',
        cases=all_cases,actual_50ms_atoms=sum(x['confirmed_atoms']for x in all_cases),
        full_WBC_control_chain_qualification=False,
        tracking_definition='END_OF_CONFIRMED_ATOM_ACTUAL_TCP_MINUS_REQUESTED_ENDPOINT; NOT_DIRECT_SELECTED_POLICY_REFERENCE',
        physical_peak_velocity_claim='NO;50MS_SAMPLES_ARE_NOT_FULL2MS_MAXIMA',
        no_unreported_pre_init_ticks=True,acceptance_threshold_changed=False,WBC_or_compensation_changed=False,
        fixed_base_physical_comparator='NOT_RUN; NO_WELD_OR_STATE_RESTORE_SUBSTITUTED',
        new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(cases=6,confirmed_atoms=sum(x['confirmed_atoms']for x in all_cases),
        direct_selected_missing=sum(x['direct_controller_selected_unobserved_atoms']for x in all_cases),
        HOLD_nominal_TCP_error_RMS_mm=[x['phases']['HOLD']['nominal_endpoint_TCP_error_norm_mm']['RMS']for x in all_cases])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
