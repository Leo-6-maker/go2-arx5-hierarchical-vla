"""Independently settle the first real D9 qualification, without restarting anything."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_boundary import complete_boundary


def run(root):
    output=root/'V97/D9_SETTLEMENT_01';assert not output.exists()
    old=root/'V97/D9_ENTRY_01';stage=root/'V97/D9_ENTRY_02';card=stage/'V97_D9_F1_FIT_01';native=card/'native-01'
    s=read(stage/'STAGE_CLOSE_ACTUAL.json');r=read(card/'RESULT.private.json')
    assert s['unknown_native_results']==0 and s['started_cards']==['V97_D9_F1_FIT_01']and s['known_native_ticks']==6453
    assert s['component_counts']==dict(START=6,COMPLETE=6)
    assert not r['unsafe']and r['technical_failure']and r['shutdown_clean']and not r['physics_stops']and not r['mobile_safety_stop']
    audit=r['trace_audit'];metrics=r['metrics']
    assert audit['status']=='RECORDED_TRACE_CHECKS_PASS'and not audit['errors']and not audit['missing']and audit['writer']['dropped']==0
    assert audit['applied_mixed_versions']==audit['unmatched_apply_versions']==0
    assert metrics['task_atoms']==metrics['exact_solver_target_confirmed_atoms']==metrics['arm_request_atoms']==metrics['base_command_atoms']==30
    assert metrics['all_sampled_contacts_valid']
    roles=read(native/'V97_ROLE_PROGRESS.private.json');assert [x['role']for x in roles]==['STUDENT','TEACHER','STUDENT']
    old_close=read(old/'STAGE_CLOSE_ACTUAL.json');assert old_close['started_cards']==[]and old_close['component_counts']==dict(START=0,COMPLETE=0)
    all_leases=[]
    for base in [old,stage]:
        for p in base.rglob('LEASE.json'):
            j=read(p);assert j['status']=='CLOSED';all_leases.append(dict(entry=base.name,relative=str(p.relative_to(base)),SHA256=sha(p),status=j['status']))
    pids=[]
    for p in [old/'SUPERVISOR.private.json',old/'worker/SUPERVISOR.private.json',stage/'SUPERVISOR.private.json',stage/'worker/SUPERVISOR.private.json',card/'NATIVE_REQUEST.json']:
        if p.exists():
            pid=int(read(p)['pid']);assert not Path('/proc',str(pid)).exists();pids.append(pid)
    unit=subprocess.run(['systemctl','--user','show','wm02-V97-D9-02.service','-p','MainPID','-p','ActiveState','-p','ControlGroup'],capture_output=True,text=True,check=True).stdout
    assert 'MainPID=0'in unit and 'ActiveState=inactive'in unit and 'ControlGroup=\n'in unit
    # Seal the one genuinely consumed Teacher prefix as evidence, not an admitted dataset.
    row=roles[1];query=native/'g7-queries/0001';meta=read(query/'INPUT_META.private.json');actual=read(query/'QUERY_ACTUAL.private.json')
    following=read(native/'g7-queries/0002/INPUT_META.private.json');complete_boundary(following,actual)
    assert row['prestate_origin']=='STUDENT'and row['genuine_student_visited_correction']and actual['actual_model_generations']==0
    samples={x['native_end_step']:x for x in map(json.loads,(native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines())}
    with np.load(query/'INPUT.npz',allow_pickle=False)as f:
        frame=f['policy_from_world'];reference=f['accepted_reference_TCP'];actual_tcp=np.linalg.inv(frame)@matrix10(f['state_eef10'])
    target=np.full((40,10),np.nan,np.float64);mask=np.arange(40)<10;errors=[]
    for k in range(10):
        sample=samples[meta['native_step']+25*(k+1)];world=matrix10(sample['installed_EEF10'])
        intended=np.eye(4);intended[:3,3]=actual_tcp[:3,3]+world[:3,3]-reference[:3,3]
        intended[:3,:3]=actual_tcp[:3,:3]@reference[:3,:3].T@world[:3,:3]
        policy=frame@intended;target[k,:3]=policy[:3,3];target[k,3:9]=policy[:2,:3].reshape(6)
        width=.044*sample['installed_EEF10'][9];target[k,9]=(width-.002)/.040
        replay=np.linalg.inv(frame)@matrix10(target[k]);replay[:3,3]+=reference[:3,3]-actual_tcp[:3,3]
        replay[:3,:3]=reference[:3,:3]@actual_tcp[:3,:3].T@replay[:3,:3]
        errors.append([np.linalg.norm(replay[:3,3]-world[:3,3]),Rotation.from_matrix(replay[:3,:3].T@world[:3,:3]).magnitude(),
            abs(.002+.040*target[k,9]-width)])
    error=np.max(errors,axis=0);assert np.all(error<[1e-10,1e-10,1e-12])
    output.mkdir(mode=0o700)
    with(output/'ONE_REAL_CORRECTION_EVIDENCE_NOT_TRAIN.npz').open('xb')as f:np.savez_compressed(f,target_policy_H40=target,actual_consumed_mask=mask)
    total=s['model_process_seconds']+old_close['model_process_seconds']+s['noise_GPU_seconds']
    public=dict(schema='V97_D9_FIRST_NATIVE_QUALIFICATION_SETTLED_ACTUAL',client_date_sgt='2026-12-01',
        approved_plan_SHA='f4d3d07643cc294998020aa0e42701ccb366f671',runtime_commit='cb706ba71d27a9600a169200f47f54113c202def',
        World_starts=1,native_ticks=6453,student_combo_queries=2,experience_components_START=6,experience_components_COMPLETE=6,
        confirmed_P10=3,confirmed_atoms=30,actual_roles=['STUDENT','TEACHER','STUDENT'],
        genuine_correction_P10=1,Teacher_continuation_P10=0,original_full_trace_ACK_contact_integrity=True,
        illegal_contact=False,technical_native_failure=True,shutdown_clean=True,
        required_S_T_S_T_qualification=False,D9_data_gate_pass=False,new_F9_training_ready=False,
        first_failure='UPPER_CONTINUOUS_TEACHER_CLOCK_DID_NOT_OBSERVE_INTERVENING_REAL_STUDENT_P10',
        preserved_original_failure=str(r['failure']).splitlines()[-1],remaining_two_F2_not_started=True,
        F9_four_natural_not_started=True,no_automatic_qualification_retry=True,
        old_entry_zero_World_zero_model=True,old_entry_model_process_seconds=old_close['model_process_seconds'],
        entry02_model_process_seconds=s['model_process_seconds'],real_CUDA_noise_seconds=s['noise_GPU_seconds'],
        new_experience_GPU_seconds_charged_once=total,original_natural8_unchanged=True,
        original_natural_ticks=190265,combined_natural_and_D9_starts=9,combined_natural_and_D9_ticks=190265+6453,
        combined_experience_components=1350+6,combined_experience_GPU_seconds=3374.1227971492335+total,
        formal_updates=2500,new_formal_updates=0,fixed_START=2364,fixed_COMPLETE=2362,new_fixed_component_calls=0,
        five_leases_closed=all_leases,known_recorded_PIDs_absent=pids,unit_inactive_empty_cgroup=True,
        independent_one_real_correction_mapping_max_error_m_rad_m=error.tolist(),
        one_correction_evidence_SHA256=sha(output/'ONE_REAL_CORRECTION_EVIDENCE_NOT_TRAIN.npz'),
        one_real_prefix_not_admitted_training_dataset=True,old_failed_F1_not_autonomous_failure_or_success=True,
        old_natural_5F1_success_3F2_unsafe_not_relabelled=True,model_calls_this_audit=0,physics_ticks_this_audit=0,optimizer_updates_this_audit=0,
        source_SHA256=sha(Path(__file__)))
    write(output/'PUBLIC_ACTUAL.json',public)
    print(json.dumps({k:public[k]for k in ['World_starts','native_ticks','actual_roles','genuine_correction_P10','new_experience_GPU_seconds_charged_once','independent_one_real_correction_mapping_max_error_m_rad_m']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
