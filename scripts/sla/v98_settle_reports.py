"""Build the public NIGHT index from exact site receipts; never run experiments."""
import hashlib
import json
from pathlib import Path


def run():
    p=Path('reports/SLA_V92_SLA_BASE_FIRST_POLICY/V98')
    def read(n):return json.loads((p/n).read_text(encoding='utf-8'))
    def ref(n):return dict(file=n,sha256=hashlib.sha256((p/n).read_bytes()).hexdigest())
    def write(n,v):(p/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    s=read('D9_CLOCK_SUCCESSOR_SETTLEMENT_ACTUAL.json');w=read('WM_E_TASK_PREDICTION_ACTUAL.json')
    b=read('WM_E_FEATURE_BLOCKS_ACTUAL.json');c=read('D9_FUTURE_NATIVE_CPU_R2_ACTUAL.json')
    x=read('RUNTIME_POLICY_COMPATIBILITY_ACTUAL.json');contract=read('EXECUTOR_CONTRACT_ACTUAL.json')
    aggregates={}
    for k in ['arm_position_lookahead_0.15s','arm_feedforward_velocity_factor_0.4','base_pose_lookahead_0.3s_IMU_VERTICAL_OFFSET']:
        vals=[e['compatibility'][k]for e in x['episodes']];n=sum(v['n']for v in vals)
        matches=sum(round(v['n']*v['compatible_at_1e_5_fraction'])for v in vals)
        aggregates[k]=dict(n=n,compatible_n=matches,fraction=matches/n,maximum_per_episode_p95=max(v['p95']for v in vals))
    contract['night_runtime_policy_compatibility']=dict(evidence=ref('RUNTIME_POLICY_COMPATIBILITY_ACTUAL.json'),
        episodes=11,aggregate=aggregates,controller_selected_policy_ID_still_missing=True,
        minimum_over_observed_prior_candidates_not_actual_selection_proof=True)
    contract['coordinate_semantics']=dict(nominal_trunk_to_IMU_m=[-.02557,0,.04232],nominal_IMU_to_MPC_mount_m=[.07557,0,.05768],
        nominal_trunk_to_mount_sum_m=[.05,0,.1],parameter_basis='HASH_MATCHED_SOURCE_AND_ARCHIVED_COMMAND_COMPATIBILITY',
        empirical_rigid_transform_disagreement_max_m=max(e['measured_MPC_mount_vs_trunk_rigid_offset_error_m']['maximum']for e in x['episodes']),
        simultaneous_sensor_or_FK_identity_not_proven=True,height_42_32mm_not_proven_control_or_FK_error=True)
    write('EXECUTOR_CONTRACT_ACTUAL.json',contract)
    stage=read('D9_CLOCK_SUCCESSOR_STAGE_CLOSE_ACTUAL.json')
    cards=[dict(stage['results'][0],status='TECHNICAL_FAILURE_CLEAN_TERMINAL',roles=s['roles'],
        raw_genuine_corrections=1,admitted_corrections=0,selected_genuine_zero_in_stage_due_to_missing_final_data_file=True)]
    ids=['V97_D9_F2_FIT_01','V97_D9_F2_HEAD_HELD_01','V97_F9_NAT_F1_01','V97_F9_NAT_F2_G02_01','V97_F9_NAT_F2_NEW_01','V97_F9_NAT_F1_02']
    cards+=[dict(id=i,status='NOT_STARTED_F1_GATE_FAILED',native_ticks=0,model_requests=0)for i in ids]
    actual=dict(schema='V98_NIGHT_RESULT_ACTUAL_V1',date_sgt='2026-12-01',PR=531,
        campaign_status='FAILURE_BRANCH_SETTLED_WITH_ACTUAL_CPU_SCIENCE',autonomous_mobile_manipulation_goal_achieved=False,
        allocation=ref('USER_NIGHT_ALLOCATION_ACTUAL.json'),execution_commit='d73206f93a62773d8509df690951c07e4643ae54',
        night_start_epoch=1796065859,maximum_end_epoch=1796094659,original_project_deadline_epoch=1796445712,
        native_cards=cards,unknown_native_results=0,
        D9_failure='Native lazy import of unavailable SciPy before second Teacher takeover',
        not_evidence_of_WBC_or_policy_inability=True,
        F9_J250=dict(status='NOT_STARTED_DATA_NOT_ADMITTED',engineering_updates=0,formal_START=0,formal_COMPLETE=0,checkpoints=[]),
        F9_M250=dict(status='NOT_STARTED_DATA_NOT_ADMITTED',engineering_updates=0,formal_START=0,formal_COMPLETE=0,checkpoints=[]),
        F9_fixed_offline_components_used=0,F9_natural_starts=0,new_Hopper_PBS_jobs=[],
        future_CPU_candidate=dict(evidence=ref('D9_FUTURE_NATIVE_CPU_R2_ACTUAL.json'),status='NOT_ADMITTED_NO_REPLACEMENT_SAMPLE',
            actual_native_import_repaired_with_existing_numpy_geometry=True,original_full_H40_pass=c['candidate_original_full_H40_pass'],
            rejection=c['candidate_rejection'],observed=c['span_diagnostic'],
            exact_previously_consumed_Teacher_replay_error=c['replayed_executed_Teacher_program_max_abs_error']),
        WM_E=dict(primary_evidence=ref('WM_E_TASK_PREDICTION_ACTUAL.json'),
            episodes=20,Teacher_episodes=14,Student_episodes=6,scene_groups=14,shared_anchors_per_horizon=1383,
            horizons_ms=[50,150,500],matched_fits=84,mechanism_gate_pass=True,
            primary_relative_improvement=w['primary_500ms_TCP_RMSE_relative_improvement'],
            family_relative_degradation=w['family_relative_degradation'],
            not_independent_release_or_task_success_or_causal_control_feature_effect=True,
            post_result_block_diagnostic=ref('WM_E_FEATURE_BLOCKS_ACTUAL.json'),post_result_block_fits=252,
            prior_completed_base_Ridge_fits_reused=42,new_task_and_block_fits=336,
            neural_optimizer_updates=0,physics_ticks=0,GPU_seconds=0,
            recorded_peak_predictor_RSS_kB=max(w['peak_RSS_kB'],b['peak_RSS_kB']),
            predictor_and_block_CPU_wall_seconds=w['CPU_wall_seconds']+b['CPU_wall_seconds'],CPU_affinity=[18,19],
            maximum_authorized_cores=4,maximum_authorized_memory_bytes=16*1024**3,maximum_authorized_wall_seconds=7200),
        executor_policy_diagnostic=dict(evidence=ref('RUNTIME_POLICY_COMPATIBILITY_ACTUAL.json'),
            episodes=11,CPU_wall_seconds=x['CPU_wall_seconds'],compatibility=aggregates,selected_policy_ID='NOT_EXPORTED'),
        usage=dict(new_native_starts=1,new_native_ticks=6453,new_student_combos=2,new_component_START=6,new_component_COMPLETE=6,
            new_GPU_seconds=s['new_GPU_seconds'],new_resident_model_GPU_seconds=stage['model_process_seconds'],
            new_noise_GPU_seconds=s['new_GPU_seconds']-stage['model_process_seconds'],
            cumulative_D9_GPU_seconds=s['D9_cumulative_GPU_seconds'],D9_GPU_cap_seconds=6000,
            cumulative_experience_GPU_seconds=s['V97_experience_GPU_seconds_including_natural'],experience_GPU_cap_seconds=16000,
            V97_native_starts_used=2,V97_start_cap=8,V97_ticks_used=12906,V97_tick_cap=285624,
            V97_combos_used=4,V97_combo_cap=640,V97_components_used=12,V97_component_cap=1920,
            full_experience_starts_used=10,full_experience_start_cap=24,
            full_experience_ticks_used=203171,full_experience_tick_cap=856872,
            full_experience_combos_used=584,full_experience_combo_cap=2880,
            full_experience_components_used=1362,full_experience_component_cap=8700,
            formal_updates_unchanged=2500,formal_base_cap=7500,conditional_unallocated_reserve=1500,
            fixed_offline_START_unchanged=2364,fixed_offline_COMPLETE_unchanged=2362,fixed_offline_cap=6600,
            REC_HEAD_B_M0_B_C0_untouched=True,global_GPU_cap_hours=320,Hopper_GPU_cap_hours=80),
        all_original_lower_controls_and_physical_guards_frozen=True,old_STOP_World_never_resumed=True,
        original_single_owner_Journal_WorldLock_dispatcher_reused=True,
        final_site_state=ref('FINAL_SITE_STATE_ACTUAL.json'),
        Hopper_readonly_observation=dict(epoch=1796067147,user='e1192548',qselect_returned_job_IDs=[],no_new_submission=True),
        F10_formal='NOT_ALLOCATED_F9_NOT_COMPLETED',WM_control_deployment=False,
        next_priority='Teacher upper handoff feasibility within original H40 bound; a new native successor needs a separate science allocation',
        missing_dependency='actual F1 S->T->S->T plus >=8 genuine corrections; no free replacement after physical/model effects',
        evidence=[ref(n)for n in ['EXECUTOR_CONTRACT_ACTUAL.json','CORRECTION_COVERAGE_NIGHT_ACTUAL.json','D9_CLOCK_SUCCESSOR_SETTLEMENT_ACTUAL.json','F10_STATE_PORT_AUDIT_NOT_ALLOCATED.json']])
    write('NIGHT_RESULT_ACTUAL.json',actual)
    print('NIGHT_SETTLED',aggregates)


if __name__=='__main__':run()
