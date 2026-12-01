"""Export complete CPU results without private host paths; no new experiment."""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path


def run():
    private=Path('.codex-v99-private');out=Path('reports/SLA_V92_SLA_BASE_FIRST_POLICY/V99');out.mkdir(exist_ok=True)
    def read(p):return json.loads(p.read_text(encoding='utf-8'))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def write(name,x):(out/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    def portable(x):
        if isinstance(x,list):return [portable(v)for v in x]
        if isinstance(x,dict):return {(Path(k).name if k.startswith('/')else k):portable(v)for k,v in x.items()}
        if isinstance(x,str)and x.startswith('/'):
            return 'V99/'+x.split('/V99/',1)[1]if'/V99/'in x else Path(x).name
        return x
    raw=read(private/'RAW_NATIVE_FEASIBILITY_R3.json');prior=read(private/'RAW_NATIVE_FEASIBILITY.json')
    protocol=portable(read(private/'RAW_PRESPEC.json'))
    protocol['public_export_metadata_only']=True
    protocol['original_private_receipt_SHA256']=sha(private/'RAW_PRESPEC.json')
    write('REPLAY_PRESPEC_ACTUAL.json',protocol)
    x=portable(copy.deepcopy(raw));x['private_native_receipt_SHA256']=sha(private/'RAW_NATIVE_FEASIBILITY_R3.json')
    x['public_export_metadata_only']=True;x['physical_runtime_entry_invoked']=False
    x['reference_velocity_semantics']='ACK-joined accepted receiver knots over real consumed intervals; not measured TCP velocity or a known controller-selected MPC policy'
    x['original_controller_selected_policy_ID']='UNKNOWN_NOT_ADDED_BY_THIS_CPU_STUDY'
    x['Teacher_history_replay_query_counts']={r['id']:max(r['queries'])+1 for r in protocol['public_rows']if r['kind']=='TEACHER_CONTINUOUS'}
    x['method_scope_note']=dict(known_D9_cases='Actual previous Teacher commit replayed; external Student P10 clock observed without fake Teacher commit',
        other_Student_cases='Both estimators applied to explicitly fresh hypothetical takeovers; no prior Teacher history is claimed. This extends FD initialization and does not invoke the old helper first-commit early return.',
        normal_Teacher_cases='Actual Teacher history exactly replayed and preserved; external sync is not applied')
    rows=x['rows'];index={(r['id'],r['query'],r['method']):r for r in rows}
    t1=[r for r in rows if r['method']=='T1'];extern=[r for r in t1 if r['kind']!='TEACHER_CONTINUOUS']
    norm=lambda a:math.sqrt(sum(v*v for v in a))
    for r in extern:assert r['actual_reference_velocity_m_s']==r['filter_state']['actual_velocity_m_s']
    assert all(r['actual_reference_seam']['original_limit_comparison_pass']for r in t1)
    common=[r for r in rows if r['method']=='T0'and r['status']=='COMPILE_PASS']
    assert all(r['checks']['static_fixed_root_shadow']['status']==index[r['id'],r['query'],'T1']['checks']['static_fixed_root_shadow']['status']for r in common)
    assert all(r['checks']['G7_margin']==index[r['id'],r['query'],'T1']['checks']['G7_margin']for r in common)
    assert all(r['checks']['native_41point_documents']==index[r['id'],r['query'],'T0']['checks']['native_41point_documents']for r in t1 if r['kind']=='TEACHER_CONTINUOUS')
    x['matched_summary']=dict(unique_real_boundaries=46,episodes=12,scenes_including_known_regression=5,
        T0_compile_pass=43,T1_compile_pass=46,paired_conditions=92,
        independent_Student_audit=dict(episodes=4,scenes=2,boundaries=16,T0_pass=15,T1_pass=16),
        no_new_shadow_failure_on_common43=True,common_G7_jaw_evidence_identical=True,normal_Teacher_20_wire_documents_identical=True,
        maximum_observed_reference_segment_speed_m_s=max(norm(r['actual_reference_velocity_m_s'])for r in extern),
        maximum_actual_seam_translation_acceleration_m_s2=max(norm(r['actual_reference_seam']['translation_acceleration_m_s2'])for r in t1),
        maximum_actual_seam_angular_acceleration_rad_s2=max(norm(r['actual_reference_seam']['angular_acceleration_rad_s2'])for r in t1),
        T1_shadow_status_distribution=dict(Counter(r['checks']['static_fixed_root_shadow']['status']for r in t1)),
        T1_shadow_reasons=dict(Counter(r['checks']['static_fixed_root_shadow'].get('reason','')for r in t1 if r['checks']['static_fixed_root_shadow']['status']!='ORIGINAL_SHADOW_PASS')))
    x['feasibility_domain_limit']=dict(actual_mathematical_INFEASIBLE_cases=0,
        analytic_empty_T1_state_intersection_if_reference_speed_above_m_s=.0075+.15*.25,
        proof='||v|| > command-radius + tau*acceleration-radius implies disjoint balls',
        not_observed_or_synthesized_physical_case=True,
        H40_candidate_rejection_not_proof_of_all_Teachers_or_WBC_infeasibility=True,
        not_generalized_to_all_legal_50mm_s_Student_references=True)
    x['CPU_attempts']=dict(first='Incomplete replay: JSON object_pose list required native NumPy array reconstruction; original error retained, no scientific method changed',
        second_complete_CPU_wall_seconds=prior['CPU_wall_seconds'],third_seam_diagnostic_CPU_wall_seconds=raw['CPU_wall_seconds'],
        third_reuses_exact_matching_second_wire_shadow_certificates=True,not_independent_repeated_trials=True,
        actual_new_physics_ticks=0,actual_new_neural_calls=0,actual_new_optimizer_updates=0,actual_new_Ridge_fits=0)
    write('TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json',x)
    proposal=dict(schema='V99_T1_F1_FRESH_NATIVE_SCIENCE_REQUEST',status='NOT_GRANTED_NOT_STARTED',actual_grant=False,
        scientific_question='Can T1 preserve real S->T->S->T handoffs and yield >=8 genuine corrections under the unchanged executor?',
        card=dict(id='V99_D9_F1_T1_QUAL_01',scene='CHV1-TRAIN-F1-G03',reset=1721046573,policy_seed=531985000,
            max_native_ticks=35703,max_Student_combos=40,max_experience_components=120,split='TRAIN_AUXILIARY_NOT_AUTONOMOUS',fresh_World_only=True),
        only_new_factor='T1 estimated internal filter state on subsequent Student->Teacher returns; original first Teacher initialization and role selector preserved',
        estimator_SHA256=sha(Path('scripts/sla/v99_handoff_estimator.py')),
        prospective_CPU_conditions_pass=True,known_D9_both_original_static_shadows_pass=True,
        all_live_native_admission_and_original_guard_conditions_still_required=True,
        global_experience_caps_request=dict(starts_before=24,starts_requested=25,ticks_before=856872,ticks_requested=892575,
            combos_before=2880,combos_requested=2920,components_before=8700,components_requested=8820),
        original_V97_caps_and_used_counters_not_rewritten=True,
        new_V99_role=dict(starts=1,ticks=35703,combos=40,components=120),
        GPU_request=dict(max_resident_GPU_seconds=1800,source='explicitly reallocate unconsumed D9 GPU allowance, not an increase',
            D9_previous_used_seconds=202.70231154374778,D9_original_cap_seconds=6000,
            D9_unearmarked_remaining_after_requested1800=3997.297688456252,
            global_GPU_hours_unchanged=320,Hopper_hours_unchanged=80,experience_GPU_seconds_unchanged=16000),
        formal_training_delta=0,fixed_offline_delta=0,engineering_request=False,
        no_critic_DATA06_10_or_G00_or_F2_heldout_slot_reassignment=True,
        frozen_control='WBC/MPC/RL/PD/L1/G40 and all original physical and reference guards',
        original_deadline_sgt='2026-12-05T12:41:52+08:00',single_existing_owner_Journal_WorldLock_dispatcher_only=True,
        pass_rules=dict(real_S_T_S_T=True,full_P10_ACK=True,genuine_corrections_at_least=8,selected_Teacher_P10_min=10,
            selected_Teacher_P10_max=24,zero_illegal_contact_or_physical_STOP_or_unknown=True,all_original_data_admission=True),
        on_failure='Preserve terminal and costs, close qualification, no automatic replacement or remaining F2',
        conditional_followups='Only original approved F2 and F9 eligibility may resume after this real gate and original data admission; no automatic new roles',
        CPU_success_not_physical_recovery_or_autonomous_success=True)
    write('F1_T1_NATIVE_SCIENTIFIC_REQUEST.json',proposal)
    write('T0_T1_MATCHED_REPLAY_COMPARISON.json',dict(summary=raw['summary'],matched=x['matched_summary'],
        known_regression=[r for r in rows if r['kind']=='ACTUAL_FAILED_HANDOFF'],
        scope=x['method_scope_note'],all_rows_file='TEACHER_HANDOFF_FEASIBILITY_ACTUAL.json'))
    print('V99_PUBLIC_EXPORT',x['matched_summary'])


if __name__=='__main__':run()
