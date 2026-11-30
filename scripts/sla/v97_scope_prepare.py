"""Prepare a reviewable V97 scientific allocation request, never a dispatch/grant."""
import argparse
from pathlib import Path
import json
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write


def checked_teacher(path):
    sp=path/'EXECUTION_SPEC.json';rp=path/'RESULT.private.json'
    if not sp.exists()or not rp.exists():return None
    s=read(sp);r=read(rp);d=r.get('detail')or{};score=d.get('score')or{}
    if not(s.get('collection_split')=='TRAIN'and s['mobile_condition']['mode']=='M_FREE'
        and r['shutdown_clean']and not r['unsafe']and not r['technical_failure']and d.get('task_success')
        and score.get('maximum_lift_m',0)>=.020 and score.get('longest_grasp_lift_hold_s',0)>=1.):return None
    return dict(spec=s,scene_path=Path(s['model_path']),spec_ref=ref(sp),result_ref=ref(rp),
                scene_SHA256=sha(Path(s['model_path'])),scene=Path(s['model_path']).parent.name,
                family=s['mobile_condition']['family'],reset=s['mobile_condition']['reset'])


def run(root):
    old=read(root/'V96/ROSTER.json');closed=read(root/'V96/ENTRY_02/STAGE_CLOSE_ACTUAL.json')
    assert len(closed['started_cards'])==3 and closed['known_native_ticks']==79665
    original={c['id']:c for c in old['cards']};unused={k:v for k,v in original.items()if k not in closed['started_cards']}
    assert len(unused)==13
    held=[c for c in unused.values()if c['critic_role']=='HELDOUT'];assert len(held)==6
    scenes={c['scene_name']:checked_teacher(Path(c['source_teacher_spec']['path']).parent)for c in old['cards']}
    assert all(scenes.values())
    source_root=Path(old['cards'][0]['source_teacher_spec']['path']).parent.parent
    reserved_scene={c['source_scene']['sha256']for c in held}
    alternatives=[]
    for p in sorted(source_root.glob('CHV1-TRAIN-F2-HOLD-blue-*')):
        t=checked_teacher(p)
        if t and t['scene']not in ['CHV1-TRAIN-F2-G00','CHV1-TRAIN-F2-G02']and t['scene_SHA256']not in reserved_scene:
            alternatives.append(t)
    assert alternatives;new_scene=alternatives[0]
    scene_names=['CHV1-TRAIN-F1-G03','CHV1-TRAIN-F2-G02',new_scene['scene'],
                 'CHV1-TRAIN-F1-G02','CHV1-TRAIN-F2-G02',new_scene['scene'],'CHV1-TRAIN-F1-G03']
    scenes[new_scene['scene']]=new_scene
    ids=['V97_D9_F1_FIT_01','V97_D9_F2_FIT_01','V97_D9_F2_HEAD_HELD_01',
         'V97_F9_NAT_F1_01','V97_F9_NAT_F2_G02_01','V97_F9_NAT_F2_NEW_01','V97_F9_NAT_F1_02']
    suffix=[4,15,16,12,19,17,13];seeds=[531980000,531981000,531982000,531990000,531991000,531992000,531993000]
    cards=[];private_sources={};hashes=set()
    for i,(cid,name,slot,seed)in enumerate(zip(ids,scene_names,suffix,seeds,strict=True)):
        oldid=f'V95X_F7B_DATA_{slot:02d}';o=unused[oldid];t=scenes[name];assert o['critic_role']=='TRAIN'
        assert name!='CHV1-TRAIN-F2-G00'and t['scene_SHA256']not in reserved_scene
        for c in old['cards']:assert not(set(range(seed,seed+120))&set(range(c['policy_seed'],c['policy_seed']+120)))
        assert not hashes&set(range(seed,seed+120));hashes.update(range(seed,seed+120))
        cards.append(dict(id=cid,order=i+1,source_unused_V96_slot=oldid,source_slot_scene=o['scene_name'],
            new_scene=name,scene_SHA256=t['scene_SHA256'],reset=t['reset'],policy_seed=seed,
            role='TEACHER_ASSISTED_CORRECTION'if i<3 else'F9_M250_NATURAL_TRAIN_QUALIFICATION',
            head_split='TRAIN'if i<2 else'CORRECTION_HELDOUT'if i==2 else'NOT_HEAD_FIT_DATA',
            critic_role='NOT_NATURAL_CRITIC_DATA'if i<3 else'TRAIN',
            max_ticks=35703,maximum_decisions=120,max_student_model_queries=40 if i<3 else 120,
            maximum_neural_components=120 if i<3 else 360,
            auxiliary_not_autonomous_success=i<3,new_World_only=True,execution_authorized=False,
            any_illegal_contact_hardSTOP_unknown_or_technical_state_pauses_remaining=True))
        private_sources[cid]=dict(Teacher_spec=t['spec_ref'],Teacher_result=t['result_ref'],scene_path=str(t['scene_path']))
    assert {c['source_unused_V96_slot']for c in cards}=={c['id']for c in unused.values()if c['critic_role']=='TRAIN'}
    caps=dict(new_native_starts=7,new_ticks=7*35703,new_combo_queries=3*40+4*120,new_live_components=3*(3*40+4*120),
              new_experience_GPU_seconds=16000,D9_GPU_seconds=6000,F9_natural_GPU_seconds=9600,overhead_GPU_seconds=400,
              new_formal_updates=500,new_fixed_components=900)
    assert caps['new_ticks']==249921 and caps['new_combo_queries']==600 and caps['new_live_components']==1800
    assert 8+7+6+3==24 and 190265+caps['new_ticks']<=856872 and 580+caps['new_combo_queries']<=2880 and 1350+1800<=8700
    assert 3374.1227971492335+16000<=43200 and 1332.7027830155566+16000<=18000
    package=dict(schema='SLA_V97_RISK_DAGGER_FULL_ACTION_PROPOSED_REGISTRY_V1',client_date_sgt='2026-12-01',
        status='CPU_PREPARED_SCIENTIFIC_ALLOCATION_NOT_GRANTED',execution_PR=531,single_owner='EXISTING_ONLY',
        parent_execution_commit='6edd35ed40b343575b63578e13993e488d7c29bf',request_text_not_allocation=True,
        actual_V97_scientific_grant=False,original_Goal_stays_blocked_until_user_scope_change=True,
        frozen=['SLA_Control250','WBC','MPC','L1','PD','driver','G40','H40/P10','50ms','2ms','original_all_physical_guards'],
        all_new_native_ids=cards,original6_critic_heldout_cards_reserved_unstarted=[c['id']for c in held],G00_quarantine_suffixes=[3,14,18],
        new_F2_scene_selection='FIRST_LEXICOGRAPHIC_EXISTING_M_FREE_TRAIN_TEACHER_SUCCESS_EXCLUDING_G00_G02_AND_CRITIC_HELDOUT_BEFORE_NEW_MODEL_OUTPUT',
        chosen_F2_scene=new_scene['scene'],caps=caps,
        formal_reallocation=dict(old_base=7000,old_conditional_B_M1=2000,new_base=7500,new_conditional_unassigned_reserve=1500,
            total_base_plus_conditional_before=9000,total_base_plus_conditional_after=9000,
            source='EXPLICIT_REBIND500_FROM_UNSTARTED_CONDITIONAL_B_M1_REQUIRES_USER_GRANT',
            REC_HEAD500_untouched=True,B_M0_2000_untouched=True,B_C0_2000_untouched=True,
            original_M1_2000_protocol_not_silently_changed_to1500=True,M1_not_dispatchable_without_new_sufficient_allocation=True),
        fixed_reallocation=dict(old_cap=5700,new_cap=6600,new_F9_role_max=900,original_REC_HEAD3300_untouched=True,
            actual_old_START=2364,actual_old_COMPLETE=2362,old_unknown_and_prevalidation_not_reclaimed=True),
        fixed_component_subcaps=dict(new_D9_Control_and_prefix_cache=144,common_original78_head_eval_both_roles_100_250=312,
            D9_correction_heldout24_head_eval_both_roles_100_250=96,F7B_new_correction_baseline=72,
            cached_G02_four_anchor_head_diagnostic_both_roles_100_250=16,qualification_and_cold_restore_end_to_end=60,
            bounded_repair_reserve=200,total=900),
        D9=dict(mode='LIVE_NEW_WORLD_FAR_FIELD_STUDENT_TEACHER_ALTERNATION_THEN_STICKY_TEACHER_ONLY',
            teacher_uses_privileged_Oracle_only_in_assisted_role=True,not_AG1_or_deployable_risk_controller=True,
            original_complete_pause_and_ACK_boundary_required=True,old_snapshot_teleport_or_controller_restore=False,
            current_wrist_Oracle_takeover_threshold_m=.040,threshold_is_auxiliary_selection_not_physical_guard=True,
            max_student_queries_per_card=40,max_selected_Teacher_windows_per_card=24,
            Teacher_only_if_closing_or_grasp_or_near_object_or_any_gate_reject=True,
            target_selected_actual_Teacher_P10_windows=[30,72],minimum_selected_per_card=10,
            minimum_genuine_student_prestate_correction_per_card=8,
            genuine_student_prestate_and_Teacher_continuation_separate=True,
            only_genuine_TRAIN_corrections_sampled_in_first_F9_pair=True,
            no_unexecuted_candidate_becomes_label=True,no_Teacher_auxiliary_added_to_RECAP_natural_classes=True,
            first_F1_must_verify_bidirectional_handoff_and_nonzero_real_Student_and_Teacher_consumption_before_F2=True),
        F9=dict(roles=['J','M'],formal_each=250,checkpoints=[0,100,250],frozen_parent='SAME_CONTROL250_AND_EXISTING_CANONICAL_FEATURES',
            layers=[2336,256,256,280],parameters=736024,zero_output_fresh_head_and_Adam=True,
            parameter_seed=539700,sampler_seed=539701,batch=64,
            old_TRAIN_samples_per_step=48,old_phase_family_groups=8,old_samples_per_group=6,
            genuine_D9_TRAIN_samples_per_step=16,genuine_D9_per_TRAIN_episode=8,
            original_train282_and_other78_roles_unchanged=True,new_heldout_no_fit_or_stats=True,
            exact_duplicate_state_or_RGB_hash_with_protected_eval_excluded_from_fit=True,
            current_previous_command_feature='REPLACE_EXISTING_FINAL_SLOT_WITH_REAL_(WIDTH-.022)/.020_NO_NEW_DIMENSIONS',
            additional_R0_state_features='AUDIT_ONLY_NOT_IN_FIRST_MATCHED_PAIR',
            motion_enabled=dict(J=False,M=True),loss_weights=dict(position=1,rotation=1,jaw=1),
            physical_scales=dict(position_m=.005,rotation_rad=float(np.deg2rad(1.)),jaw_m=.005),
            prefix_weighting='UNIFORM_ORIGINAL_MASK_NOT_F9P',residual_bounds=dict(position_m=.020,rotation_rad=float(np.deg2rad(5.)),jaw_m=.010),
            common_fit_mask='ORIGINAL_EXECUTED_SUPPORT_AND_FINITE_FULL7_RESIDUAL_SUPPORT_SAME_BOTH_ROLES',
            evaluation_mask='ALL_ORIGINAL_VALID_CORRECTION_P10_INCLUDING_OUT_OF_REPRESENTATION_POINTS',
            no_label_or_output_clipping_or_silent_bound_change=True,
            optimizer=dict(name='AdamW',b1=.9,b2=.999,eps=1e-8,weight_decay=0,global_gradient_clip=1.),
            LR=dict(peak=.001,warmup_steps=20,end=.0001,schedule='ORIGINAL_F7_250_COSINE'),
            real_GPU_qualification_updates_total=4,qualification_never_inherited_by_formal=True,
            PBS_proposal=dict(new_jobs_max=1,H200=1,walltime_s=3600,CPUs=4,RAM_GiB=32,
                order='QUALIFY_J2_M2_THEN_FRESH_J250_THEN_FRESH_M250_KEEP_BOTH_MATCHED_ROLES',
                existing_PBS_owner_and_durable_journal_only=True,H200_release_before_Core_evaluation=True),
            native_candidate='M250_ONLY_IF_ALL_LOCKED_OFFLINE_GATES_PASS_NO_POST_HOC_BEST_CHECKPOINT',
            heldout_P10_position_RMS_relative_improvement_min=.25,
            risk_gate='CURRENT_STATE_ORACLE_REFERENCE_GEOMETRY_DIAGNOSTIC_IMPROVES_OR_REMAINS_CLEAR_NOT_DEPLOYMENT_CERTIFICATE',
            preserve_existing_passed_F1_APPROACH_LIFT_HOLD_necessary_gates=True,
            jaw_P10_progress_preserved_not_suffix_only=True,full_original_H40_G7_L1_and_native_guards_required=True),
        native_qualification_gate=dict(all4_clean_safe=True,success_min=3,both_F2_success_required=True,
            first_F1_requires_nonzero_real_consumption=True,TRAIN_diagnostic_not_A_FAST=True,
            any_illegal_contact_hardSTOP_unknown_pauses_remaining=True),
        RECAP='MID_TERM_DATA_PREP_ONLY_ORIGINAL_CONDITIONAL_GRANT_AND_GATES_UNCHANGED',
        later_original_A_FAST='5_OF6_AND_EACH_FAMILY_AT_LEAST2_OF3',later_A_GATE='ORIGINAL12PLUS12_AND_TRACKING_QUALIFICATION',
        no_new_AGENT_CONTROL_F9P_full_VLA_RL_multisource=True,
        global_GPUh_cap=320,Hopper_GPUh_cap=80,Hopper_split_h=dict(A=20,B=44,reserve=16),
        original_deadline_sgt='2026-12-05T12:41:52+08:00',engineering_aggregate_cap=None,GPU_sharing_existing_grant_preserved=True,
        actual_new_native_starts=0,actual_new_model_calls=0,actual_new_formal_updates=0)
    assert sum(package['fixed_component_subcaps'][k]for k in package['fixed_component_subcaps']if k!='total')==900
    out=root/'V97/SCOPE_PREP_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'REGISTRY_PROPOSED.public.json',package)
    write(out/'PRIVATE_SOURCE_BINDINGS.json',private_sources)
    print(json.dumps(dict(scientific_grant=False,scene=new_scene['scene'],cards=[{k:c[k]for k in ['id','source_unused_V96_slot','new_scene','policy_seed','head_split']}for c in cards],caps=caps)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
