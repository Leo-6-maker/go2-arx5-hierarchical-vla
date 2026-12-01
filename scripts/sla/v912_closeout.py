"""Settle the real failed100 branch and all authorized R1 evidence."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_study import write


def rms(squares):return float(1000*np.sqrt(np.mean(squares)))


def run(root):
    r=root/'V912';out=r/'FINAL_01';assert not out.exists();out.mkdir(mode=0o700)
    gate=read(r/'R1_STEP0100_GATE_ACTUAL.json');assert not gate['actual_gate_passed']
    hopper=read(r/'R1_HOPPER_CLOSURE_ACTUAL.json');core=read(r/'R1_CORE_CLOSURE_ACTUAL.json')
    assert hopper['step250_NOT_STARTED']and not hopper['live_owner_jobs']and not core['model_native_workers']and not core['GPU_compute']
    states=r/'STATES_01';proof=read(states/'TRANSFER_ACTUAL.json');assert proof['job_state']=='F'and int(proof['exit'])==0
    events=[json.loads(x)for x in(states/'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
    formal=[x for x in events if x['event']=='COMPLETE'and x['kind']=='FORMAL']
    assert len(formal)==100 and all(x['finite']and x['jaw_output_gradient']==0 and x['jaw_output_parameter_activity']==0 for x in formal)
    visits=[json.loads(x)for x in(states/'VISITS.jsonl').read_text().splitlines()if json.loads(x)['kind']=='FORMAL']
    original=np.load(root/'V910/F9_DATA_01/VISITS.npy');assert len(visits)==100
    assert all(x['step']==i and np.array_equal(x['indices'],original[i])for i,x in enumerate(visits))
    calls=[json.loads(x)for x in(r/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    starts=sum(x['kind']=='START'for x in calls);complete=sum(x['kind']=='COMPLETE'for x in calls)
    assert(starts,complete)==(291,290)and starts<=432
    scores={str(step):read(r/f'EVAL_STEP{step:04d}/SCORE_V02_ACTUAL.json')for step in [0,100]}
    assert scores['0']['all_retention_pass']and not scores['100']['all_retention_pass']
    roster=read(r/'PREPARED_01/EVALUATION_ROSTER.private.json')
    full={str(step):read(r/f'EVAL_STEP{step:04d}/FULL_COMPOSITE_ACTUAL.json')for step in [0,100]}
    assert sum(x['full_requests']for x in full.values())==5
    for name,src in [('R1_BINDING_ACTUAL.json',r/'R1_PUBLIC_BINDING_ACTUAL.json'),
        ('R1_USER_ALLOCATION_ACTUAL.json',r/'R1_USER_ALLOCATION_ACTUAL.json'),
        ('R1_CPU_QUALIFICATION_ACTUAL.json',r/'R1_CPU_QUALIFICATION_ACTUAL.json'),
        ('R1_STEP0100_GATE_ACTUAL.json',r/'R1_STEP0100_GATE_ACTUAL.json'),
        ('R1_CORE_CLOSURE_ACTUAL.json',r/'R1_CORE_CLOSURE_ACTUAL.json'),
        ('R1_HOPPER_CLOSURE_ACTUAL.json',r/'R1_HOPPER_CLOSURE_ACTUAL.json'),
        ('R1_MASK_AND_FAMILY_SUPPORT_ACTUAL.json',r/'R1_MASK_AND_FAMILY_SUPPORT_ACTUAL.json'),
        ('R1_SAVED_WITNESS_RAW_AUDIT_ACTUAL.json',r/'R1_SAVED_WITNESS_RAW_AUDIT_ACTUAL.json'),
        ('R1_RAW_ADMITTED_WITNESS_DIAGNOSTIC_ACTUAL.json',r/'R1_RAW_ADMITTED_WITNESS_DIAGNOSTIC_ACTUAL.json'),
        ('R1_CACHE_RECOMPUTATION_ACTUAL.json',r/'CACHE_AUDIT_01/ACTUAL.json'),
        ('R1_RGB256_TECHNICAL_REPAIR_ACTUAL.json',r/'RGB256_REPAIR_ACTUAL.json'),
        ('R1_EVALUATION_EVENT_SYNC_ACTUAL.json',r/'EVALUATION_EVENT_SYNC_ACTUAL.json')]:shutil.copyfile(src,out/name)
    qual=read(states/'R1_QUALIFICATION_ACTUAL.json');qual.update(actual_GPU_device=read(states/'GPU_STARTED.json')['device'],
        actual_PBS_job=proof['job'],Core_full_formal0_and100_independent_restore=True,
        checkpoint_transfer_SHA256=sha(states/'TRANSFER_ACTUAL.json'),no_formal_inheritance_of_engineering_verified=True)
    write(out/'R1_QUALIFICATION_ACTUAL.json',qual)
    terminal=dict(schema='V912_R1_FORMAL_TERMINAL_ACTUAL',status='CLOSED_AT100_REQUIRED_RETENTION_FAILED',
        job=proof['job'],job_state='F',Exit_status=proof['exit'],resources_used=proof['resources_used'],execution_host=proof['execution_host'],
        authorized_formal_max=250,actual_formal_updates=100,actual_engineering_updates=2,engineering_zero_probes=1,
        formal_START=100,formal_COMPLETE=100,formal_visits=6400,old_visits=4800,new_genuine_visits=1600,
        all_visits_match_original_first100_of250=True,all_finite=True,all_jaw_output_gradients_and_parameters_zero=True,
        fresh_head_seed=539700,fresh_Adam=True,parameters=736024,full_checkpoints=[0,100],STEP250='NOT_STARTED',
        conditional150_unspent_and_not_reallocated=True,no100_model_release_or_native_admission=True,
        first_and_last_recorded_batch_loss=[formal[0]['loss'],formal[-1]['loss']],different_batches_not_matched_loss_comparison=True,
        original250_cosine_LR_curve_not_shortened=True,checkpoint100_SHA256=gate['checkpoint100_SHA256'])
    write(out/'R1_FORMAL_TERMINAL_ACTUAL.json',terminal)
    fixed=dict(schema='V912_R1_FIXED_EVALUATION_ACTUAL',steps=scores,STEP250=dict(status='NOT_STARTED_BECAUSE_GATE100_FAILED',calls=0),
        component_START=starts,component_COMPLETE=complete,real_neural_components_completed=complete,
        known_pre_network_validation_rejection_START=1,unknown_neural_executions=0,
        charged_failed_START_not_refunded=True,registered_R1_cap=432,unused_R1_slots=432-starts,
        full_composite=full,full_CHECKS_completed=5,conditional250_full_CHECKS_NOT_STARTED=3,
        main_evaluation_R1_HEAD_calls=272,independent_same_endpoint_R1_cache_calls=3,
        extra_frozen_COMPONENTS=15,actual_immutable_input_roster=read(r/'PREPARED_01/EVALUATION_ROSTER.private.json')['full_checks'],
        INPUT_ROWS_each_endpoint=136,compiled_known128_UNKNOWN8=True,
        no_original_G01_or_old78_fit=True,fresh_blind=False,no_new_task_attempts_or_task_success_rate=True,
        main_metrics_not_replaced_by_cache_diagnostic=True)
    write(out/'R1_FIXED_EVALUATION_ACTUAL.json',fixed)
    scale=[]
    for step in [0,100]:
        native=read(r/f'EVAL_STEP{step:04d}/NATIVE_CPU/ACTUAL.private.json')
        for row in native['rows']:
            scale.append({k:v for k,v in row.items()if k not in ['B0_P10_intent','selected_P10_intent']}|dict(step=step))
    write(out/'R1_SCALE_AND_RETENTION_ACTUAL.json',dict(schema='V912_ALL6_ORIGINAL_SCALE_GATE_RESULTS',rows=scale,
        population_per_step=136,steps=[0,100],candidate_checks_planned=1632,
        actual_original_compiles_only_where_real_history_complete=True,UNKNOWN8_each_step_not_filled=True,
        no_new_raw_gate_silently_added_to_selector=True,physical_integrations=0))
    witness=read(root/'V911/FINAL_DELIVERY_04/FEASIBLE_TARGET_WITNESS_ACTUAL.json');data_rows=read(root/'V910/F9_DATA_01/ROWS.json')
    details=[];summary={}
    for family in ['F1','F2','ALL']:
        selected=[];base=[];wsq=[];rowids=[]
        for x in scores['100']['rows']:
            if x['scope']!='TRAIN42':continue
            i=int(x['id'][4:])
            if family!='ALL'and data_rows[i]['family']!=family:continue
            w=next(w for w in witness['rows']if w['id']==x['id']and w['representation']=='POINTWISE')
            selected+=x['selected_position_squared_norm_m2'];base+=x['B0_position_squared_norm_m2'];wsq+=w['selected_score']['position_squared_norm_m2'];rowids.append(x['id'])
        B,R,W=rms(base),rms(selected),rms(wsq)
        summary[family]=dict(rows=len(rowids),points=len(selected),B0_RMS_mm=B,R1_RMS_mm=R,witness_RMS_mm=W,
            fractional_improvement=1-R/B,witness_gap_capture_ratio=(B-R)/(B-W),
            alpha_distribution=dict(Counter(str(x['selected_alpha'])for x in scores['100']['rows']if x['id']in rowids)),
            nonzero_rows=sum(x['selected_alpha']not in(None,0)for x in scores['100']['rows']if x['id']in rowids),
            negative_gap_capture_not_clipped=True,fallback_included=True)
    bad=[x for x in scores['100']['original48_stage']if x['new_rejection']]
    profile=dict(total_new_raw_rejections=len(bad),F1_new_rejections=sum(x['family']=='F1'for x in bad),
        first_failure_channel_k=dict(Counter(str((x['first_temporal_exceedance']['channel'],x['first_temporal_exceedance']['k']))for x in bad)),
        rows=bad,raw_gate_is_not_final_L1_or_WBC_tracking=True)
    write(out/'R1_WITNESS_GAP_ACTUAL.json',dict(schema='V912_R1_WITNESS_GAP_AND_TIMING_ACTUAL',by_family=summary,
        raw_failure_profile=profile,measures_consumed_reference_intent_not_achieved_TCP=True,
        oracle_finite_search_not_global_optimum=True,original_R1_loss_is_actual_Teacher_not_witness_distillation=True,
        current_witness_raw_gate_screen=read(r/'R1_RAW_ADMITTED_WITNESS_DIAGNOSTIC_ACTUAL.json')))
    source_versions={}
    for folder in ['CODE_01','EVAL_CODE_02','EVAL_CODE_03','SCORE_CODE_02','DIAG_CODE_01','DIAG_CODE_02']:
        source_versions[folder]={p.name:sha(p)for p in(r/folder).glob('*.py')}
    settlement=dict(schema='V912_R1_ENGINEERING_AND_SCIENCE_SETTLEMENT_ACTUAL',epoch=time.time(),plan_SHA='324fa04ad8cdb434f6bae8b752c94e7b7275fb22',
        real_PBS_job=proof['job'],actual_H200_walltime_s=55,H200_measurement_scope='Whole small-head qual2/fresh100 PBS; not whole-SLA throughput',
        H200_reserved_seconds=900,prior_A_reserved_seconds=69943,final_A_reserved_seconds=70843,A_cap_seconds=72000,unused_A_reservation_seconds=1157,
        formal_prior=3000,formal_actual_new=100,formal_final=3100,formal_base_cap=7750,reserve_1250_not_spent=True,total_with_reserve_cap=9000,
        conditional_R1_150_closed_not_auto_reallocated=True,engineering_actual_new_updates=2,engineering_zero_probe_START=1,engineering_zero_probe_COMPLETE=1,
        original_engineering_ledger_not_reset=True,prior_V911_separate_CPU_head324_unchanged=True,
        R1_fixed_START=starts,R1_fixed_COMPLETE=complete,R1_cap=432,R1_unused=432-starts,
        prior_fixed_START=2905,prior_fixed_COMPLETE=2902,global_fixed_START=2905+starts,global_fixed_COMPLETE=2902+complete,global_fixed_cap=7032,
        new_known_pre_network_input_rejection=1,new_unknown_neural_forward=0,old_missing3_preserved=True,
        fixed_COMPONENTS_by_kind={name:dict(START=sum(x['kind']=='START'and x['component']==name for x in calls),COMPLETE=sum(x['kind']=='COMPLETE'and x['component']==name for x in calls))for name in sorted({x['component']for x in calls})},
        new_physical_starts=0,new_physics_ticks=0,new_training_data_collections=0,new_model_sources=0,
        actual_optimizer_START=102,actual_optimizer_COMPLETE=102,
        WBC_MPC_RL_PD_driver_L1_G40_model_or_thresholds_changed=False,
        no_stopped_World_resumed=True,no_teacher_assisted_success_claim=True,no_SECOND_scheduler=True,no_assets_deleted=True,
        all9_old_native_leases_CLOSED=core['old9_native_leases_CLOSED'],Core_workers_and_GPU_compute_empty=True,Hopper_live_owner_jobs_empty=True,
        original_deadline_epoch=1796445712,source_versions=source_versions,
        technical_defects_preserved=['pre-pack syntax caught before any GPU work','empty failed source transfer buffer preserved','COMPLETE result synchronization fixed before scientific calls','one RGB224 wrapper START rejected before network; original256 exact resize/state provenance repaired','numpy bool JSON partial file retained; scalar cast only, new SCORE_V02 files'],
        primary_and_gate_not_changed_by_technical_repairs=True,
        original_scorer_SHA256='6bf014ca9f13337943075fe33f37a5bb97014df06860b0b6be05b47fd0a48da3',
        scientific_result='R1_FIRST100_RETENTION_NEGATIVE_CONDITIONAL250_NOT_STARTED',
        files={p.name:sha(p)for p in out.glob('*.json')})
    write(out/'R1_SETTLEMENT_ACTUAL.json',settlement)
    print('R1_CLOSEOUT100_NEGATIVE',json.dumps(dict(gap=summary,raw=profile['first_failure_channel_k'],R1_START=starts,R1_COMPLETE=complete)),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
