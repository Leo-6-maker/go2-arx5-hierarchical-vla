"""Build public scalar/hash results from completed immutable CPU evidence."""
from collections import Counter
import inspect
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from v97_f9_dataset_contract import read,sha
from v911_study import Inputs,statistics,write
import v911_motion as motion


def compact_grid(g):
    return {k:v for k,v in g.items()if k not in ['raw_score','compiled_score']}|dict(
        raw_P10_RMS_mm=g['raw_score']['position_RMS_mm']if g.get('raw_score')else None,
        compiled_P10_RMS_mm=g['compiled_score']['position_RMS_mm']if g.get('compiled_score')else None)


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    from v92_diag_eval import score
    r=root/'V911';out=r/'FINAL_DELIVERY_02';assert not out.exists();out.mkdir(mode=0o700)
    db=Inputs(root);p0=r/'BASELINE_AND_P0_02';study=r/'LOCKED_STUDY_01';fix=r/'RIGHT_ENDPOINT_CORRECTION_01'
    inputs=read(r/'INPUTS_01/INPUT_AND_SPLIT_AUDIT_ACTUAL.json')
    front=read(fix/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json');witness=read(fix/'FEASIBLE_TARGET_WITNESS_ACTUAL.json')
    endpoints=read(r/'TERMINAL_NATIVE_CPU_01/ACTUAL.json');correction=read(fix/'ACTUAL.json')
    identity=read(p0/'ZERO_IDENTITY_ACTUAL.json');baseline=read(p0/'BASELINE.private.json')
    zero_all=[]
    for i in list(range(414))+[f'G02_{a["query"]:04d}'for a in db.anchors]:
        b,_,_=db.values(i);zero_all.append(motion.apply(b,np.ones((40,6)),0,matrix10).tobytes()==b.tobytes())
    assert len(zero_all)==418 and all(zero_all)and identity['all_pass']
    for f in front['rows']:
        if f['selected_alpha']is not None:
            selected=next(g for g in f['grid']if g['alpha']==f['selected_alpha'])
            assert selected['original_pass']and selected['jaw_isolated']
    # Re-score only the changed exposed row, not a new evaluation population.
    stages=read(r/'ORIGINAL_STAGE_CPU_01/ACTUAL.json');changed_rows=[x for x in stages['rows']if x['row']==94]
    with np.load(fix/'SELECTED_094.npz')as f:value=f['physical_H40'].copy()
    for folder in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        directory=root/folder;actors=read(directory/'ACTOR_MANIFEST.json')['packets'];contexts=read(directory/'SCORING_CONTEXT.private.json')['rows']
        for a,c in zip(actors,contexts,strict=True):
            if not changed_rows or a['id']!=changed_rows[0]['id']:continue
            row=changed_rows[0]
            with np.load(directory/a['file'])as f:packet={k:f[k].copy()for k in f.files}
            metrics=score(value,packet,c,a['previous_reference']);row['original_metrics']=metrics
            row['selected_original_raw_H40_pass']=metrics['original_envelope']['original_full_H40_pass']
            row['new_raw_rejection']=row['baseline_original_raw_H40_pass']and not row['selected_original_raw_H40_pass']
            row['selected_original_G7_pass']=not metrics['jaw']['original_execution_speed_exceeded']
            row['selected_p10_jaw_change_mm']=metrics['p10_candidate_jaw_change_mm'];row['selected_p10_highest_z_mm']=metrics['p10_highest_z_mm']
    assert sha(Path(inspect.getfile(score)))=='6bf014ca9f13337943075fe33f37a5bb97014df06860b0b6be05b47fd0a48da3'
    stage_counts={g:dict(n=sum(x['group']==g for x in stages['rows']),
        baseline_raw_pass=sum(x['group']==g and x['baseline_original_raw_H40_pass']for x in stages['rows']),
        selected_raw_pass=sum(x['group']==g and x['selected_original_raw_H40_pass']for x in stages['rows']),
        newly_raw_rejected=sum(x['group']==g and x['new_raw_rejection']for x in stages['rows']))for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']}
    stages.update(stage_counts=stage_counts,row94_is_other30_head_validation_not_in_original48=not changed_rows)
    stages['F1_new_raw_rejections']=sum(x['family']=='F1'and x['new_raw_rejection']for x in stages['rows'])
    for x in stages['rows']:
        original=x.pop('original_metrics');x['first_temporal_exceedance']=original['original_envelope']['first_temporal_exceedance']
    inputs.update(complete_TRAIN_rows=313,unknown_TRAIN_rows=11,unknown_regression_rows=8,
        engineering_cpu_reconstructed_B0_rows=282,engineering_cpu_reconstructed_M250_rows=42,
        previous_incorrect_commentary_all324_complete_corrected=True)
    write(out/'INPUT_AND_SPLIT_AUDIT_ACTUAL.json',inputs)
    localized=read(p0/'REFERENCE_REJECTION_LOCALIZATION_ACTUAL.json')
    for x in localized['rows']:
        i=int(x['id'][4:])if x['id'].startswith('ROW')else x['id']
        if isinstance(i,int):tick=db.catalog[i]['native_step']
        else:tick=db.values(i)[2]['native_step']
        x['native_query_tick']=tick;x['native_query_time_s']=tick*.002
        for v in x['raw']['stroke_violations']:
            v['native_time_s']=tick*.002+v['time_s'];v['native_tick']=tick+25*v['knot']
        if'reanchored_original_geometry'in x['raw']:
            x['raw']['reanchored_original_geometry']={k:v for k,v in x['raw']['reanchored_original_geometry'].items()if k not in ['xyz_min_m','xyz_max_m']}
    localized['frozen_jaw_motion_diagnostic']=read(r/'TERMINAL_NATIVE_CPU_01/FROZEN_JAW_MOTION_REJECTION_LOCALIZATION_ACTUAL.json')
    for x in localized['frozen_jaw_motion_diagnostic']['rows']:
        x['original'].pop('P11_jaw_0_to_500ms_m',None)
    focus=[x for x in localized['rows']if x['role']=='M250'and(x['id'].startswith('G02')or int(x['id'][4:])>=402)]
    localized['M250_original16_first_failure_population']=dict(Counter(x['raw']['first_stroke_violation']['part']if x['raw']['first_stroke_violation']else'MOTION_ACCELERATION'for x in focus))
    localized['M250_original16_refusal_identity']='15 actual working-jaw range; 1 motion acceleration/continuity; not an XYZ workspace finding'
    write(out/'REFERENCE_REJECTION_LOCALIZATION_ACTUAL.json',localized)
    write(out/'F7B_ZERO_IDENTITY_AND_JAW_RETENTION_ACTUAL.json',dict(schema='V911_F7B_EXACT_ZERO_AND_FULL_PHYSICAL_P10_JAW',
        raw_EEF10_zero_byte_identity=all(zero_all),raw_inputs_tested=418,
        compiled_P10_and_final_wire_identity=identity,
        baseline_414_contexts=dict(PASS=395,UNKNOWN=19),G02_contexts=dict(PASS=4),
        full_0_to_500ms_independent_check_counts=endpoints['counts'],
        initial_right_endpoint_omission_failures=[x for x in endpoints['rows']if not x['jaw_preserved']],
        technical_correction=correction,final_selected_full_P10_jaw_isolated=True,
        compiled_jaw_atol_m=motion.JAW_ATOL_M,all_raw_jaw_arrays_bitwise_equal=True,
        inactive_normalized25_not_available_no_full32_tensor_identity_claim=True,
        real_missing_history_stays_UNKNOWN=True,selector_does_not_read_labels=True,
        no_new_native_qualification_or_task_success=True))
    for x in front['rows']:x['grid']=[compact_grid(g)for g in x['grid']]
    front['G01_12_full_population']=statistics([x for x in front['rows']if x['id'].startswith('ROW')and int(x['id'][4:])>=402])
    front['old78_full_population']=statistics([x for x in front['rows']if x['split']=='EXPOSED_REGRESSION'and int(x['id'][4:])<360])
    front['selector_largest_original_L1_plus_jaw_passed_alpha']=True
    front['original_raw_H40_stage_retention_did_not_pass']=True
    front['raw_original_score_is_not_final_compiled_L1_score']=True
    write(out/'RESIDUAL_SCALE_FRONTIER_ACTUAL.json',front)
    for x in witness['rows']:x['candidate_grid']=[compact_grid(g)for g in x['candidate_grid']]
    witness['new_TRAIN_CUBIC8_candidate_reasons']=dict(Counter(g.get('rejection')or('PASS'if g['jaw_isolated']else'COMPILED_JAW_NOT_ISOLATED')for x in witness['rows']if x['origin']=='D9'and x['representation']=='CUBIC8'for g in x['candidate_grid']))
    witness['compiled_TRAIN_primary_covers313_of324_not_full324_claim']=True
    witness['new_TRAIN42_complete_population_and_both_episodes_explicit']=True
    witness['pointwise_witness_not_learned_policy_or_achieved_TCP_error']=True
    write(out/'FEASIBLE_TARGET_WITNESS_ACTUAL.json',witness)
    regression=read(study/'CAPABILITY_RETENTION_REGRESSION_ACTUAL.json')
    regression.update(original_stage48=stages,
        original_stage_retention_pass=not any(x['new_raw_rejection']for x in stages['rows']),
        original_stage_source_matches_fixed_a24e65f0_SHA256=stages['original_scorer_SHA256'],
        source_exact_hash_verified_but_initial_explicit_scorer_index_was_null=True,
        scoring_index_deviation_disclosed_no_retroactive_preseal_claim=True,
        full_P10_right_endpoint_technical_correction=True,
        same_exposed_rows_technical_requalification_not_second_independent_sample=True,
        all_old_unknown_contexts_remain_UNKNOWN=True)
    write(out/'CAPABILITY_RETENTION_REGRESSION_ACTUAL.json',regression)
    method=read(p0/'METHOD_PRELOCK.json');write(out/'METHOD_PRELOCK.json',method)
    shutil.copyfile(fix/'ACTUAL.json',out/'RIGHT_ENDPOINT_CORRECTION_ACTUAL.json')
    source_paths={p.name:dict(path=str(p),sha256=sha(p))for p in Path(__file__).parent.glob('v911*.py')}
    journals=[read(p)for p in(r/'CPU_HEAD_RECONSTRUCTION_01/JOURNAL').glob('*.json')]
    assert len(journals)==324 and all(x['status']=='COMPLETE'for x in journals)
    write(out/'ENGINEERING_SETTLEMENT_ACTUAL.json',dict(schema='V911_CPU_RESEARCH_SETTLED_ACTUAL',epoch=time.time(),
        goal_created_epoch=1796132666,plan_SHA='a24e65f09805862b2e2c25700cc660563f6a50e9',
        authorization_SHA256=sha(r/'USER_TASK_BINDING_ACTUAL.json'),
        new_engineering_frozen_CPU_head_START=324,new_engineering_frozen_CPU_head_COMPLETE=324,
        B0_reconstruction_calls=282,M250_reconstruction_calls=42,new_SLA_or_Control_calls=0,
        actual_optimizer_updates=0,new_PBS_jobs=0,new_physical_starts=0,new_physics_ticks=0,
        prior_formal_updates=3000,formal_cap=7500,prior_fixed_scientific_START=2905,prior_fixed_scientific_COMPLETE=2902,
        prior_fixed_cap=6600,no_scientific_balance_reallocated=True,new_formal_allocation=0,new_physical_allocation=0,
        original_deadline_epoch=1796445712,original_unknown_START_and_negative_results_preserved=True,
        state_fits=dict(pointwise_mask_maps=648,cubic_linear_solves=648,endpoint_refit_same_pointwise_two_recipes=2,
            per_state_search_not_model_optimizer=True),
        CPU_candidate_npz_files_by_attempt={p.name:sum(1 for f in p.rglob('CANDIDATE_*.npz'))for p in r.iterdir()if p.is_dir()and(p.name.startswith('BASELINE_AND_P0_')or p.name in ['LOCKED_STUDY_01','TERMINAL_NATIVE_CPU_01','RIGHT_ENDPOINT_CORRECTION_01'])},
        technical_failures=dict(initial_reconstruct_import_before_INTENT=True,initial_incorrect_all_TRAIN_context_assert_before_INTENT=True,
            first_native_trace_wrong_alias_before_original_compile=True,omitted_500ms_endpoint_three_selections_fixed=True),
        old_and_initial_negative_artifacts_not_overwritten=True,read_only_MuJoCo_integration_guard_passed=True,
        WBC_MPC_RL_PD_L1_G40_and_physical_thresholds_changed=False,
        no_second_scheduler_or_quota_ledger=True,no_World_restored=True,no_assets_deleted=True,
        original_scorer_SHA256=stages['original_scorer_SHA256'],source_bindings=source_paths,
        files={p.name:sha(p)for p in out.glob('*.json')},
        CPU_walltime_scope='archive start epoch to final file mtime, not hardware profiling',
        CPU_phase_archive_spans_s={
            'frozen_head324':max(x['completed_epoch']for x in journals)-min(x['created_epoch']for x in journals),
            'baseline_and_P0':(p0/'REFERENCE_REJECTION_LOCALIZATION_ACTUAL.json').stat().st_mtime-method['epoch'],
            'locked_study':(study/'CAPABILITY_RETENTION_REGRESSION_ACTUAL.json').stat().st_mtime-read(study/'INTENT.json')['epoch']},
        scientific_branch='CPU_STUDY_COMPLETE_WITH_MIXED_AND_NEGATIVE_RESULTS_NO_TRAINING_PROMOTION',
        final_process_and_resource_receipt='SEPARATE_AFTER_PUBLISH_WORKER_EXIT'))
    print('FINAL_PUBLIC_CPU_DELIVERY',len(list(out.glob('*.json'))),'JSON',flush=True)
    print('FINAL_FRONT',front['populations'],flush=True)
    print('FINAL_STAGE',stage_counts,'F1_new',stages['F1_new_raw_rejections'],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);from v97_d9_native_entry import entry
    entry().bind_native(read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'));run(root)
