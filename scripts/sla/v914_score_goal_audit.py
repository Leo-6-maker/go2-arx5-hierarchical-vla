"""One-factor scoring-goal shadow on sealed real C6/C0 trajectories.

Predictions and eligibility are the original archived runtime values. Only
the error target changes. Original native L1 replay qualifies the goal pose;
no future actual state enters selection, no model is called, no World starts.
"""
import argparse
from collections import Counter
import inspect
import os
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v94_r4_experience_entry_repair import historical_ref
from v914_f1_native import entry
from v911_native_cpu import NativeCase,g02_context,pose7

HORIZONS=(150,500)


def eligible(row,active):
    return bool(active and all(row.get(k,False)for k in ['original_pass','raw_pass','prediction_support',
        'jaw11','raw_jaw_bitwise','source_progress_preserved']))


def choose(rows,active,scores):
    legal=[i for i in range(1,len(rows))if eligible(rows[i],active)and scores[0]-scores[i]>=.5]
    return min(legal,key=lambda i:(scores[i],rows[i]['d_m']))if legal else 0


def score(predictions,actual,goals):
    byh={p['horizon_ms']:p for p in predictions}
    return float(1000*np.sqrt(np.mean([np.sum((actual+np.asarray(byh[h]['predicted_delta_TCP_world_m'])-goals[h])**2)for h in HORIZONS])))


def compile_capture(case,value):
    original=case.link.compile_link;box={}
    def capture(*a,**k):
        program,evidence,margin=original(*a,**k);box.update(program=program,evidence=evidence)
        return program,evidence,margin
    case.link.compile_link=capture
    try:result=case.compile(value)
    finally:case.link.compile_link=original
    if not result['original_pass']:return result,None
    world={h:case.matrix10(box['program'].preview(h//50)[0])[:3,3].copy()for h in HORIZONS}
    return result,world


def run(root):
    stage=root/'V914/F1_ONLY_TECH02_RESOURCE_SHARED50_01';terminal=read(stage/'STAGE_CLOSE_ACTUAL.json')
    assert len(terminal['results'])==2 and terminal['unknown_results']==0
    out=root/'V914/SCORE_GOAL_AUDIT_01';out.mkdir(mode=0o700)
    scope=root/'V914/REFERENCE_CARRY_CPU_SCOPE.json';assert read(scope)['no_new_neural_calls']
    m=entry();_,_,template=historical_ref();m.bind_native(template)
    from scripts.sla import m38_native_link_v1 as link
    import v914_live_selector
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),scope=ref(scope),stage=ref(stage/'STAGE_CLOSE_ACTUAL.json'),
        population='ALL240_SEALED_C6_C0_QUERIES; no filtering on new scores',
        goal_control='baseline original L1 compiled world reference at150/500ms',
        goal_physical='same baseline reference plus current actual_TCP minus accepted_reference_TCP',
        other_factors='ARCHIVED_PREDICTIONS_ELIGIBILITY_ACTIVE_GATE_CANDIDATES_MARGIN_TIE_RULE_UNCHANGED',
        horizons_ms=list(HORIZONS),original_gain_margin_mm=.5,
        actual_ACK_position_tolerance_m=1e-7,old_score_reproduction_tolerance_mm=1e-4,
        no_carry_cap_applied=True,no_refit_no_neural_call_no_optimizer_no_World_no_physics=True,
        interpreter=__import__('sys').executable,thread_environment={k:os.environ.get(k)for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        frozen_link_source=ref(Path(link.__file__)),selector_source=ref(Path(v914_live_selector.__file__)),
        old_UNKNOWN_mismatch_retained_in_original_audit=True,
        future_actual_TCP_used_only_after_shadow_choice_for_executed_action_evaluation=True))
    cases=[];private=[]
    for name in ['V914_F1_TECH02_C6','V914_F1_TECH02_C0']:
        case=stage/name;assert read(case/'control/LEASE.json')['status']=='CLOSED'
        folders=sorted((case/'native-01/g7-queries').iterdir());assert len(folders)==120
        import json
        samples={r['native_end_step']:r for r in map(json.loads,(case/'native-01/MOBILE_SAMPLES.private.jsonl').open())}
        rows=[]
        for folder in folders:
            q=int(folder.name);s=read(folder/'V914_REFERENCE_SELECTION/SELECTION.private.json');candidates=s['candidates']
            old_scores=[r.get('score_mm',float('inf'))for r in candidates]
            old_index=choose(candidates,s['active'],old_scores)
            assert candidates[old_index]['d_m']==s['selected_d_m'],('ORIGINAL_CHOICE_NOT_REPRODUCED',name,q)
            row=dict(query=q,old_choice_d_m=s['selected_d_m'],old_decision_exact_from_archived_values=True)
            if q==0:
                row.update(status='UNKNOWN_ORIGINAL_TWO_PAST_ACKS_NOT_EXPORTED');rows.append(row);continue
            a=read(folder/'QUERY_ACTUAL.private.json');atoms=a['confirmed_intervals']
            assert a['full_P10']and len(atoms)==10
            context=g02_context(root,dict(case=str(case),query=q))
            work=out/(name+f'_q{q:04d}');native=NativeCase(context,None,work)
            Bpath=Path(s['raw_B0_action']['path']);assert ref(Bpath)==s['raw_B0_action']
            with np.load(Bpath)as f:B=f['physical_H40'].copy();normal=f['normalized'].copy()
            native.normalized=normal
            base,control_goals=compile_capture(native,B)
            if not base['original_pass']:
                row.update(status='UNKNOWN_BASELINE_ORIGINAL_REPLAY_REJECTED',replay=base);rows.append(row);continue
            if s['selected_d_m']==0:selected=base;selected_goals=control_goals
            else:
                Cpath=Path(s['converted_action']['path']);assert ref(Cpath)==s['converted_action']
                with np.load(Cpath)as f:C=f['physical_H40'].copy()
                selected,selected_goals=compile_capture(native,C)
            if not selected['original_pass']:
                row.update(status='UNKNOWN_SELECTED_ORIGINAL_REPLAY_REJECTED',replay=selected);rows.append(row);continue
            agreement=max(float(np.max(np.abs(selected_goals[h]-pose7(atoms[h//50-1]['accepted_boundary']['accepted_pose7'])[:3,3])))for h in HORIZONS)
            row['selected_actual_ACK_max_position_error_m']=agreement
            if agreement>1e-7:
                row.update(status='UNKNOWN_SELECTED_REPLAY_POSITION_MISMATCH');rows.append(row);continue
            actual=native.actual[:3,3];offset=actual-native.reference[:3,3]
            physical_goals={h:control_goals[h]+offset for h in HORIZONS}
            original_recomputed=[score(r['predictions'],actual,control_goals)if 'score_mm'in r else float('inf')for r in candidates]
            errors=[abs(x-y)for x,y in zip(original_recomputed,old_scores)if np.isfinite(y)]
            row['old_score_reproduction_max_error_mm']=max(errors)
            if max(errors)>1e-4:
                row.update(status='UNKNOWN_ORIGINAL_GOAL_SCORE_NOT_REPRODUCED');rows.append(row);continue
            new_scores=[score(r['predictions'],actual,physical_goals)if 'score_mm'in r else float('inf')for r in candidates]
            new_index=choose(candidates,s['active'],new_scores)
            row.update(status='QUALIFIED_SHADOW_ONLY',new_choice_d_m=candidates[new_index]['d_m'],
                old_goal_baseline_prediction_error_mm=old_scores[0],physical_goal_baseline_prediction_error_mm=new_scores[0],
                old_selected_physical_prediction_error_mm=new_scores[old_index],new_selected_physical_prediction_error_mm=new_scores[new_index],
                goal_space_offset_norm_mm=float(1000*np.linalg.norm(offset)),goal_space_offset_z_mm=float(1000*offset[2]),
                candidates=[dict(d_m=r['d_m'],same_archived_eligibility=eligible(r,s['active']),
                    old_score_mm=None if not np.isfinite(old_scores[i])else old_scores[i],
                    physical_goal_score_mm=None if not np.isfinite(new_scores[i])else new_scores[i])for i,r in enumerate(candidates)])
            # Selection above is final before any future label is read.
            t=context['native_step'];truth_control=[];truth_physical=[]
            for h in HORIZONS:
                future=samples[t+h//2];assert future['safety_valid']and future['ticks']==25
                P=np.asarray(future['actual_TCP'])[:3,3]
                truth_control.append(float(np.sum((P-control_goals[h])**2)))
                truth_physical.append(float(np.sum((P-physical_goals[h])**2)))
            row.update(executed_old_choice_actual_error_to_control_goal_mm=float(1000*np.sqrt(np.mean(truth_control))),
                executed_old_choice_actual_error_to_physical_goal_mm=float(1000*np.sqrt(np.mean(truth_physical))))
            private.append(dict(case=name,query=q,control_goals={str(k):v.tolist()for k,v in control_goals.items()},
                physical_goals={str(k):v.tolist()for k,v in physical_goals.items()}))
            rows.append(row)
        good=[r for r in rows if r['status']=='QUALIFIED_SHADOW_ONLY']
        cases.append(dict(case=name,query_denominator=120,original_decisions_reproduced=120,qualified_queries=len(good),
            missing=dict(Counter(r['status']for r in rows if r['status']!='QUALIFIED_SHADOW_ONLY')),
            qualified_old_nonzero=sum(r['old_choice_d_m']!=0 for r in good),qualified_new_nonzero=sum(r['new_choice_d_m']!=0 for r in good),
            changed_choices=sum(r['old_choice_d_m']!=r['new_choice_d_m']for r in good),
            physical_goal_prediction_error_chosen_old_RMS_mm=float(np.sqrt(np.mean([r['old_selected_physical_prediction_error_mm']**2 for r in good]))),
            physical_goal_prediction_error_chosen_new_RMS_mm=float(np.sqrt(np.mean([r['new_selected_physical_prediction_error_mm']**2 for r in good]))),
            executed_actual_to_control_goal_RMS_mm=float(np.sqrt(np.mean([r['executed_old_choice_actual_error_to_control_goal_mm']**2 for r in good]))),
            executed_actual_to_physical_goal_RMS_mm=float(np.sqrt(np.mean([r['executed_old_choice_actual_error_to_physical_goal_mm']**2 for r in good]))),
            goal_space_offset_z_mean_mm=float(np.mean([r['goal_space_offset_z_mm']for r in good])),rows=rows))
    write(out/'GOAL_POSES.private.json',private)
    write(out/'ACTUAL.json',dict(source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),cases=cases,
        same_observed_states_shadow_not_new_policy_rollout=True,no_future_label_in_choice=True,
        no_carry_or_amplitude_or_lambda_change=True,no_new_training_data_or_scientific_population=True,
        new_neural_calls=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0))
    print('SCORE_GOAL_SINGLE_FACTOR_AUDIT_COMPLETE',[{k:v for k,v in c.items()if k!='rows'}for c in cases],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
