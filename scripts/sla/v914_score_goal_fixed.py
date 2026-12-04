"""Rescore the original136 archive; preserve every original admission condition."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_study import Inputs
from v97_f9_dataset_contract import pinned
from v914_selector import candidate
from v914_score_goal_audit import score,choose


def run(root):
    original=root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json';old=read(original)
    out=root/'V914/SCORE_GOAL_FIXED136_02';out.mkdir(mode=0o700)
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),original_selector=ref(original),
        fixed_roster='ORIGINAL136_PER_ARM',only_change='SCORING_TARGET_PHYSICAL_INTENT',
        predictions_eligibility_candidates_and_original_gates_unchanged=True,
        no_new_Ridge_fit_or_forecast_or_L1_compile_or_neural_call_or_physics=True,
        UNKNOWN8_preserved=True,old_score_reproduction_tolerance_mm=1e-6))
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster={r['id']:r for r in read(pinned(b['evaluation_roster']))['rows']}
    db=Inputs(root);rows=[];nonzero={a:set()for a in ['P0','P6']}
    for r in old['rows']:
        item=roster[r['id']]
        if not r['base']['original_pass']:
            rows.append(dict(id=r['id'],arm=r['arm'],family=r['family'],actor_id=r['actor_id'],
                status=r['status'],UNKNOWN_preserved=True,raw_B0_pass=r['raw_B0_pass'],
                selected_raw_pass=r['raw_B0_pass'],UNKNOWN_raw_audit_is_not_L1_PASS=True));continue
        B,n,c=db.values(item['dataset_row']if item['dataset_row']is not None else item['id'])
        actual=np.asarray(c['actual_TCP'])[:3,3]
        reference=np.asarray(c.get('accepted_reference_TCP'))if 'accepted_reference_TCP'in c else None
        if reference is None:
            from v911_native_cpu import pose7
            reference=pose7(c['accepted_pose7'])
        offset=actual-reference[:3,3]
        goals={h:np.asarray(r['base']['P11_world'])[h//50,:3,3]for h in [150,500]}
        physical={h:v+offset for h,v in goals.items()}
        candidates=[dict(x)for x in r['candidates']]
        for x in candidates:
            value=candidate(B,x['d_m'],c['policy_from_world'])
            x['raw_jaw_bitwise']=bool(np.array_equal(value[:,9],B[:,9]))
        scores=[x.get('score_mm',float('inf'))for x in candidates]
        old_index=choose(candidates,r['active'],scores)
        assert candidates[old_index]['d_m']==r['selected_d_m']
        check=[score(x['predictions'],actual,goals)if 'score_mm'in x else float('inf')for x in candidates]
        error=max(abs(x-y)for x,y in zip(scores,check)if np.isfinite(x));assert error<1e-6
        new_scores=[score(x['predictions'],actual,physical)if 'score_mm'in x else float('inf')for x in candidates]
        selected=choose(candidates,r['active'],new_scores);chosen=candidates[selected]
        if chosen['d_m']!=0 and r['family']=='F2':nonzero[r['arm']].add((c['case'],c['native_step']))
        rows.append(dict(id=r['id'],arm=r['arm'],actor_id=r['actor_id'],family=r['family'],status='PASS',
            old_d_m=r['selected_d_m'],new_d_m=chosen['d_m'],old_choice_exact=True,
            old_score_reproduction_error_mm=error,original_full_L1_pass=chosen['original_pass'],
            raw_B0_pass=r['raw_B0_pass'],selected_raw_pass=chosen['raw_pass'],
            raw_jaw_bitwise=chosen['raw_jaw_bitwise'],jaw11=chosen['jaw11'],
            source_progress_preserved=chosen['source_progress_preserved'],
            old_chosen_physical_prediction_error_mm=new_scores[old_index],new_chosen_physical_prediction_error_mm=new_scores[selected]))
    checks={}
    for arm in ['P0','P6']:
        rr=[r for r in rows if r['arm']==arm];known=[r for r in rr if r['status']=='PASS']
        stage=[r for r in rr if r['actor_id']and r['actor_id'].startswith(('DIAG','EXTRA'))]
        checks[arm]=dict(known_L1_rows=len(known),unknown_rows=sum(r['status']=='UNKNOWN'for r in rr),
            original48_rows=len(stage),original48_no_added_raw_refusal=all(not r['raw_B0_pass']or r['selected_raw_pass']for r in stage),
            all128_L1_retained=all(r['original_full_L1_pass']for r in known),
            raw_jaw_bitwise=all(r['raw_jaw_bitwise']for r in known),jaw11=all(r['jaw11']for r in known),
            source_progress_preserved=all(r['source_progress_preserved']for r in known),
            real_F2_nonzero_boundaries=len(nonzero[arm]),minimum_two_F2_nonzero=len(nonzero[arm])>=2,
            changed_choices=sum(r['old_d_m']!=r['new_d_m']for r in known),
            new_selected_d_counts=dict(Counter(str(r['new_d_m'])for r in known)))
        assert checks[arm]['known_L1_rows']==128 and checks[arm]['unknown_rows']==8 and len(stage)==48
        checks[arm]['original_CPU_admission_conditions_pass']=all(checks[arm][k]for k in [
            'original48_no_added_raw_refusal','all128_L1_retained','raw_jaw_bitwise','jaw11','source_progress_preserved','minimum_two_F2_nonzero'])
    write(out/'ACTUAL.json',dict(source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),rows=rows,checks=checks,
        cached_exposed_admission_not_new_validation_or_physical_qualification=True,
        original_global_D2_probe_failure_unchanged=True,old_method_and_all_failures_preserved=True,
        new_neural_calls=0,new_Ridge_fits=0,new_forecasts=0,new_L1_compiles=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0))
    print('GOAL_SPACE_ORIGINAL136_ADMISSION',checks,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
