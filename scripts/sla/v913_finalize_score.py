"""Original exposed regression and 100 gate; no optimizer or model calls."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v913_cpu import write
from v911_motion import log


def metric(squares):return float(1000*np.sqrt(np.mean(squares)))if squares else None


def run(root,role,step):
    from scripts.pi0292.eval_contract import matrix10
    from v92_diag_eval import score
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');assert sha(Path(score.__code__.co_filename))==b['original_scorer']['sha256']
    out=root/f'V913/EVAL/{role}/STEP{step:04d}';native=read(out/'NATIVE_CPU/ACTUAL.private.json')
    roster=read(pinned(b['evaluation_roster']));byid={x['id']:x for x in roster['rows']}
    old=read(pinned(b['original_stage_baseline']));rms={};details=[];stages=[]
    with np.load(pinned(b['dataset']))as f:a={k:f[k].copy()for k in f.files}
    original_jobs={}
    for name in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        directory=root/name;actors=read(directory/'ACTOR_MANIFEST.json')['packets'];contexts=read(directory/'SCORING_CONTEXT.private.json')['rows']
        for actor,context in zip(actors,contexts,strict=True):original_jobs[actor['id']]=(actor,context,directory/actor['file'])
    for r in native['rows']:
        ident=r['id'];item=byid[ident];i=r['dataset_row']
        with np.load(out/'NATIVE_CPU'/(ident+'.npz'))as f:value=f['selected'].copy();raw=f['unscaled'].copy();B=f['base_B0'].copy()
        d=dict(id=ident,scope=item['scope'],selected_alpha=r['selected_alpha'],original_baseline_status=r['original_baseline_status'],
            no_added_final_L1_rejection=r['no_new_L1_rejection'],raw_jaw_bitwise=r['raw_jaw_bitwise'],
            jaw_isolated=r['selected']['jaw_isolated']if r.get('selected')else None,
            zero_raw_bitwise=r.get('zero_same_actual_B0_bitwise'),zero_wire_equal=r.get('zero_compiled_wire_equal'),
            P10_path_m=r['selected']['P10_path_0_to_500ms_m']if r.get('selected')else None,
            source_advance_atoms=r['selected']['source_advance_atoms_at_500ms']if r.get('selected')else None)
        if i is not None:
            mask=a['original_mask'][i,:10];target=a['target_position'][i,:10]
            rawsquare=np.linalg.norm(matrix10(raw[:10])[:,:3,3]-target,axis=1)**2
            d['raw_unscaled_P10_RMS_mm']=metric(rawsquare[mask].tolist())
            if r['selected_P10_intent']is not None:
                sq=np.linalg.norm(np.asarray(r['selected_P10_intent'])[:,:3,3]-target,axis=1)**2
                bq=np.linalg.norm(np.asarray(r['B0_P10_intent'])[:,:3,3]-target,axis=1)**2
                d['selected_position_squared_norm_m2']=sq[mask].tolist();d['B0_position_squared_norm_m2']=bq[mask].tolist()
                d['compiled_P10_RMS_mm']=metric(d['selected_position_squared_norm_m2'])
        actorid=item.get('actor_id')
        if actorid in original_jobs:
            actor,context,p=original_jobs[actorid]
            with np.load(p)as f:packet={k:f[k].copy()for k in f.files}
            m=score(value,packet,context,actor['previous_reference']);mraw=score(raw,packet,context,actor['previous_reference']);baseline=old[actorid]
            prior=baseline['original_metrics'];oldpass=prior['original_envelope']['original_full_H40_pass'];newpass=m['original_envelope']['original_full_H40_pass']
            progress=.002+.040*value[9,9]-actor['previous_reference']['width_m']
            baseprogress=baseline['P10_change_mm']/1000
            stages.append(dict(id=ident,actor_id=actorid,family=item['family'],group=item['group'],old_pass=oldpass,selected_raw_pass=newpass,
                unscaled_raw_pass=mraw['original_envelope']['original_full_H40_pass'],new_rejection=oldpass and not newpass,
                close_positive_preserved=bool(not(item['group']=='CLOSE'and baseline['P10_change_mm']*baseline['teacher_P10_change_mm']>0)or progress*baseline['teacher_P10_change_mm']>0),
                P10_jaw_progress_m=float(progress),baseline_jaw_progress_m=baseprogress,
                first_temporal_exceedance=m['original_envelope']['first_temporal_exceedance']))
        details.append(d)
    for scope in ['TRAIN42','G01_EXPOSED12','OLD_EXPOSED78']:
        rows=[d for d in details if d['scope']==scope];sq=[v for d in rows for v in d.get('selected_position_squared_norm_m2',[])];bs=[v for d in rows for v in d.get('B0_position_squared_norm_m2',[])]
        rms[scope]=dict(population=len(rows),scored_rows=sum('compiled_P10_RMS_mm'in d for d in rows),scored_points=len(sq),
            compiled_RMS_mm=metric(sq),B0_RMS_mm=metric(bs),alpha_distribution=dict(Counter(str(d['selected_alpha'])for d in rows)),fallback_included=True)
    assert len(stages)==48 and len(details)==136
    F1_motion=[x for x in stages if x['family']=='F1'and x['group']in ['APPROACH_DESCEND','LIFT','HOLD']]
    F1_close=[x for x in stages if x['family']=='F1'and x['group']=='CLOSE']
    checks=dict(F1_original_motion_pass_vector_retained=not any(x['new_rejection']for x in F1_motion),
        F1_CLOSE_positive_progress_retained=all(x['close_positive_preserved']for x in F1_close),
        B0_legal_no_added_final_L1_rejection=all(d['no_added_final_L1_rejection']for d in details),
        raw_jaw_exact=all(d['raw_jaw_bitwise']for d in details),
        full_11_point_jaw_retained=all(d['jaw_isolated']for d in details if d['original_baseline_status']=='PASS'),
        restored_integrity=read(out/'RESTORE_ACTUAL.json')['full_head_Adam_LR_count_restored'])
    if step==0:checks['zero_identity']=all(d['zero_raw_bitwise']and(d['zero_wire_equal']if d['original_baseline_status']=='PASS'else True)for d in details)
    if step in(100,250):
        prior=read(root/f'V913/EVAL/{role}/STEP0000/SCORE_V02_ACTUAL.json');checks['zero_endpoint_identity_previously_passed']=prior['all_retention_pass']
    if step==250:checks['all48_no_new_raw_rejection']=not any(x['new_rejection']for x in stages)
    full=read(out/'FULL_COMPOSITE_ACTUAL.json');checks['all_registered_full_checks_complete']=len(full['rows'])==sum(x['step']==step for x in roster['full_checks'])
    result=dict(schema='V913_REGISTERED_METHOD_FIXED_EVALUATION',role=role,step=step,rows=details,original48_stage=stages,populations=rms,
        necessary_retention=checks,all_retention_pass=all(checks.values()),
        primary250_pass=(rms['G01_EXPOSED12']['scored_points']==120 and rms['G01_EXPOSED12']['compiled_RMS_mm']<=.75*1.1331536327549896)if step==250 else None,
        no_position_threshold_at100=True,no_training_or_physics_during_scoring=True,exposed_regression_not_blind=True,
        original_scorer_SHA256=b['original_scorer']['sha256'],source_SHA256=sha(Path(__file__)))
    write(out/'SCORE_V02_ACTUAL.json',result)
    if step==100:
        (root/'V913/GATES').mkdir(mode=0o700,exist_ok=True)
        binding=root/'V913/STATES_FIRST4_01/HOPPER_BINDING.json'
        write(root/'V913/GATES'/(role+'_CORE100_ACTUAL.json'),dict(schema='V912_ACTUAL_CORE_INDEPENDENT_100_GATE',
            actual_gate_passed=all(checks.values()),necessary_gates=checks,binding_SHA256=sha(binding),
            checkpoint100_SHA256=sha(root/'V913/STATES_FIRST4_01'/role/'STEP0100/COMPLETE.json'),
            score_SHA256=sha(out/'SCORE_V02_ACTUAL.json'),no_25percent_early_stop=True,
            new_raw_F1_failures=[x['actor_id']for x in F1_motion if x['new_rejection']],
            if_failed='STOP_R1_FORMAL_AT100_NO_CONDITIONAL150_NO_NATIVE',source_SHA256=sha(Path(__file__))))
    print('R1_FINAL_SCORE',step,json.dumps(dict(gates=checks,populations=rms)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('role');p.add_argument('step',type=int);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'));run(a.root,a.role,a.step)
