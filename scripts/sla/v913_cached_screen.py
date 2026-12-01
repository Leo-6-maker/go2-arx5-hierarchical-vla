"""Bounded necessary-gate screen of existing cached predictions; no new forwards.

Missing registered full-composite slots stay missing. A known F1 rejection can
falsify retention; absence of one cannot establish a completed qualification.
"""
import argparse
import copy
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v911_native_cpu import NativeCase
from v911_motion import residual,select,ALPHAS
from v913_cpu import checked


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    from v92_diag_eval import score
    binding=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster=read(Path(binding['evaluation_roster']['path']))['rows']
    contexts=read(Path(binding['contexts']['path']));old=read(Path(binding['original_stage_baseline']['path']))
    with np.load(binding['dataset']['path'])as f:a={k:f[k].copy()for k in f.files}
    jobs={}
    for name in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        folder=root/name
        for actor,context in zip(read(folder/'ACTOR_MANIFEST.json')['packets'],read(folder/'SCORING_CONTEXT.private.json')['rows'],strict=True):
            jobs[actor['id']]=(actor,context,folder/actor['file'])
    out=root/'V913/CACHED_NECESSARY_SCREEN_01';out.mkdir(mode=0o700);results=[]
    for role in ['M1','M2','M3']:
        folder=root/f'V913/EVAL/{role}/STEP0100';restore=read(folder/'RESTORE_ACTUAL.json');assert restore['full_head_Adam_LR_count_restored']
        squares=[];bases=[];stages=[];train_rows=0;missing=[]
        work=out/role;work.mkdir(mode=0o700)
        for r in roster:
            p=folder/(r['id']+'.npz')
            if not p.exists():missing.append(r['id']);continue
            if r['scope']!='TRAIN42'and r['actor_id']not in jobs:continue
            with np.load(p)as f:B=f['base_B0'].copy();raw=f['physical_H40'].copy();n=f['normalized'].copy()
            c=copy.deepcopy(contexts[r['id']]);case=NativeCase(c,n,work/r['id']);base=case.compile(B)
            z=residual(B,raw,matrix10);grid=[];values={}
            for alpha in ALPHAS:
                value,s=checked(case,B,z,alpha,base,c);grid.append(s)
                if value is not None:values[alpha]=value
            selected=select(grid);value=values[selected['alpha']]if selected else B.copy()
            if r['scope']=='TRAIN42':
                assert selected is not None and base['original_pass'];i=r['dataset_row'];mask=a['original_mask'][i,:10]
                target=a['target_position'][i,:10]
                squares.extend((np.linalg.norm(np.asarray(selected['P10_policy_intent'])[:,:3,3]-target,axis=1)**2)[mask].tolist())
                bases.extend((np.linalg.norm(np.asarray(base['P10_policy_intent'])[:,:3,3]-target,axis=1)**2)[mask].tolist());train_rows+=1
            if r['actor_id']in jobs:
                actor,context,path=jobs[r['actor_id']]
                with np.load(path)as f:packet={k:f[k].copy()for k in f.files}
                s=score(value,packet,context,actor['previous_reference'])
                oldpass=old[r['actor_id']]['original_metrics']['original_envelope']['original_full_H40_pass']
                passed=s['original_envelope']['original_full_H40_pass']
                stages.append(dict(id=r['id'],actor_id=r['actor_id'],family=r['family'],group=r['group'],
                    original_raw_pass=oldpass,new_selected_raw_pass=passed,new_refusal=oldpass and not passed,
                    first_temporal_exceedance=s['original_envelope']['first_temporal_exceedance']))
        assert train_rows==42 and len(squares)==420 and len(stages)==47 and len(missing)==3
        failures=[s for s in stages if s['family']=='F1'and s['group']in ['APPROACH_DESCEND','LIFT','HOLD']and s['new_refusal']]
        result=dict(role=role,TRAIN42_rows=train_rows,TRAIN420_points=len(squares),TRAIN_compiled_reference_RMS_mm=float(1000*np.sqrt(np.mean(squares))),
            B0_RMS_mm=float(1000*np.sqrt(np.mean(bases))),covered_original48_rows=47,missing_full_slots=missing,
            known_F1_necessary_retention_failures=failures,necessary_retention_already_falsified=bool(failures),
            full_fixed_evaluation_complete=False,all_retention_pass=None,not_a_promotion_or_native_qualification=True,
            stages=stages,actual_restore=ref(folder/'RESTORE_ACTUAL.json'))
        write(work/'ACTUAL.json',result);results.append(result)
    write(out/'ACTUAL.json',dict(rows=results,source=ref(Path(__file__)),
        all_predictions_previously_generated_and_charged=True,new_model_calls=0,optimizer_updates=0,physics_ticks=0,
        no_missing_outputs_fabricated=True,no_threshold_or_runtime_selector_change=True,
        no_formal_continuation_or_native_admission_from_partial_screen=True))
    print('THREE_SEALED_HEADS_CACHED_NECESSARY_SCREEN',[(r['role'],r['TRAIN_compiled_reference_RMS_mm'],len(r['known_F1_necessary_retention_failures']))for r in results],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
