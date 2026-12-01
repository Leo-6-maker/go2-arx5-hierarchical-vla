"""Audit saved V9.11 witnesses against raw gates, without new search/heads."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from v97_f9_dataset_contract import read,sha
from v911_study import Inputs,write
from v911_native_cpu import pose7
import v911_motion as m


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    from v4_long_watch import score
    db=Inputs(root);src=root/'V911/FINAL_DELIVERY_04/FEASIBLE_TARGET_WITNESS_ACTUAL.json'
    witnesses=read(src);baseline=read(root/'V911/BASELINE_AND_P0_02/BASELINE.private.json');results=[]
    for w in witnesses['rows']:
        if w['representation']!='POINTWISE':continue
        i=int(w['id'][4:]);B,n,c=db.values(i)
        r=dict(id=w['id'],origin=w['origin'],episode=w['episode'],phase=w['phase'],
            context_status=c['context_status'],original_V911_alpha=w['selected_alpha'],new_search=False)
        if w['selected_alpha']is None:r['raw_gate']='UNKNOWN';results.append(r);continue
        T=matrix10(B);mask=db.data['original_mask'][i];z=np.zeros((40,6))
        for k in np.flatnonzero(mask):
            z[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-T[k,:3,3])
            z[k,3:]=m.log(T[k,:3,:3].T@db.data['target_rotation'][i,k])
        if w['selected_recipe']==1:
            C=np.asarray(baseline[w['id']]['P10_policy_intent'])
            for k in np.flatnonzero(mask&(np.arange(40)<10)):
                z[k,:3]=T[k,:3,:3].T@(db.data['target_position'][i,k]-C[k,:3,3])
                z[k,3:]=m.log(C[k,:3,:3].T@db.data['target_rotation'][i,k])
        value=m.apply(B,m.fit(z,mask,'POINTWISE'),w['selected_alpha'],matrix10)
        reference=np.asarray(c['accepted_reference_TCP'])if'accepted_reference_TCP'in c else pose7(c['accepted_pose7'])
        packet=dict(state_eef10=np.asarray(c['state_eef10']),policy_from_world=np.asarray(c['policy_from_world']),accepted_reference_TCP=reference)
        try:
            actual=score(value,packet,c['previous_reference']);b=score(B,packet,c['previous_reference'])
            r.update(raw_gate='PASS'if actual['original_envelope']['original_full_H40_pass']else'REJECT',
                B0_raw_pass=b['original_envelope']['original_full_H40_pass'],
                first_temporal_exceedance=actual['original_envelope']['first_temporal_exceedance'],
                raw_G7_pass=not actual['jaw']['original_execution_speed_exceeded'])
        except ValueError as error:r.update(raw_gate='REJECT',rejection=str(error))
        results.append(r)
    actual=dict(schema='V912_SAVED_WITNESS_RAW_STAGE_ADMISSION_AUDIT',rows=results,
        summary={o:dict(Counter(x['raw_gate']for x in results if x['origin']==o))for o in ['OLD','D9']},
        witness_source_SHA256=sha(src),new_model_calls=0,new_search_candidates=0,optimizer_updates=0,physics_ticks=0,
        L1_witness_is_not_automatically_raw_stage_witness=True,
        not_training_new_distillation_or_changing_current_R1=True,source_SHA256=sha(Path(__file__)))
    write(root/'V912/R1_SAVED_WITNESS_RAW_AUDIT_ACTUAL.json',actual)
    print('R1_SAVED_WITNESS_RAW_GATES',actual['summary'],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);from v97_d9_native_entry import entry
    entry().bind_native(read(root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'));run(root)
