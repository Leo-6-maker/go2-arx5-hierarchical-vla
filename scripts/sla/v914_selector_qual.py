"""Original136 CPU selector admission with real past ACKs, not task evidence."""
import argparse
from collections import Counter
import copy
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,pinned
from v911_study import Inputs
from v913_cpu import write,envelope,ref
from v914_selector import Models,ResponseCase,select_response,shape


def run(root):
    result=read(root/'V914/RESPONSE_01/RESPONSE_MODEL_ACTUAL.json');assert result['predeclared_prediction_gate_pass']
    out=root/'V914/SELECTOR_CPU_02';out.mkdir(mode=0o700)
    write(out/'PRELOCK.json',dict(source=ref(Path(__file__)),models=result['models'],d_m=[0,.0025,.005],
         activation='TCP z<=accepted z-2mm; original P11 jaw all>=38mm and range<=1mm',
         benefit_min_mm=.5,source_progress_not_slower=True,NN_support_percentile=.95,
         basis=shape().tolist(),source_and_time_semantics_fixed=True,new_neural_calls=0,physics_ticks=0))
    db=Inputs(root);b=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster=read(pinned(b['evaluation_roster']))['rows']
    models=Models(pinned(result['models']));rows=[];nonzero={arm:set()for arm in ['P0','P6']}
    for row in roster:
        i=row['dataset_row']if row['dataset_row']is not None else row['id'];B,n,c=db.values(i)
        for arm in ['P0','P6']:
            case=ResponseCase(copy.deepcopy(c),n,out/(arm+'_'+row['id']));value,r=select_response(case,B,n,c,models,arm)
            r['raw_B0_pass']=envelope(B,c)['original_full_H40_pass']
            r['selected_raw_pass']=envelope(value if value is not None else B,c)['original_full_H40_pass']
            r['UNKNOWN_raw_B0_audit_is_not_L1_PASS']=value is None
            if value is not None:
                r['jaw_raw_bitwise']=bool(np.array_equal(value[:,9],B[:,9]))
                if row['family']=='F2'and r['selected_d_m']>0:nonzero[arm].add((c['case'],c['native_step']))
            item=dict(id=row['id'],actor_id=row['actor_id'],family=row['family'],group=row['group'],scope=row['scope'],arm=arm,**r)
            rows.append(item);write(out/(arm+'_'+row['id']+'_ACTUAL.private.json'),item)
    checks={}
    for arm in ['P0','P6']:
        rr=[r for r in rows if r['arm']==arm];known=[r for r in rr if r['base']['original_pass']]
        stage=[r for r in rr if r['actor_id']and(r['actor_id'].startswith('DIAG')or r['actor_id'].startswith('EXTRA'))]
        assert len(stage)==48 and len(known)==128
        checks[arm]=dict(real_F2_nonzero_boundaries=len(nonzero[arm]),minimum_two_F2_nonzero=len(nonzero[arm])>=2,
            original48_no_added_raw_refusal=all(not r['raw_B0_pass']or r['selected_raw_pass']for r in stage),
            known128_fullL1_retained=all(r['status']=='PASS'and r['selected']['original_pass']for r in known),
            jaw11_retained=all(r['selected']['jaw11']for r in known),raw_jaw_exact=all(r['jaw_raw_bitwise']for r in known),
            unknown8_retained=sum(r['status']=='UNKNOWN'for r in rr)==8,
            selected_d_counts=dict(Counter(str(r.get('selected_d_m'))for r in rr)))
        checks[arm]['CPU_admitted']=all(v for k,v in checks[arm].items()if k not in ['real_F2_nonzero_boundaries','selected_d_counts'])
    write(out/'SELECTOR_ACTUAL.private.json',dict(rows=rows,checks=checks,models=result['models'],new_model_calls=0,optimizer_updates=0,physics_ticks=0,
        response_probe_still_required=True,no_task_claim=True))
    print('V914_FIXED_SELECTOR_CPU_ACTUAL',checks,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root);assert not effects
