"""Original whole-H40/L1/11-point jaw CPU scoring; no model calls or World."""
import argparse
import json
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned
from v911_native_cpu import NativeCase
from v911_study import write,clean
from v911_motion import residual,apply,ALPHAS,JAW_ATOL_M,select


def run(root,step):
    from scripts.pi0292.eval_contract import matrix10
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster=read(pinned(b['evaluation_roster']));ctx=read(pinned(b['contexts']))
    out=root/f'V912/EVAL_STEP{step:04d}';native=out/'NATIVE_CPU';assert not native.exists();native.mkdir(mode=0o700)
    baseline_presealed=read(pinned(b['baseline_vector']));rows=[]
    for row in roster['rows']:
        ident=row['id'];p=out/(ident+'.npz')
        with np.load(p)as f:value=f['physical_H40'].copy();B=f['base_B0'].copy();n=f['normalized'].copy()
        case=NativeCase(ctx[ident],n,native/ident);base=case.compile(B);z=residual(B,value,matrix10);grid=[];values={}
        for alpha in ALPHAS:
            v=apply(B,z,alpha,matrix10);r=case.compile(v);r['alpha']=alpha
            if r['original_pass']and base['original_pass']:
                delta=float(np.abs(np.asarray(r['P11_jaw_0_to_500ms_m'])-base['P11_jaw_0_to_500ms_m']).max())
                r['jaw_isolated']=delta<=JAW_ATOL_M;r['jaw_max_difference_m']=delta
            else:r['jaw_isolated']=False
            grid.append(r);values[alpha]=v
        s=select(grid);selected=values[s['alpha']]if s else B.copy()
        with(native/(ident+'.npz')).open('xb')as f:np.savez_compressed(f,selected=selected,unscaled=value,base_B0=B)
        r=dict(id=ident,dataset_row=row['dataset_row'],scope=row['scope'],original_baseline_status=baseline_presealed[ident]['status'],
            actual_B0_status=base['status'],selected_alpha=s['alpha']if s else None,
            selected=clean(s)if s else None,grid=[clean(x)for x in grid],
            B0_compiled=clean(base),B0_P10_intent=base.get('P10_policy_intent'),selected_P10_intent=s.get('P10_policy_intent')if s else None,
            raw_jaw_bitwise=bool(np.array_equal(value[:,9],B[:,9])),
            zero_same_actual_B0_bitwise=bool(np.array_equal(value,B))if step==0 else None,
            no_new_L1_rejection=baseline_presealed[ident]['status']!='PASS'or s is not None)
        if step==0 and s and base['original_pass']:
            r['zero_compiled_wire_equal']=s['wire_SHA256']==base['wire_SHA256']
        rows.append(r)
    write(native/'ACTUAL.private.json',dict(step=step,rows=rows,physics_ticks=0,model_calls=0,all_six_actual_checks=True,
        labels_not_read_by_selector=True,full_P10_jaw_11_knots_including500ms=True))
    print('R1_ORIGINAL_NATIVE_CPU_SCORE_COMPLETE',step,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('step',type=int);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root,a.step);assert not effects
