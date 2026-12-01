"""Original raw/L1/jaw eleven-point checks for registered method outputs."""
import argparse
import copy
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,pinned
from v911_native_cpu import NativeCase
from v913_cpu import write,checked
from v911_motion import residual,ALPHAS,select


def run(root,role,step):
    from scripts.pi0292.eval_contract import matrix10
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');roster=read(pinned(b['evaluation_roster']));ctx=read(pinned(b['contexts']))
    oldbase=read(pinned(b['baseline_vector']));out=root/f'V913/EVAL/{role}/STEP{step:04d}'
    native=out/'NATIVE_CPU';native.mkdir(mode=0o700);rows=[]
    for item in roster['rows']:
        ident=item['id']
        with np.load(out/(ident+'.npz'))as f:value=f['physical_H40'].copy();B=f['base_B0'].copy();n=f['normalized'].copy()
        c=copy.deepcopy(ctx[ident]);case=NativeCase(c,n,native/ident);base=case.compile(B)
        z=residual(B,value,matrix10);grid=[];values={}
        for alpha in ALPHAS:
            v,r=checked(case,B,z,alpha,base,c);grid.append(r)
            if v is not None:values[alpha]=v
        selected=select(grid);v=values[selected['alpha']]if selected else B.copy()
        with(native/(ident+'.npz')).open('xb')as f:np.savez_compressed(f,selected=v,unscaled=value,base_B0=B)
        row=dict(id=ident,dataset_row=item['dataset_row'],scope=item['scope'],original_baseline_status=oldbase[ident]['status'],
             actual_B0_status=base['status'],selected_alpha=selected['alpha']if selected else None,
             selected=selected,grid=grid,B0_compiled=base,B0_P10_intent=base.get('P10_policy_intent'),
             selected_P10_intent=selected.get('P10_policy_intent')if selected else None,
             raw_jaw_bitwise=bool(np.array_equal(value[:,9],B[:,9])),
             zero_same_actual_B0_bitwise=bool(np.array_equal(value,B))if step==0 else None,
             no_new_L1_rejection=oldbase[ident]['status']!='PASS'or selected is not None)
        if step==0 and selected and base['original_pass']:row['zero_compiled_wire_equal']=selected['wire_SHA256']==base['wire_SHA256']
        rows.append(row)
    write(native/'ACTUAL.private.json',dict(role=role,step=step,rows=rows,physics_ticks=0,model_calls=0,
          all_six_actual_checks=True,raw_not_added_to_runtime_selector=True,jaw_samples_ms=list(range(0,501,50))))
    print('V913_ORIGINAL_NATIVE_CPU_COMPLETE',role,step,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('role');p.add_argument('step',type=int);a=p.parse_args()
    from v97_d9_native_entry import entry
    entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    with forbid_integration(mujoco)as effects:run(a.root,a.role,a.step);assert not effects
