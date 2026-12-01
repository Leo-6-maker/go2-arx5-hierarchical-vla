"""Prepare registered methods from immutable original data and joint W* only."""
import argparse
import json
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned,validate_arrays,matched_visits
from v913_cpu import write,ref
from v913_motion import PLAN


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    b=read(root/'V912/PREPARED_01/CORE_BINDING.json');grant=root/'V913/NIGHT_AUTHORIZATION_AND_BINDING_ACTUAL.json'
    assert read(grant)['plan_SHA']==PLAN
    out=root/'V913/PREPARED_02';out.mkdir(mode=0o700)
    result=read(root/'V913/CPU_WITNESS_03/W_STAR_AND_CLASSES_ACTUAL.private.json')
    local=result['class_results']['LOCAL_CUBIC8']['training_class_eligible']
    point=result['class_results']['POINTWISE']['training_class_eligible']
    with np.load(pinned(b['dataset']))as f:original={k:f[k].copy()for k in f.files}
    rows=read(pinned(b['rows']));old,new=validate_arrays(original,rows)
    visits=np.load(pinned(b['visits']));assert np.array_equal(visits,matched_visits(old,new))
    with np.load(pinned(result['common_W_star']))as f:indices=f['rows'];W=f['physical_H40'].copy()
    assert np.array_equal(indices,np.arange(360,402))
    witness={k:v.copy()for k,v in original.items()}
    for i,value in zip(indices,W,strict=True):
        T=matrix10(value);mask=original['common_fit_mask'][i]
        assert np.all(~mask[10:]);witness['target_position'][i,mask]=T[mask,:3,3];witness['target_rotation'][i,mask]=T[mask,:3,:3]
    for name in original:
        if name not in ('target_position','target_rotation'):assert np.array_equal(original[name],witness[name],equal_nan=True)
    # W* is raw physical policy EEF10 at original50ms knots. It is NOT the
    # compiler's world reference or its delayed intent relabelled as raw.
    maximum=0.
    from v96_f9_full_action_cpu import inverse,decode
    with np.load(pinned(b['evaluation_cache']))as f:bases=f['base'].copy()
    for base in bases[:3]:
        mask=np.ones(40,bool);inverse_result=inverse(base,base,mask)
        assert inverse_result['supported'].all()
        maximum=max(maximum,float(np.abs(decode(base,inverse_result['logits'])-base).max()))
    assert maximum<1e-12
    is_old=np.array([r['origin']=='OLD'for r in rows],bool)
    for name,a in [('TEACHER',original),('WITNESS',witness)]:
        with(out/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**a,is_old=is_old)
    methods=[]
    for role,rep,target,ret in [('M1','LOCAL_CUBIC8','TEACHER',0),('M2','LOCAL_CUBIC8','WITNESS',0),
                              ('M3','LOCAL_CUBIC8','WITNESS',1),('M5','POINTWISE','WITNESS',1)]:
        eligible=local if rep=='LOCAL_CUBIC8'else point
        methods.append(dict(id=role,representation=rep,retention_lambda=ret,init_seed=539700,
            eligible=eligible,skip_reason=None if eligible else'CPU_CLASS_BELOW_PREDECLARED5PERCENT',
            dataset=ref(out/(target+'.npz')),target=target,input_dim=2336,base6=False,
            formal_cap=250,fixed_cap=432,engineering_updates=2))
    write(out/'CORE_BINDING.json',dict(schema='V913_REAL_DATA_METHOD_BINDING',plan_SHA=PLAN,user_allocation=ref(grant),
        original_binding=ref(root/'V912/PREPARED_01/CORE_BINDING.json'),original_dataset=b['dataset'],rows=b['rows'],visits=b['visits'],
        methods=methods,common_W_star=pinned(result['common_W_star']).as_posix(),common_W_star_SHA256=sha(pinned(result['common_W_star'])),
        dataset_roles_preserved=True,original_masks_visits_unchanged=True,W_star_raw_policy_clock='H40_50MS',
        raw_B0_inverse_roundtrip_max=maximum,no_compiled_world_or_future_label_substitution=True,
        original_scorer=b['original_scorer'],evaluation_roster=b['evaluation_roster'],evaluation_cache=b['evaluation_cache'],
        original_deadline_epoch=1796445712,base6_status='CAUSAL_PORT_QUALIFICATION_PENDING_NOT_SILENT_SKIP',
        sources={p.name:sha(p)for p in Path(__file__).parent.glob('v913*.py')}))
    print('V913_METHOD_DATA_READY',json.dumps(methods),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
