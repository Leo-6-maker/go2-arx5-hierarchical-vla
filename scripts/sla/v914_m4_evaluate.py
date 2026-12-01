"""Original charged evaluation with only M4's restored state and current6 input."""
import argparse
import inspect
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write


def prepare(root):
    from v914_m4_port import current
    out=root/'V914/M4_EVAL_INPUT_01';out.mkdir()
    base=read(root/'V912/PREPARED_01/CORE_BINDING.json')
    roster=read(Path(base['evaluation_roster']['path']))['rows'];contexts=read(Path(base['contexts']['path']))
    with np.load(root/'V913/BASE6_PREPARED_01/BASE6.private.npz')as f:
        mean=f['mean'].copy();std=f['std'].copy();expected=f['evaluation136'].copy()
    features=[];ticks=[];errors=[]
    for i,row in enumerate(roster):
        c=contexts[row['id']];sample=next(s for s in c['two_samples']if s['native_end_step']==c['native_step'])
        _,value=current(sample,c['native_step'],mean,std)
        difference=float(np.abs(value-expected[i]).max());assert difference<=1e-6
        errors.append(difference);features.append(value);ticks.append(c['native_step'])
    with np.load(base['evaluation_cache']['path'])as f:a={k:f[k].copy()for k in f.files}
    assert a['x'].shape==(136,2336)
    a['x']=np.concatenate([a['x'],np.stack(features)],axis=1)
    with(out/'CACHE.private.npz').open('xb')as f:np.savez_compressed(f,**a)
    write(out/'ACTUAL.json',dict(passed=True,evaluation136_current_features_exact=max(errors)==0.,
        normalized_feature_max_error=max(errors),normalized_feature_atol=1e-6,normalizer_TRAIN324_only=True,
        original_cache=base['evaluation_cache'],augmented_cache=ref(out/'CACHE.private.npz'),
        feature_port=ref(Path(inspect.getsourcefile(current))),native_steps=ticks,
        no_extra_input_to_frozen_Control_or_F7B=True,original_48_136_masks_noise_and_population_unchanged=True,
        no_new_model_calls_or_updates_or_physics=True))


def cached(root,step):
    import v913_evaluate as old
    assert read(root/'V914/M4_EVAL_INPUT_01/ACTUAL.json')['passed']
    b=read(root/'V913/STATES_M4_01/HOPPER_BINDING.json')
    method=next(m for m in b['methods']if m['id']=='M4');assert method['base6']and method['precursor']=='M3'
    old.ROLE='M4';old.METHOD=method
    ordinary=old.core_binding(root)
    old.core_binding=lambda root:dict(ordinary,evaluation_cache=ref(root/'V914/M4_EVAL_INPUT_01/CACHE.private.npz'))
    source=inspect.getsource(old.restore_cpu);before="s=root/'V913/STATES_FIRST4_01'"
    assert source.count(before)==1
    source=source.replace(before,"s=root/'V913/STATES_M4_01'")
    exec(compile(source,'<original-restore-M4-full-state-path-only>','exec'),old.__dict__)
    old.cached(root,step)


def necessary(root):
    import v913_cached_screen as original
    source=inspect.getsource(original.run)
    for before,after in [("for role in ['M1','M2','M3']:","for role in ['M4']:"),
                         ("out=root/'V913/CACHED_NECESSARY_SCREEN_01'","out=root/'V913/CACHED_NECESSARY_SCREEN_M4_02'")]:
        assert source.count(before)==1;source=source.replace(before,after)
    ns=dict(original.__dict__);exec(compile(source,'<original-necessary-screen-M4-role-only>','exec'),ns);ns['run'](root)
    p=root/'V913/CACHED_NECESSARY_SCREEN_M4_02/ACTUAL.json';result=read(p)['rows'][0]
    assert result['role']=='M4'
    if result['necessary_retention_already_falsified']:
        from v97_f9_dataset_contract import sha
        state=root/'V913/STATES_M4_01'
        write(root/'V913/GATES/M4_CORE100_ACTUAL.json',dict(actual_gate_passed=False,
            binding_SHA256=sha(state/'HOPPER_BINDING.json'),checkpoint100_SHA256=sha(state/'M4/STEP0100/COMPLETE.json'),
            known_F1_failures=result['known_F1_necessary_retention_failures'],
            full_fixed_evaluation_complete=False,necessary_retention_falsified=True,
            source_screen=ref(p),no_missing_full_composite_outputs_fabricated=True,
            conditional150_closed=True,native_admitted=False))
    print('M4_NECESSARY_RETENTION',result['necessary_retention_already_falsified'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['prepare','cached0','cached100','necessary']);a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode.startswith('cached'):cached(a.root,int(a.mode[6:]))
    else:
        # The original raw diagnostic scorer imports SciPy. Use its existing
        # SLA CPU environment, retaining its source and all thresholds; the
        # separate native feature/entry qualifications remain separate claims.
        import importlib.util
        if importlib.util.find_spec('scipy')is None:raise RuntimeError('ORIGINAL_RAW_SCORER_SLA_CPU_ENV_REQUIRED')
        from v97_d9_native_entry import entry
        entry().bind_native(read(a.root/'V910/COLLECTION_ENTRY_01B/EXECUTION_SPEC.json'))
        import mujoco
        from go2arx5_vla.world_model.native_replay import forbid_integration
        with forbid_integration(mujoco)as effects:necessary(a.root);assert not effects
