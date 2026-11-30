"""Audit real unready D9 and deny training before any GPU/model/optimizer import."""
import argparse
import ast
import importlib.abc
import json
from pathlib import Path
import sys
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write
import v97_f9_dataset_contract as contract


class NoGPUOrOptimizerImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0]in ['jax','jaxlib','optax','flax','openpi']:
            raise RuntimeError('CPU_GATE_MUST_DENY_BEFORE_GPU_OR_OPTIMIZER_IMPORT:'+fullname)
        return None


def run(root):
    out=root/'V97/F9_PAIR_PREP_CPU_04';assert not out.exists();out.mkdir(mode=0o700)
    cases=[root/'V97/D9_ENTRY_02'/cid for cid in ['V97_D9_F1_FIT_01','V97_D9_F2_FIT_01','V97_D9_F2_HEAD_HELD_01']]
    admission=contract.audit_native(cases)
    assert not admission['passed']and admission['episodes'][0]['actual_genuine_seen_in_progress']==1
    assert admission['episodes'][0]['selected_genuine_accepted']==0
    write(out/'REAL_CURRENT_D9_ADMISSION.json',admission)
    old=root/'V97/F9_OLD_READER_01';audit=read(old/'PUBLIC_ACTUAL.json')
    assert sha(old/'OLD360.npz')==audit['numeric_SHA256']and sha(old/'ROWS.json')==audit['rows_SHA256']
    with np.load(old/'OLD360.npz',allow_pickle=False)as f:arrays={k:f[k].copy()for k in f.files}
    rows=[dict(r,origin='OLD')for r in read(old/'ROWS.json')]
    try:contract.validate_arrays(arrays,rows)
    except ValueError as error:old_only_rejection=str(error)
    else:raise AssertionError('OLD360_WITHOUT_REAL_D9_WRONGLY_ADMITTED')
    assert old_only_rejection=='TWO_GENUINE_TRAIN_EPISODES_WITH8_ELIGIBLE_ROWS_REQUIRED'
    invalid_arrays=[]
    for name in ['neutral_previous_slot','unobserved_mask','NaN_supported_target','undeclared_Control_array']:
        broken=dict(arrays)
        if name=='neutral_previous_slot':
            broken['x']=arrays['x'].copy();broken['x'][:,-1]=0.
        elif name=='unobserved_mask':
            i,k=np.argwhere(~arrays['original_mask'])[0];broken['common_fit_mask']=arrays['common_fit_mask'].copy();broken['common_fit_mask'][i,k]=True
        elif name=='NaN_supported_target':
            i,k=np.argwhere(arrays['original_mask'])[0];broken['target_width']=arrays['target_width'].copy();broken['target_width'][i,k]=np.nan
        else:broken['UNDECLARED_ARRAY_FIXTURE']=np.ones(1)
        try:contract.validate_arrays(broken,rows)
        except ValueError as error:invalid_arrays.append(dict(fixture=name,rejected=str(error)))
        else:raise AssertionError('INVALID_TRAINING_ARRAY_ADMITTED:'+name)
    assert len(invalid_arrays)==4 and all(x['rejected']!=old_only_rejection for x in invalid_arrays)
    # This is a negative binding fixture with an actual failed data receipt.
    # It has no synthetic successful episodes or GPU allocation.
    fixture=out/'DENY_ONLY_NOT_DISPATCH_BINDING.json'
    write(fixture,dict(actual_allocation=ref(root/'V97/USER_ALLOCATION_ACTUAL.json'),
        real_D9_admission=ref(out/'REAL_CURRENT_D9_ADMISSION.json'),fixture_only_not_dispatchable=True))
    assert not any(m in sys.modules for m in ['jax','optax','flax','openpi'])
    blocker=NoGPUOrOptimizerImports();sys.meta_path.insert(0,blocker)
    try:
        import v97_f9_pair_train as worker
        forbidden_run=out/'NO_TRAINING_DIRECTORY_ALLOWED'
        try:worker.run(fixture,forbidden_run,'qJ')
        except PermissionError as error:entry_rejection=str(error)
        else:raise AssertionError('FAILED_D9_DATA_REACHED_GPU_OR_TRAINING')
        assert entry_rejection=='REAL_THREE_D9_ADMISSION_REQUIRED_BEFORE_GPU'
        assert not forbidden_run.exists()and not any(m in sys.modules for m in ['jax','optax','flax','openpi'])
        fixture_events=out/'CPU_FIXTURE_EVENTS_NOT_OPTIMIZER_INVOCATIONS.jsonl'
        worker.start_once(fixture_events,set(),'CPU_FIXTURE_NOT_REAL_UPDATE',0,'NO_OPTIMIZER_CALLED')
        try:worker.start_once(fixture_events,worker.started_updates(fixture_events),'CPU_FIXTURE_NOT_REAL_UPDATE',0,'NO_OPTIMIZER_CALLED')
        except PermissionError as error:unknown_rejection=str(error)
        else:raise AssertionError('UNKNOWN_UPDATE_START_REPLAYED')
        assert len(fixture_events.read_text().splitlines())==1
        existing=out/'UNRELATED_DIRECTORY_CPU_FIXTURE_ONLY';existing.mkdir()
        write(existing/'GPU_STARTED.json',dict(job='CPU_FIXTURE_NOT_A_REAL_PBS_JOB',binding_SHA256='NOT_THE_BINDING'))
        for mode in ['qJ','qMcold']:
            assert not worker.failure_receipt_if_owned(fixture,existing,mode,RuntimeError('CPU_FIXTURE_ONLY'),True)
        assert not(existing/'FAILURE.json').exists()
    finally:sys.meta_path.remove(blocker)
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as j
    assert jax.default_backend()=='cpu'
    # Scalar type experiment only: no full head initialization or network call.
    old_scale_dtype=str((j.ones(1,j.float32)/np.sqrt(2336)).dtype)
    explicit_scale_dtype=str((j.ones(1,j.float32)/j.asarray(np.sqrt(2336),j.float32)).dtype)
    assert explicit_scale_dtype=='float32'
    # The two-layer head itself and the optimizer remain uninstantiated.
    for name in ['v97_f9_dataset_contract.py','v97_f9_pair_train.py','v97_pose_math.py']:
        ast.parse((Path(__file__).parent/name).read_text())
    public=dict(schema='V97_F9_MATCHED_WORKER_PREPARATION_CPU_ACTUAL',client_date_sgt='2026-12-01',
        real_D9_admission=admission,old360_only_denied=old_only_rejection,
        actual_worker_entry_denied_before_JAX_GPU_or_optimizer_import=entry_rejection,
        no_training_output_directory_created=True,paired_worker_syntax_only_not_real_training_qualification=True,
        fixture_unknown_START_after_reader_reload_rejected=unknown_rejection,
        duplicate_qJ_or_foreign_job_directory_not_modified=True,
        invalid_real_array_derivatives_rejected=invalid_arrays,
        scalar_scale_dtype_with_x64=dict(previous_numpy_scalar=old_scale_dtype,explicit_float32=explicit_scale_dtype),
        matched_worker_prepared=dict(roles=['J','M'],formal_each=250,engineering_each=2,
            qualification_full_cold_restore_after_step1_then_step2=True,qualification_never_inherited_by_formal=True,
            checkpoints=[0,100,250],common_sealed_250x64_visits=True,no_scheduler_submission_code=True,
            optimizer_START_keys_not_replayed=True,actual_fresh_head_parameters=736024),
        actual_real_head_initializations=0,actual_real_head_network_calls=0,actual_optimizer_updates=0,
        new_physics_ticks=0,new_PBS=0,actual_hardware_qualification=False,
        future_data_builder_Binding_and_actual_PBS_resource_admission_still_required=True,
        source_SHA256=sha(Path(__file__)),worker_SHA256=sha(Path(__file__).parent/'v97_f9_pair_train.py'),
        dataset_contract_SHA256=sha(Path(contract.__file__)),math_SHA256=sha(Path(__file__).parent/'v97_pose_math.py'))
    write(out/'PUBLIC_ACTUAL.json',public)
    print(json.dumps({k:public[k]for k in ['old360_only_denied','actual_worker_entry_denied_before_JAX_GPU_or_optimizer_import','scalar_scale_dtype_with_x64','actual_real_head_network_calls','actual_optimizer_updates']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
