"""Actual worker interpreter/imports and original site-contract CPU qualification."""
import argparse
import ast
import importlib
from pathlib import Path
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v96_native_entry import entry,role,case_fields


def method(code):
    tree=ast.parse(code);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Provider')
    return next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='predict')


def run(root):
    out=root/'V96/ENTRY_02';worker=read(out/'WORKER_PREPARED.json');m=entry();m.bind_imports(worker)
    from scripts.sla.core_hopper_native_scope import accepted
    assert len(accepted(worker))==3
    from go2arx5_vla.sla_adapter.site_v2 import contract
    resolved={}
    old_proof=read(root/'V95/SE_QUALIFICATION_01/WORKER_BUNDLE_CPU_ACTUAL.json')
    for name in ['v92_provider','f6_gripper_head','f6_head_train','f7_bounded_decoder','v91_sla_single_task','openpi.models.pi0']:
        module=importlib.import_module(name);p=Path(module.__file__);previous=old_proof['resolved_modules'][name]
        assert sha(p)==previous['SHA256'];resolved[name]=ref(p)
    for name in ['v96_native_entry','v96_f7b_provider','v95_neural_intermediate_archive']:
        module=importlib.import_module(name);resolved[name]=ref(Path(module.__file__))
    r=role(read(out/'COMPARISON.json'))
    previous=Path(root/'V95/CODE_SE_RUNTIME_01/v95_f7b_experience_provider.py').read_text()
    current=Path(__file__).with_name('v96_f7b_provider.py').read_text()
    capture=Path(__file__).with_name('v95_f7b_experience_provider_capture.py').read_text()
    assert ast.dump(method(current),include_attributes=False)==ast.dump(method(capture),include_attributes=False)
    mathematics=method(current)
    mathematics.body=[n for n in mathematics.body if not(isinstance(n,ast.ImportFrom)and n.module=='v95_neural_intermediate_archive')
                      and not(isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='save')]
    assert ast.dump(mathematics,include_attributes=False)==ast.dump(method(previous),include_attributes=False)
    binding=read(Path(worker['site_binding']['path']))
    fixture=dict(read(root/'V95/SE_QUALIFICATION_01/worker/READY.private.json')['site'])
    fixture.update(paths={k:str(Path(worker[k]).resolve())for k in ['parent_params','dataset','compilation_cache_dir']},
                   campaign_active=True,campaign_owner='EXISTING_LOCAL_PC',campaign_STOP=False,
                   campaign_deadline_epoch=worker['deadline_epoch'])
    contract(binding,worker,fixture,now=time.time())
    assert not(out/'control/LEASE.json').exists()and not(out/'worker/control/LEASE.json').exists()
    files={p.name:sha(p)for p in Path(__file__).parent.iterdir()if p.suffix in ['.py','.sh']}
    # Actual admission and site.validate run again after the real original register().
    # The synthetic ACTIVE fields above are only an explicit pure CPU fixture.
    write(out/'WORKER_BUNDLE_CPU_ACTUAL.json',dict(status='V96_ACTUAL_WORKER_IMPORT_SCOPE_AND_ORIGINAL_SITE_CONTRACT_CPU_PASS',
        actual_worker_imports_and_scope_CPU_pass=True,prediction_AST_identical_to_archive_only_V95=True,
        prediction_math_AST_identical_to_actual_V95_native=True,archive_only_extra_computation_no_new_forward=True,
        runtime_files=files,resolved_modules=resolved,site_contract_fixture_pass=True,
        fixture_is_not_actual_ACTIVE_allocation=True,no_active_allocation_created=True,no_model_instantiated=True,
        actual_original_owner_resource_site_validation_still_required_at_launch=True,
        model_calls=0,optimizer_updates=0,physics_ticks=0,source=ref(Path(__file__))))
    print('V96_ACTUAL_WORKER_IMPORT_SCOPE_AND_SITE_CPU_PASS_NO_MODEL')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
