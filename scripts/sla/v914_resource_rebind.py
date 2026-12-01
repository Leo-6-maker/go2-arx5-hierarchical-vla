"""Refresh only a known-zero-execution F1 capsule after real resource admission.

This is a metadata helper for the existing finite dispatcher, not a queue or
resource scheduler. The original scientific allocation and card IDs stay pinned.
"""
import os
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref


def fresh(root,original,target_name,run_script,*,complete_site=True):
    assert original==root/'V914/F1_ONLY_TECH02'
    assert target_name.startswith('F1_ONLY_TECH02_RESOURCE_')and'/'not in target_name and'..'not in target_name
    target=root/'V914'/target_name;assert not target.exists()
    assert not(original/'EXECUTION_SPEC.json').exists()and not(original/'worker/EXECUTION_SPEC.json').exists()
    assert not list(original.glob('*/NATIVE_REQUEST.json'))and not(original/'COMPONENT_CALLS.jsonl').exists()
    prepared=read(original/'PREPARED_ENTRY.json');old_worker=read(Path(prepared['worker']['path']))
    def paths(value):
        if isinstance(value,str):return str(target)+value[len(str(original)):]if value.startswith(str(original))else value
        if isinstance(value,list):return [paths(x)for x in value]
        if isinstance(value,dict):return {k:paths(x)for k,x in value.items()}
        return value
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    from v914_f1_native import entry,validate
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    # Verify the real future actor dependency before any native execution.
    # Mathematical qualification alone does not prove deployment imports.
    import v914_live_selector
    import v914_probe_math
    assert ref(Path(v914_live_selector.__file__))==read(original/'ROSTER.json')['selector_source']
    dirs(target);dirs(target/'worker');(target/'worker/ipc').mkdir()
    reg=read(original/'COMPARISON.json')
    # Keep the original approved roster/allocation references, not rewritten copies.
    reg['zero_execution_resource_predecessor']=ref(original/'PREPARED_ENTRY.json')
    write(target/'COMPARISON.json',reg)
    wall=old_worker['max_walltime_s'];deadline=min(time.time()+wall-120,1796445712-300)
    assert deadline-time.time()>4000
    authority=read(original/'AUTHORITY_ABI_COMPAT.json');authority.update(deadline_epoch=deadline,
        zero_execution_resource_predecessor=ref(original/'PREPARED_ENTRY.json'))
    write(target/'AUTHORITY_ABI_COMPAT.json',authority)
    site=paths(read(original/'worker/SITE.json'));site['allocation_deadline_epoch']=deadline+120
    write(target/'worker/SITE.json',site)
    changes=dict(deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(target/'COMPARISON.json'),sim_only_project_authorization=ref(target/'AUTHORITY_ABI_COMPAT.json'),
        v914_roster=old_worker['v914_roster'])
    worker=paths(old_worker);worker.update(**changes,site_binding=ref(target/'worker/SITE.json'))
    write(target/'WORKER_PREPARED.json',worker)
    parent=paths(read(Path(prepared['parent']['path'])));parent.update(**changes,resident_server_spec=ref(target/'WORKER_PREPARED.json'))
    write(target/'PARENT_PREPARED.json',parent);cases=[];schedule={x['id']:x for x in reg['schedule']}
    for row in prepared['cases']:
        old_case=read(Path(row['spec']['path']));folder=target/row['id'];dirs(folder)
        write(folder/'PANEL.json',read(Path(old_case['registered_panel']['path'])))
        case=paths(old_case);case.update(**changes,resident_server_spec=ref(target/'WORKER_PREPARED.json'),registered_panel=ref(folder/'PANEL.json'))
        validate(case,reg,schedule[row['id']],base);p=folder/'PREPARED_SPEC.json';write(p,case)
        env=dict(os.environ,**case['native_environment']);env['PYTHONPATH']=os.environ['V914_DEPLOY_PYTHONPATH']+':'+case['native_environment']['PYTHONPATH']
        subprocess.run([case['python'],'-B',str(run_script),'--case',str(p),'--preflight'],env=env,check=True,capture_output=True)
        cases.append(dict(id=row['id'],spec=ref(p)))
    write(target/'PREPARED_ENTRY.json',dict(parent=ref(target/'PARENT_PREPARED.json'),worker=ref(target/'WORKER_PREPARED.json'),cases=cases,
        known_predecessor_execution_zero=True,original_card_allocation_unchanged=True,original_deadline_not_extended=True,
        new_native_entries_passed=True,actual_selector_dependency=ref(Path(v914_live_selector.__file__)),
        actual_NumPy_dependency=ref(Path(v914_probe_math.__file__)),
        physics_ticks=0,model_calls=0,source=ref(Path(__file__))))
    if complete_site:
        from go2arx5_vla.sla_adapter.site_v2 import validate as site_validate
        closed=read(target/'worker/SITE.json');closed['allocation']=dict(closed['allocation'],campaign_root=str(root/'V914/F1_ONLY_01'))
        assert read(root/'V914/F1_ONLY_01/control/LEASE.json')['status']=='CLOSED'
        write(target/'REAL_CLOSED_SITE_CPU.json',closed)
        os.environ['CUDA_VISIBLE_DEVICES']=worker['GPU_uuid']
        try:site_validate(dict(worker,site_binding=ref(target/'REAL_CLOSED_SITE_CPU.json')))
        except PermissionError as error:assert str(error)=='ORIGINAL_ACTIVE_USER_SERVICE_OWNER_REQUIRED',str(error)
        else:raise AssertionError('CLOSED_OWNER_ADMITTED')
        write(target/'NATIVE_CPU_QUALIFICATION_ACTUAL.json',dict(passed=True,
            original_resource_gate_passed_at_site_check=True,exact_original_CLOSED_owner_refused=True,
            new_native_entry_proof=ref(target/'PREPARED_ENTRY.json'),original_scope_and_cards_preserved=True,
            actual_callsite_proof=ref(root/'V914/F1_REPAIR_CPU_03/ACTUAL.json'),physics_ticks=0,model_calls=0))
    return target
