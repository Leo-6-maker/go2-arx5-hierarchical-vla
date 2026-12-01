"""Rebind a known pre-model, zero-World window defect to a fresh cold stage."""
import argparse
import os
import math
from pathlib import Path
import time
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref
from v914_native_entry import entry,validate_case


def run(root):
    old=root/'V914/D0_01';out=root/'V914/D0_03';closed=read(old/'STAGE_CLOSE_ACTUAL.json')
    assert closed['started_cards']==[]and closed['known_ticks']==closed['unknown_results']==0
    assert closed['component_counts']==dict(START=0,COMPLETE=0)
    assert all(read(old/p)['status']=='CLOSED'for p in ['control/LEASE.json','worker/control/LEASE.json'])
    assert 'FINITE_ALLOCATED_WINDOW_AND_SAVE_EXIT_REQUIRED'in read(old/'worker/RESULT.private.json')['failure']
    for p in [old/'SUPERVISOR.private.json',old/'worker/SUPERVISOR.private.json']:
        assert not(Path('/proc')/str(read(p)['pid'])).exists()
    def replace(v):
        if isinstance(v,str):return str(out)+v[len(str(old)):]if v.startswith(str(old))else v
        if isinstance(v,list):return [replace(x)for x in v]
        if isinstance(v,dict):return {replace(k):replace(x)for k,x in v.items()}
        return v
    m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);dirs(out/'worker');(out/'worker/ipc').mkdir()
    previous=read(old/'PREPARED_ENTRY.json');reg=read(old/'COMPARISON.json')
    reg['zero_World_technical_predecessor']=ref(old/'STAGE_CLOSE_ACTUAL.json');write(out/'COMPARISON.json',reg)
    worker=replace(read(Path(previous['worker']['path'])))
    worker['max_gpu_hours']=math.nextafter(worker['max_walltime_s']/3600,float('inf'))
    deadline=min(worker['deadline_epoch'],time.time()+worker['max_walltime_s']-120)
    authority=replace(read(old/'AUTHORITY_ABI_COMPAT.json'));authority.update(deadline_epoch=deadline,zero_World_predecessor=ref(old/'STAGE_CLOSE_ACTUAL.json'))
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    site=replace(read(old/'worker/SITE.json'));site['allocation_deadline_epoch']=deadline+120;write(out/'worker/SITE.json',site)
    changes=dict(deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'))
    worker.update(**changes,site_binding=ref(out/'worker/SITE.json'));write(out/'WORKER_PREPARED.json',worker)
    parent=replace(read(Path(previous['parent']['path'])));parent.update(**changes,resident_server_spec=ref(out/'WORKER_PREPARED.json'))
    write(out/'PARENT_PREPARED.json',parent);rows=[];schedule={x['id']:x for x in reg['schedule']}
    for row in previous['cases']:
        original=read(Path(row['spec']['path']));folder=out/row['id'];dirs(folder)
        write(folder/'PANEL.json',read(Path(original['registered_panel']['path'])))
        spec=replace(original);spec.update(**changes,resident_server_spec=ref(out/'WORKER_PREPARED.json'),registered_panel=ref(folder/'PANEL.json'))
        validate_case(spec,reg,schedule[row['id']],base);dest=folder/'SEALED_SPEC.json';write(dest,spec)
        assert m.case_main(dest,None,preflight=True)==0;rows.append(dict(id=row['id'],spec=ref(dest)))
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),worker=ref(out/'WORKER_PREPARED.json'),cases=rows))
    write(out/'NATIVE_ENTRY_CPU_ONLY_ACTUAL.json',dict(passed=True,actual_full_native_entry_cases=8,
        actual_interpreter=__import__('sys').executable,cases=rows,
        original_B0_predict_AST_identical=read(old/'NATIVE_CPU_QUALIFICATION_ACTUAL.json')['original_B0_predict_AST_identical'],
        worker_window_seconds=worker['max_walltime_s'],derived_GPU_hours_rounding_up=True,
        previous_zero_World=ref(old/'STAGE_CLOSE_ACTUAL.json'),no_noise_redraw=True,model_calls=0,physics_ticks=0))
    print('V914_EIGHT_NATIVE_CPU_REPAIR_PASS_SITE_SERVICE_CHECK_PENDING',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
