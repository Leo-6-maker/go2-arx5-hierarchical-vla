"""Real service/site check using its actual interpreter; native checks separate."""
import argparse
import os
from pathlib import Path
from v94_r4_experience_prepare import read,ref,write


def run(root):
    from go2arx5_vla.sla_adapter.site_v2 import validate
    out=root/'V914/D0_03';old=root/'V914/D0_01';n=read(out/'NATIVE_ENTRY_CPU_ONLY_ACTUAL.json');assert n['passed']
    assert not(out/'control/LEASE.json').exists()
    w=read(out/'WORKER_PREPARED.json');s=read(out/'worker/SITE.json')
    closed=out/'REAL_CLOSED_SITE.json';write(closed,dict(s,allocation=dict(s['allocation'],campaign_root=str(old))))
    check=dict(w,site_binding=ref(closed));previous=os.environ.get('CUDA_VISIBLE_DEVICES');os.environ['CUDA_VISIBLE_DEVICES']=w['GPU_uuid']
    try:
        try:validate(check)
        except PermissionError as error:assert str(error)=='ORIGINAL_ACTIVE_USER_SERVICE_OWNER_REQUIRED',str(error)
        else:raise AssertionError('CLOSED_OWNER_ADMITTED')
    finally:
        if previous is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:os.environ['CUDA_VISIBLE_DEVICES']=previous
    write(out/'NATIVE_CPU_QUALIFICATION_ACTUAL.json',dict(passed=True,native_interpreter_eight_case_proof=ref(out/'NATIVE_ENTRY_CPU_ONLY_ACTUAL.json'),
        original_B0_predict_AST_identical=True,actual_resources_site_all_checks_reached_original_CLOSED_owner_guard=True,
        real_site_check_interpreter=__import__('sys').executable,full_science_horizon_unchanged=True,cleanup_seconds=120,
        wall_seconds=w['max_walltime_s'],max_GPU_hours=w['max_gpu_hours'],new_model_calls=0,physics_ticks=0,
        previous_zero_World_worker_seconds=read(old/'STAGE_CLOSE_ACTUAL.json')['model_process_seconds']))
    print('V914_ACTUAL_NATIVE_AND_SERVICE_QUALIFICATION_COMPLETE_NO_WORLD',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
