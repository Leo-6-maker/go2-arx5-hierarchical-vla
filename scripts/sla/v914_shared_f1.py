"""Cold compute-profile binding of the existing approved finite F1 dispatcher.

No controller, policy, physical contract, card, clock, role or selector changes.
The original .75/36-GiB waiting capsule is retained, then closed at zero effects.
"""
import argparse
from contextlib import closing
import hashlib
import inspect
import os
from pathlib import Path
import time

from v94_r4_experience_prepare import read, ref, sha, write
import v914_f1_run as original
import v914_resource_rebind as rebind
from v914_f1_native import entry

STAGE='F1_ONLY_TECH02_RESOURCE_SHARED50_01'


def profile(root):
    path=root/'V914/SHARED_F1_RESOURCE_PROFILE_01.json';p=read(path)
    assert p['profile']=='V914_COMPOSITE_DOT50_COLD_RESOURCE_ONLY'
    assert p['allocator_limit_bytes']==17175674880
    assert p['minimum_host_available_bytes']==32*1024**3
    assert p['JAX_memory_fraction']==.5 and not p['preallocate']
    assert p['source_SHA256']==sha(Path(__file__))
    for key in ['dot60_probe','dot50_probe']:
        a=read(Path(p[key]['path']));assert sha(Path(p[key]['path']))==p[key]['sha256']
        assert a['measured_memory_bound_pass']and a['known_one_input_physical_parity']and a['normalized_bitwise']
        assert a['physics_ticks']==a['optimizer_updates']==0
    a=read(Path(p['dot50_probe']['path']))
    assert a['allocator_pool_bound_pass']and a['device_memory']['peak_pool_bytes']<p['allocator_limit_bytes']
    assert a['process_peak_RSS_bytes']<20*1024**3
    assert not p['all_inputs_equivalence_claim'] and p['physical_contract_unchanged']
    return p,ref(path)


def apply_profile(spec,p,pin):
    result=dict(spec)
    if result.get('schema')=='SLA_SINGLE_GPU_EXISTING_SITE_V2':
        assert result['GPU_headroom_bytes']==2*1024**3
        result.update(host_headroom_bytes=p['minimum_host_available_bytes'],allocator_limit_bytes=p['allocator_limit_bytes'])
    else:
        result.update(minimum_host_available_bytes=p['minimum_host_available_bytes'],
            allocator_limit_bytes=p['allocator_limit_bytes'],JAX_memory_fraction=.5,
            qualified_compute_profile=pin)
        for key in ['gpu_environment','native_environment']:
            if key in result:
                result[key]=dict(result[key],XLA_PYTHON_CLIENT_MEM_FRACTION='.50',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    return result


def fresh(root):
    p,pin=profile(root)
    source=inspect.getsource(rebind.fresh)
    changes=[
        ("site=paths(read(original/'worker/SITE.json'));site['allocation_deadline_epoch']=deadline+120",
         "site=apply_profile(paths(read(original/'worker/SITE.json')),compute_profile,profile_pin);site['allocation_deadline_epoch']=deadline+120"),
        ("write(target/'WORKER_PREPARED.json',worker)","worker=apply_profile(worker,compute_profile,profile_pin)\n    write(target/'WORKER_PREPARED.json',worker)"),
        ("write(target/'PARENT_PREPARED.json',parent);cases=[]", "parent=apply_profile(parent,compute_profile,profile_pin)\n    write(target/'PARENT_PREPARED.json',parent);cases=[]"),
        ("validate(case,reg,schedule[row['id']],base);p=folder/'PREPARED_SPEC.json'", "case=apply_profile(case,compute_profile,profile_pin)\n        validate(case,reg,schedule[row['id']],base);p=folder/'PREPARED_SPEC.json'")]
    for before,after in changes:
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after)
    ns=dict(rebind.__dict__,apply_profile=apply_profile,compute_profile=p,profile_pin=pin)
    exec(compile(source,'<existing-cold-rebind-compute-fields-only>','exec'),ns)
    target=ns['fresh'](root,root/'V914/F1_ONLY_TECH02',STAGE,Path(__file__),complete_site=True)
    write(target/'COMPUTE_PROFILE_COLD_BINDING_ACTUAL.json',dict(epoch=time.time(),profile=pin,
        original_rebind=ref(Path(rebind.__file__)),bound_rebind_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        source=ref(Path(__file__)),same_cards_and_owner=True,no_physical_or_policy_changes=True))
    return target


def finite_run(root):
    p,pin=profile(root)
    fn,source=original.bound_run(STAGE)
    # Site admission already reserves its original 2 GiB. check_gpu independently
    # reserves the identical 2 GiB; do not add the same reserve twice in this
    # new compute profile. No force/contact/limit/STOP value is changed.
    before="resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes']+site['GPU_headroom_bytes'],36*1024**3)"
    after="resources=check_gpu(worker['GPU_uuid'],worker['allocator_limit_bytes'],worker['minimum_host_available_bytes'])"
    assert source.count(before)==1;source=source.replace(before,after)
    before="env.pop('XLA_PYTHON_CLIENT_PREALLOCATE',None)"
    assert source.count(before)==1;source=source.replace(before,"assert env['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'")
    ns=dict(fn.__globals__,__file__=__file__)
    exec(compile(source,'<existing-finite-F1-dispatcher-qualified-compute-profile-only>','exec'),ns)
    out=root/'V914'/STAGE
    w=read(out/'WORKER_PREPARED.json');s=read(Path(w['site_binding']['path']))
    assert w['qualified_compute_profile']==pin and w['JAX_memory_fraction']==.5
    assert s['allocator_limit_bytes']==w['allocator_limit_bytes']==p['allocator_limit_bytes']
    assert s['host_headroom_bytes']==w['minimum_host_available_bytes']==32*1024**3
    assert w['gpu_environment']['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
    write(out/'EXISTING_DISPATCHER_BINDING_ACTUAL.json',dict(epoch=time.time(),profile=pin,
        bound_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),source=ref(Path(__file__)),
        same_finite_dispatcher_owner_Journal_WorldLock=True,starts_cap=2,ticks_cap=71406,
        requests_cap=240,components_cap=720,first_unsafe_or_technical_closes_second=True,
        original_physical_policy_selector_and_data_contracts_unchanged=True))
    return ns['run'](root)


def main(root,prepare_only=False):
    from scripts.pi0292.durable import OwnerLock
    p,pin=profile(root)
    predecessor=root/'V914/F1_ONLY_TECH02_WAIT02'
    close=read(predecessor/'RESOURCE_WAIT_TERMINAL.json')
    assert close['actual_execution_root'] is None
    assert read(root/'V914/WAIT02_ZERO_EFFECT_COMPUTE_REBIND_CLOSE_ACTUAL.json')['OS_process_terminal_verified']
    with closing(OwnerLock(root/'V914/F1_ONLY_TECH02/PENDING_ACTIVATION.lock')):
        if not(root/'V914'/STAGE).exists():fresh(root)
        if not prepare_only:return finite_run(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('--fd',type=int)
    p.add_argument('--preflight',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if a.worker:raise SystemExit(entry().worker_main(a.worker))
    if a.case:raise SystemExit(entry().case_main(a.case,a.fd,preflight=a.preflight))
    main(a.root,a.prepare_only)
