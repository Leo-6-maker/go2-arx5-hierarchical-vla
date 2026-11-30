"""Preserve a pre-model technical rejection; bind original +120s allocation cleanup margin."""
import argparse
import copy
import importlib.util
from pathlib import Path
import sys
import time
from v94_r4_experience_prepare import read, ref, sha, write
from v94_r4_experience_native import validate_registration
from v94_r4_experience_entry_repair import entry_repaired, role_guard, historical_ref


def prepare(root, attempt=1):
    old = root/'V93/REC_R4_ROUND01'
    assert attempt in [1, 2]
    out = root/f'V93/REC_R4_ROUND01_TECH{attempt:02d}'
    assert not out.exists()
    closed = read(old/'ROUND_CLOSE.private.json')
    assert closed['started_cards'] == closed['ticks'] == 0
    assert read(old/'control/LEASE.json')['status'] == read(old/'worker/control/LEASE.json')['status'] == 'CLOSED'
    failure = read(old/'worker/RESULT.private.json')
    assert 'FINITE_ALLOCATED_WINDOW_AND_SAVE_EXIT_REQUIRED' in failure['failure']
    assert not (old/'COMPONENT_CALLS.jsonl').exists()
    if attempt == 2:
        extra = root/'V93/REC_R4_ROUND01_TECH01'
        assert read(extra/'ROUND_CLOSE.private.json')['started_cards'] == read(extra/'ROUND_CLOSE.private.json')['ticks'] == 0
        assert read(extra/'control/LEASE.json')['status'] == read(extra/'worker/control/LEASE.json')['status'] == 'CLOSED'
        assert not (extra/'COMPONENT_CALLS.jsonl').exists()
        assert "ModuleNotFoundError: No module named 'v94_r4_experience_prepare'" in (extra/'worker/logs/worker.log').read_text()
    reg = read(old/'COMPARISON.json')
    validate_registration(reg)
    m = entry_repaired()
    _, base, template = historical_ref()
    m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    def replace_paths(v):
        if isinstance(v, str):
            return str(out)+v[len(str(old)):] if v.startswith(str(old)) else v
        if isinstance(v, list):
            return [replace_paths(x) for x in v]
        if isinstance(v, dict):
            return {replace_paths(k): replace_paths(x) for k, x in v.items()}
        return v
    dirs(out)
    dirs(out/'worker')
    (out/'worker/ipc').mkdir()
    prior = read(old/'PREPARED_ENTRY_REPAIR.json')
    reg['known_zero_card_technical_predecessor'] = ref(old/'ROUND_CLOSE.private.json')
    reg['site_window_repair_source'] = ref(Path(__file__))
    if attempt == 2:
        reg['known_missing_helper_technical_predecessor'] = ref(extra/'ROUND_CLOSE.private.json')
    write(out/'COMPARISON.json', reg)
    authority = read(old/'NATIVE_AUTHORITY_ABI_COMPAT.json')
    authority['known_zero_card_technical_predecessor'] = ref(old/'ROUND_CLOSE.private.json')
    write(out/'NATIVE_AUTHORITY_ABI_COMPAT.json', authority)
    site = replace_paths(read(old/'worker/SITE.json'))
    deadline = authority['deadline_epoch']
    assert deadline-time.time() > 2400
    assert site['allocation_deadline_epoch'] == deadline
    site['allocation_deadline_epoch'] = deadline+120
    write(out/'worker/SITE.json', site)
    worker = replace_paths(read(Path(prior['worker']['path'])))
    worker['comparison_registration'] = ref(out/'COMPARISON.json')
    worker['sim_only_project_authorization'] = ref(out/'NATIVE_AUTHORITY_ABI_COMPAT.json')
    worker['site_binding'] = ref(out/'worker/SITE.json')
    worker['allocation_deadline_epoch'] = deadline+120
    worker['sample_noise'] = read(Path(prior['worker']['path']))['sample_noise']
    assert worker['deadline_epoch'] == deadline
    write(out/'worker/PREPARED_SPEC.json', worker)
    # Existing real CUDA bank is reused by immutable reference, no new draws/calls.
    (out/'CUDA_NOISE.json').symlink_to(old/'CUDA_NOISE.json')
    parent = replace_paths(read(Path(prior['parent']['path'])))
    parent.update(comparison_registration=ref(out/'COMPARISON.json'),
                  sim_only_project_authorization=ref(out/'NATIVE_AUTHORITY_ABI_COMPAT.json'),
                  resident_server_spec=ref(out/'worker/PREPARED_SPEC.json'), allocation_deadline_epoch=deadline+120)
    write(out/'PREPARED_PARENT.json', parent)
    changed = []
    by = {x['id']: x for x in reg['schedule']}
    for row in prior['cases']:
        folder = out/row['id']
        dirs(folder)
        old_spec = read(Path(row['spec']['path']))
        spec = replace_paths(old_spec)
        panel = read(Path(old_spec['registered_panel']['path']))
        write(folder/'PANEL.json', panel)
        spec.update(comparison_registration=ref(out/'COMPARISON.json'),
                    sim_only_project_authorization=ref(out/'NATIVE_AUTHORITY_ABI_COMPAT.json'),
                    resident_server_spec=ref(out/'worker/PREPARED_SPEC.json'), registered_panel=ref(folder/'PANEL.json'),
                    allocation_deadline_epoch=deadline+120)
        assert spec['deadline_epoch'] == old_spec['deadline_epoch']
        role_guard(spec, reg, by[row['id']], base)
        p = folder/'ENTRY_REPAIR_SPEC.json'
        write(p, spec)
        changed.append(dict(id=row['id'], spec=ref(p), prior_spec=row['spec']))
    write(out/'PREPARED_ENTRY_REPAIR.json', dict(cases=changed, worker=ref(out/'worker/PREPARED_SPEC.json'),
          parent=ref(out/'PREPARED_PARENT.json'), repair_source=prior['repair_source'],
          site_window_correction=ref(Path(__file__)), previous_closed_without_native=ref(old/'ROUND_CLOSE.private.json')))
    # Pure contract fixture: resource and registration validation are still real at startup.
    contract_source = Path('/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-core-hopper-v1-checkpoint-rgb16-20261121-01/source/src/go2arx5_vla/sla_adapter/site_v2.py')
    from go2arx5_vla.sla_adapter.site_v2 import contract
    assert sha(Path(sys.modules[contract.__module__].__file__)) == sha(contract_source)
    actual = dict(host=site['host'], uid=site['uid'], GPU_uuid=site['GPU_uuid'], GPU_name=site['GPU_name'],
                  CUDA_VISIBLE_DEVICES=site['GPU_uuid'], GPU_free_bytes=worker['allocator_limit_bytes']+site['GPU_headroom_bytes']+1,
                  host_available_bytes=site['host_headroom_bytes']+1,
                  GPU_total_bytes=(worker['allocator_limit_bytes']-4096)/worker['JAX_memory_fraction'],
                  cache_filesystem='fuseblk', paths=site['paths'], campaign_active=True, campaign_STOP=False,
                  campaign_owner='EXISTING_LOCAL_PC', campaign_deadline_epoch=deadline)
    contract(site, worker, actual, now=time.time())
    broken = copy.deepcopy(site)
    broken['allocation_deadline_epoch'] = deadline
    try:
        contract(broken, worker, actual, now=time.time())
    except PermissionError as e:
        assert str(e) == 'FINITE_ALLOCATED_WINDOW_AND_SAVE_EXIT_REQUIRED'
    else:
        raise AssertionError('ORIGINAL_CLEANUP_MARGIN_GUARD_NOT_EXERCISED')
    write(out/'SITE_WINDOW_CPU_ACTUAL.json', dict(status='ORIGINAL_SITE_CONTRACT_FIXTURE_PLUS120_PASS_ZERO_MARGIN_REJECTS',
          actual_resource_or_ACTIVE_lease_claim=False, contract_source=ref(contract_source), source=ref(Path(__file__)),
          unchanged_science_deadline_epoch=deadline, allocation_cleanup_deadline_epoch=deadline+120,
          no_model_or_optimizer_calls=True, no_new_noise_calls=True, no_new_physics=True, cases=12,
          original_pre_model_failure=ref(old/'worker/RESULT.private.json'), old_run_closed=ref(old/'ROUND_CLOSE.private.json')))
    print('SITE_WINDOW_REPAIR12_PREPARED_SAME_SCIENCE_DEADLINE')


def preflight(root, attempt=1):
    out = root/f'V93/REC_R4_ROUND01_TECH{attempt:02d}'
    prepared = read(out/'PREPARED_ENTRY_REPAIR.json')
    m = entry_repaired()
    for row in prepared['cases']:
        p = Path(row['spec']['path'])
        assert sha(p) == row['spec']['sha256']
        assert m.case_main(p, None, preflight=True) == 0
    write(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json', dict(status='ORIGINAL_NATIVE_ENTRY_AND_R4_STOP_IDENTITY12_CPU_PASS',
          cases=prepared['cases'], interpreter=sys.executable, correction=prepared['repair_source'],
          site_window_fixture=ref(out/'SITE_WINDOW_CPU_ACTUAL.json'), model_calls=0, physics_ticks=0,
          original_frozen_controls_and_STOP_unchanged=True, original_failed_CPU_and_service_preserved=True))
    print('SITE_WINDOW_SUCCESSOR_NATIVE12_CPU_PASS')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight'])
    p.add_argument('root', type=Path)
    p.add_argument('--attempt', type=int, choices=[1, 2], default=1)
    a = p.parse_args()
    globals()[a.mode](a.root, a.attempt)
