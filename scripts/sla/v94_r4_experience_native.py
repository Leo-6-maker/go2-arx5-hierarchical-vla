"""Register V94 R4 diagnostic TRAIN scenes on the unchanged qualified M38 executor.

Only new role membership, causal observations and finite allocation change.
No new controller, receiver, safety library, task dynamics or model decoder.
"""
import argparse
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from v94_r4_experience_prepare import PLAN, LAUNCHER, WORK, R4, read, sha, ref, write

ORIGINAL = WORK/'HOLD-R4_DEV_0200'
TEMPLATE_CASE = ORIGINAL/'V61_R4_DEV_0200_N03_201/EXECUTION_SPEC.json'
DEADLINE = 1796445712  # 2026-12-05 12:41:52 SGT, original hard deadline.
ROUND_WALL = 4*3600
UNTOUCHED = ('source_sha', 'source_files', 'source_seal', 'student_proof', 'packages', 'arm', 'policy_from_world',
             'global_task_budget_s', 'stage_budget_s', 'mobile_safety_binding', 'mobile_safety_library',
             'mobile_safety_library_sha256', 'execution_clock_profile', 'physics_dt_s', 'WBC_changes',
             'safety_changes', 'hardware_connections_allowed', 'expert_training_eligible', 'max_ticks',
             'policy_queries', 'new_optimizer_updates_budget', 'new_training_visits_budget',
             'outer_library', 'observer_library', 'compiled_observer_result', 'compiled_outer_result',
             'native_binary', 'controller_binary', 'terminal_step_library', 'terminal_step_sha256',
             'terminal_planner_path', 'terminal_planner_sha256')


def entry():
    """The historical executor keeps its original physical ABI; V94 selects its new role."""
    assert sha(LAUNCHER) == '904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    sys.path.insert(0, str(LAUNCHER.parent))
    def module(name):
        s = importlib.util.spec_from_file_location(name, LAUNCHER)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m
    original = module('v94_original_qualified_r4_executor')
    m = module('v94_diagnostic_role_executor')
    # These module globals only dispatch registration predicates. Physical sources
    # remain pinned and loaded by the original case_main and worker_main.
    m.V4_PLAN = PLAN

    def comparison(registration, parent=None):
        roster = validate_registration(registration)
        prior = read(ORIGINAL/'COMPARISON.json')
        assert registration['comparison_model'] == prior['comparison_model']
        assert roster['fixed_behavior']['checkpoint_SHA256'] == R4
        return original.comparison_manifest(prior, parent)

    def rows(registration):
        validate_registration(registration)
        return registration['schedule']

    m.comparison_manifest = comparison
    m.v4_panel_rows = rows
    m.validate_place_case = validate_case
    return m


def pinned(r):
    p = Path(r['path'])
    assert sha(p) == r['sha256'], str(p)
    return read(p)


def validate_registration(reg):
    assert reg['plan'] == PLAN and reg['v94_mode'] == 'NATURAL_R4_SEPARATE_DIAGNOSTIC'
    roster = pinned(reg['v94_roster'])
    grant = pinned(roster['grant'])
    assert grant['actual_grant'] and grant['approved_plan_SHA'] == PLAN
    assert grant['experience']['starts_total'] == 24
    assert reg['v4_block'] == 'LONG_HOLD' and reg['v4_model_role'] == 'R4_DEV_0200'
    assert reg['round'] in [1, 2]
    cards = [c for c in roster['cards'] if c['round'] == reg['round']]
    assert len(cards) == 12 and [c['id'] for c in cards] == [r['id'] for r in reg['schedule']]
    assert sum(c['max_ticks'] for c in cards) == 428436
    assert reg['zero_training'] and reg['no_Teacher_takeover']
    assert reg['qualified_transport_spec'] == read(ORIGINAL/'COMPARISON.json')['qualified_transport_spec']
    assert reg['round_wall_hard_seconds'] == ROUND_WALL
    return roster


def case_fields(original, reg, row):
    roster = validate_registration(reg)
    card, = [c for c in roster['cards'] if c['id'] == row['id']]
    sc = roster['scenes'][card['scene_index']]
    ts = pinned(sc['teacher_spec'])
    assert ts['collection_split'] == 'TRAIN' and sha(Path(ts['model_path'])) == sc['scene']['sha256']
    assert card['natural'] and not card['Teacher_takeover'] and row['policy_seed'] == card['policy_seed']
    assert row['link'] == 'L1' and row.get('jaw_bridge') is None
    assert card['max_ticks'] == original['max_ticks'] == 35703 and card['maximum_queries'] == original['policy_queries'] == 120
    condition = dict(ts['mobile_condition'], method=original['mobile_condition']['method'], reset=card['reset'],
                     seed=card['reset'], collection_episode=card['id'])
    frozen = dict(original['frozen_files'])
    del frozen[original['model_path']]
    frozen[ts['model_path']] = sc['scene']['sha256']
    fields = dict(collection_split='TRAIN', evaluation_split='TRAIN_RECAP_DIAGNOSTIC',
                  collection_contract='V94_NATURAL_R4_DIAGNOSTIC_EXPERIENCE', panel_entry_id=card['id'],
                  mobile_condition=condition, model_path=ts['model_path'], frozen_files=frozen,
                  task_instruction_id='HOLD-blue', language=ts['language'], multitask_geometry=ts['multitask_geometry'],
                  comparison_policy_seed=card['policy_seed'], comparison_place_layout='V94_TRAIN_ROLE_MEMBERSHIP_ONLY',
                  v94_critic_role=card['critic_role'], v94_behavior='R4_200_DIAGNOSTIC')
    item = dict(id=card['id'], instruction='HOLD-blue', role='STUDENT', arm=original['arm'],
                condition=condition, geometry=ts['multitask_geometry'], scene=sc['scene'])
    return fields, item


def validate_case(spec, registration, row, historical):
    fields, item = case_fields(historical, registration, row)
    assert all(spec[k] == value for k, value in fields.items())
    assert all(spec[k] == historical[k] for k in UNTOUCHED)
    assert pinned(spec['registered_panel']) == [item]
    assert spec['comparison_model'] == registration['comparison_model']
    assert spec['interface_comparison_link'] == 'L1' and spec.get('comparison_jaw_bridge') is None
    authority = pinned(spec['sim_only_project_authorization'])
    roster = pinned(registration['v94_roster'])
    assert authority['v94_actual_user_allocation'] == roster['grant']
    assert authority['v94_round_roster'] == registration['v94_roster']
    assert time.time() < spec['deadline_epoch'] <= authority['deadline_epoch'] <= DEADLINE
    assert spec['max_ticks'] == 35703 and spec['policy_queries'] == 120


def prepare(root, round_index):
    assert round_index in [1, 2]
    prep = root/'V93/REC_R4_PREP_01'
    roster_path = prep/'ROSTER.json'
    roster = read(roster_path)
    assert read(prep/'ACTUAL.json')['new_physics_ticks'] == 0
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    assert not out.exists()
    m = entry()
    old_reg = read(ORIGINAL/'COMPARISON.json')
    old_case = read(TEMPLATE_CASE)
    m.bind_native(old_case)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    selected = [c for c in roster['cards'] if c['round'] == round_index]
    weights_identity = read(Path(old_reg['comparison_model']['path'])/'CHECKPOINT.json')['checkpoint_sha256']
    schedule = [dict(id=c['id'], task='HOLD_BLUE', link='L1', policy_seed=c['policy_seed'],
                     instruction='HOLD-blue', checkpoint=weights_identity, max_ticks=35703, policy_queries=120,
                     wall_limit_s=old_case['wall_limit_s']) for c in selected]
    deadline = min(time.time()+ROUND_WALL, DEADLINE)
    assert deadline > time.time()+2400
    dirs(out)
    worker_root = out/'worker'
    dirs(worker_root)
    (worker_root/'ipc').mkdir()
    authority = dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'), deadline_epoch=deadline,
                     v94_actual_user_allocation=roster['grant'], v94_round_roster=ref(roster_path),
                     compatibility_only_original_native_ABI=True, actual_training_role='R4_DIAGNOSTIC_TRAIN_EXPERIENCE',
                     native_request_cap=12, native_tick_cap=428436, generation_cap=1440,
                     case_ids=[c['id'] for c in selected], split='TRAIN_RECAP_DIAGNOSTIC')
    af = out/'NATIVE_AUTHORITY_ABI_COMPAT.json'
    write(af, authority)
    scope_source = Path(old_case['source_root'])/m.MULTITASK_SCOPE
    reg = dict(plan=PLAN, v94_mode='NATURAL_R4_SEPARATE_DIAGNOSTIC', v94_roster=ref(roster_path), round=round_index,
               round_wall_hard_seconds=ROUND_WALL, schedule=schedule, zero_training=True, no_Teacher_takeover=True,
               v4_block='LONG_HOLD', v4_model_role='R4_DEV_0200', comparison_model=old_reg['comparison_model'],
               qualified_transport_spec=old_reg['qualified_transport_spec'], qualification_sha256=old_reg['qualification_sha256'],
               case_router_sha256=old_reg['case_router_sha256'], episode_sha256=old_reg['episode_sha256'],
               hold_request_sha256=old_reg['hold_request_sha256'],
               place_scope_sha256=__import__('hashlib').sha256(m.place_scope_source(scope_source.read_bytes()).encode()).hexdigest(),
               actual_launcher=ref(Path(__file__)))
    write(out/'COMPARISON.json', reg)
    changes = dict(campaign_root=str(out), mobile_group=str(out), deadline_epoch=deadline,
                   allocation_deadline_epoch=deadline, comparison_registration=ref(out/'COMPARISON.json'),
                   sim_only_project_authorization=ref(af), comparison_model=old_reg['comparison_model'])
    worker = dict(read(ORIGINAL/'worker/EXECUTION_SPEC.json'), **changes, registered_root=str(worker_root),
                  live_root=str(worker_root), ipc_root=str(worker_root/'ipc'), ROS_DOMAIN_ID=None,
                  max_walltime_s=ROUND_WALL, max_gpu_hours=4, new_complete_generations_budget=1440,
                  unified_requests_budget=1440, comparison_noise_cardinality=1440,
                  compilation_cache_dir=str(worker_root/'cache'))
    # Noise generation is a separate zero-network qualification after the roster is locked.
    worker['sample_noise'] = dict(path=str(out/'CUDA_NOISE.json'), sha256='PENDING_REAL_CUDA_NOISE')
    for key in ['tmp', 'logs', 'cache', 'data']:
        worker[key] = str(worker_root/key)
    site = read(ORIGINAL/'worker/SITE.json')
    site.update(allocation=dict(site['allocation'], campaign_root=str(out)), allocation_deadline_epoch=deadline,
                paths=dict(site['paths'], compilation_cache_dir=str(worker_root/'cache')))
    write(worker_root/'SITE.json', site)
    worker['site_binding'] = ref(worker_root/'SITE.json')
    worker['gpu_environment'] = dict(worker['gpu_environment'], TMPDIR=str(worker_root/'tmp'),
                                     XDG_CACHE_HOME=str(worker_root/'cache'))
    worker['native_environment'] = worker['gpu_environment']
    write(worker_root/'PROPOSED_SPEC.json', worker)
    parent = dict(read(ORIGINAL/'EXECUTION_SPEC.json'), **changes, registered_root=str(out),
                  cases=[str(out/c['id']/'EXECUTION_SPEC.json') for c in selected],
                  role='V94_R4_DIAGNOSTIC_EXPERIENCE', registry_scope='V94_R4_DIAGNOSTIC_EXPERIENCE',
                  new_physical_requests_budget=12, new_native_tick_budget=428436,
                  new_model_generations_budget=1440)
    for key in ['tmp', 'logs', 'cache', 'data']:
        parent[key] = str(out/key)
    write(out/'PROPOSED_PARENT.json', parent)
    # These are static candidate files. No register(), ACTIVE lease, model or sim.
    cases = []
    for row in schedule:
        folder = out/row['id']
        dirs(folder)
        fields, item = case_fields(old_case, reg, row)
        write(folder/'PANEL.json', [item])
        native_env = dict(old_case['native_environment'], TMPDIR=str(folder/'tmp'), XDG_CACHE_HOME=str(folder/'cache'),
                          ROS_LOG_DIR=str(folder/'logs/ros'))
        case = dict(old_case, **changes, registered_root=str(folder), interface_comparison_link='L1',
                    comparison_original_case=ref(TEMPLATE_CASE), registered_panel=ref(folder/'PANEL.json'),
                    native_environment=native_env, **fields)
        for key in ['tmp', 'logs', 'cache', 'data']:
            case[key] = str(folder/key)
        write(folder/'PROPOSED_SPEC.json', case)
        validate_case(case, reg, row, old_case)
        cases.append(dict(id=row['id'], candidate=ref(folder/'PROPOSED_SPEC.json'), field_guard_pass=True))
    write(out/'STATIC_ROLE_ACTUAL.json', dict(status='V94_R4_TRAIN_ROLE_FIELDS_STATIC_PASS_NOT_NATIVE_ENTRY_QUALIFIED',
          round=round_index, cases=cases, original_launcher=ref(LAUNCHER), launcher=ref(Path(__file__)),
          frozen_controls_unchanged=True, original_task_query_and_tick_cap_unchanged=True,
          no_Teacher_phase_or_takeover_hook=True, new_model_calls=0, optimizer_updates=0, physics_ticks=0,
          no_active_registration=True, full_native_interpreter_preflight_still_required=True))
    print(json.dumps(dict(status='STATIC_ROLE_12_PASS', round=round_index, cases=len(cases), native_starts=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--prepare', type=int, choices=[1, 2])
    a = p.parse_args()
    if a.prepare:
        prepare(a.root, a.prepare)
