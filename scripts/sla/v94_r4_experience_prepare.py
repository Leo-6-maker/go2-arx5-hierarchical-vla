"""Audit immutable R4 native dependencies and lock a separate TRAIN experience roster."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

PLAN = 'a816f0a36885347155cc8283438271321ba737e9'
LAUNCHER = Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v61-corrected-retention-20261126-01/HOLD-OVERLAY-02/scripts/sla/m38_a_native_v1.py')
WORK = Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01')
R4 = 'e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def ref(p):
    return dict(path=str(p), sha256=sha(p))


def write(p, v):
    raw = (json.dumps(v, indent=2)+'\n').encode()
    with p.open('xb') as f:
        f.write(raw)


def run(root):
    assert os.getuid() == 2009
    out = root/'V93/REC_R4_PREP_01'
    assert not out.exists()
    grant_path = root/'V94_USER_BUNDLED_ALLOCATION_ACTUAL.json'
    if not grant_path.exists():
        grant_path = root/'V93/V94_USER_BUNDLED_ALLOCATION_ACTUAL.json'
    grant = read(grant_path)
    assert grant['actual_grant'] and grant['approved_plan_SHA'] == PLAN
    assert grant['experience']['starts_total'] == 24 and grant['experience']['optimizer_during_collection'] == 0
    original = WORK/'HOLD-R4_DEV_0200'
    reg = read(original/'COMPARISON.json')
    case = original/'V61_R4_DEV_0200_N03_201/EXECUTION_SPEC.json'
    spec = read(case)
    assert sha(LAUNCHER) == reg['launcher_sha256'] == '904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
    assert reg['comparison_model']['sha256'] == R4
    manifest = Path(reg['comparison_model']['path'])/'CHECKPOINT.json'
    assert sha(manifest) == R4
    frozen = dict(spec['frozen_files'])
    for p, digest in [(spec['terminal_step_library'], spec['terminal_step_sha256']),
                      (spec['terminal_planner_path'], spec['terminal_planner_sha256'])]:
        frozen[p] = digest
    verified = []
    for name, expected in frozen.items():
        p = Path(name)
        assert p.is_file() and sha(p) == expected, name
        verified.append(dict(path=name, sha256=expected, bytes=p.stat().st_size))
    certificates = {}
    for key in ['qualified_transport_spec', 'confirmation_qualification', 'r4_audit', 'r4_replay']:
        r = reg[key]
        p = Path(r['path'])
        assert sha(p) == r['sha256']
        certificates[key] = r
    checks = []
    for key in ['scripts/sla/core_hopper_native_scope.py', 'scripts/sla/hybrid_ipc_worker_v3.py',
                'src/go2arx5_vla/world_model/mfree_unattended_runtime_v1.py',
                'src/go2arx5_vla/world_model/multitask_scope_v6.py']:
        p = Path(spec['source_root'])/key
        assert sha(p) == spec['source_files'][key]
        checks.append(ref(p))
    previous = []
    for c in reg['schedule']:
        p = original/c['id']
        old = read(p/'EXECUTION_SPEC.json')
        result = read(p/'RESULT.private.json')
        assert old['evaluation_split'] == 'DEV'
        assert read(p/'control/LEASE.json')['status'] == 'CLOSED'
        assert not result['unsafe'] and not result['technical_failure']
        previous.append(dict(id=c['id'], result=ref(p/'RESULT.private.json'), split='DEV',
                             success=bool(result['detail']['task_success']), training_eligible=False))
    inventory = read(root/'V93/D0_INVENTORY_02/ACTUAL.json')
    # Fixed selection uses task/family/TRAIN identity and scene SHA, never student outcomes.
    eligible = [x for x in inventory['rows'] if x['task'] == 'HOLD-blue' and x['in_current_Control20']
                and x['split'] == 'TRAIN' and x['original_training_eligible']]
    eligible.sort(key=lambda x: x['episode'])
    families = {f: [x for x in eligible if x['family'] == f] for f in ['F1', 'F2']}
    chosen = families['F1'][:2]+families['F2'][:3]
    assert len(chosen) == 5 and len({x['source_scene_hash'] for x in chosen}) == 5
    scenes = []
    for i, ep in enumerate(chosen):
        parent = Path(ep['original_case'])
        sp = parent/'EXECUTION_SPEC.json'
        rp = parent/'RESULT.private.json'
        assert sha(sp) == ep['case_spec_SHA256'] and sha(rp) == ep['case_result_SHA256']
        ts, result = read(sp), read(rp)
        assert ts['collection_split'] == 'TRAIN' and read(parent/'control/LEASE.json')['status'] == 'CLOSED'
        assert result.get('shutdown_clean') and result['detail']['score']['task_success']
        scene = Path(ts['model_path'])
        assert sha(scene) == ep['source_scene_hash'] == ts['frozen_files'][str(scene)]
        assert ts['mobile_condition']['mode'] == 'M_FREE' and ts['mobile_condition']['family'] == ep['family']
        assert ts['policy_from_world'] == spec['policy_from_world']
        scenes.append(dict(scene_index=i, critic_role='HELDOUT' if i == 4 else 'TRAIN',
                           episode_source=ep['episode'], family=ep['family'], teacher_spec=ref(sp), teacher_result=ref(rp),
                           scene=ref(scene), geometry=ts['multitask_geometry'], reset=ts['mobile_condition']['reset'],
                           source_reference_episode=ep['source_reference_episode']))
    assert {s['family'] for s in scenes[:4]} == {'F1', 'F2'}
    # Round1:12 TRAIN. Round2:6 whole-scene critic heldout then6 additional TRAIN.
    slots = [[0, 1, 2, 3]*3, [4]*6+[0, 1, 2, 3, 0, 2]]
    cards = []
    for round_index, indices in enumerate(slots, 1):
        for number, scene_index in enumerate(indices, 1):
            global_index = len(cards)
            sc = scenes[scene_index]
            cards.append(dict(id=f'V94_R4_DIAG_R{round_index}_{number:02d}', round=round_index,
                              within_round_order=number, scene_index=scene_index, critic_role=sc['critic_role'],
                              family=sc['family'], task='HOLD-blue', reset=sc['reset'],
                              policy_seed=531940000+global_index*1000, maximum_queries=120, max_ticks=35703,
                              natural=True, Teacher_takeover=False, behavior='R4_200_DIAGNOSTIC',
                              new_SLA_autonomous_claim=False, native_authorized_by_this_CPU_artifact=False))
    assert len(cards) == 24 and sum(x['max_ticks'] for x in cards) == 856872
    out.mkdir(mode=0o700)
    roster = dict(plan=PLAN, grant=ref(grant_path), fixed_behavior=dict(checkpoint_SHA256=R4, native_registration=ref(original/'COMPARISON.json')),
                  selection='FIRST_TWO_F1_AND_FIRST_THREE_F2_SORTED_ORIGINAL_CONTROL20_TRAIN_EPISODE_IDS_NO_STUDENT_OUTCOMES',
                  mode='NATURAL_R4_SEPARATE_DIAGNOSTIC', no_optimization_during_collection=True,
                  scenes=scenes, cards=cards, total_starts_max=24, per_round_starts_max=12,
                  total_ticks_max=856872, per_round_ticks_max=428436, base_requests_max=2880,
                  component_calls_max=8700, Core_GPUh_max=12, old_DEV_never_train=True,
                  proposed_prefix_cache='AFTER_R4_RELEASE_USE_QUALIFIED_FROZEN_CONTROL250_DEPLOYABLE_INPUTS_CHARGED_TO_EXPERIENCE',
                  no_silent_RECAP_head_motion_parent_change=True, no_live_authority_or_lease_yet=True)
    write(out/'ROSTER.json', roster)
    actual = dict(status='R4_FROZEN_DEPENDENCIES_AND_SEPARATE_TRAIN_ROSTER_CPU_VERIFIED_NATIVE_ENTRY_STILL_REQUIRED',
                  epoch=time.time(), plan=PLAN, frozen_members=verified, original_source_checks=checks,
                  original_qualified_certificates=certificates, historical_DEV_results=previous,
                  old_native_qualification_not_reused_as_new_allocation=True,
                  current_role_grant=ref(grant_path), roster=ref(out/'ROSTER.json'),
                  required_before_live=['EXACT_NEW_TRAIN_ROLE_ENTRY_CPU_VALIDATION', 'VALID_CURRENT_RESOURCE_OWNER_AND_NEW_EXCLUSIVE_NATIVE_LEASE',
                                        'ORIGINAL_STOP_AND_TASK_NATIVE_PROTECTIONS', 'CONCRETE_FINITE_ROUND_CONSUMPTION_LIMITS'],
                  original_direct_selected_reference_still_unknown=True, A_GATE_not_passed=True,
                  no_new_model_calls=0, no_new_optimizer_updates=0, new_physics_ticks=0,
                  preserved_original_physical_contract=True, source_SHA256=sha(Path(__file__)))
    write(out/'ACTUAL.json', actual)
    print(json.dumps(dict(status=actual['status'], frozen_members=len(verified), scenes=len(scenes), prelocked_cards=len(cards),
                          old_DEV_success=sum(x['success'] for x in previous), old_DEV_total=len(previous), new_ticks=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
