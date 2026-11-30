"""Seal actual R4 round1 and the physical STOP; no retry of its nine unstarted cards."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read, ref, sha, write


def run(root):
    o = root/'V93/REC_R4_ROUND01_TECH02'
    closed = read(o/'ROUND_CLOSE.private.json')
    assert closed['started_cards'] == 3 and closed['unstarted_cards'] == 9 and closed['ticks'] == 65803
    for rel in ['control/LEASE.json', 'worker/control/LEASE.json']:
        assert read(o/rel)['status'] == 'CLOSED'
    state = subprocess.check_output(['systemctl', '--user', 'show', 'wm02-V94-R4-EXPERIENCE-R1-TECH02.service',
                                    '-p', 'MainPID', '-p', 'Result', '-p', 'ControlGroup'], text=True)
    assert 'MainPID=0' in state and 'ControlGroup=\n' in state
    calls = [json.loads(x) for x in (o/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    assert sum(x['kind'] == 'START' for x in calls) == sum(x['kind'] == 'COMPLETE' for x in calls) == 195
    worker = read(o/'worker/RESULT.private.json')
    assert worker['exit_code'] == 0 and worker['completed_generations'] == worker['attempted_generations'] == 195
    reg = read(o/'COMPARISON.json')
    cards = []
    for row in reg['schedule'][:3]:
        case = o/row['id']
        p = case/'RESULT.private.json'
        result = read(p)
        assert read(case/'control/LEASE.json')['status'] == 'CLOSED' and result['shutdown_clean']
        detail = result.get('detail') or {}
        score = detail.get('score')
        if score is not None:
            assert score['task_success'] and detail['task_success'] and not result['unsafe']
            assert score['base_directional_motion_m'] >= .08 and score['maximum_lift_m'] >= .02
            assert score['longest_grasp_lift_hold_s'] >= 1 and score['missing_native_intervals'] == score['unsafe_states'] == 0
            assert not score['wrong_object_grasp_ever'] and not score['wrong_object_contact_ever']
        else:
            assert result['unsafe'] and not result['completed']
            assert result['physics_stops'] == [dict(kind='stop', reason='ILLEGAL_CONTACT', steps=16647)]
        cards.append(dict(id=row['id'], result=ref(p), spec=ref(case/'EXECUTION_SPEC.json'),
                          native_ticks=result['actual_native_integrations'], model_requests=result['model_generations'],
                          completed=result['completed'], unsafe=result['unsafe'], technical_failure=result['technical_failure'],
                          outcome='FAILURE_PHYSICAL_ILLEGAL_CONTACT' if result['unsafe'] else 'SUCCESS', score=score,
                          shutdown_clean=True, original_R4_diagnostic_behavior=True, new_SLA_autonomous_claim=False,
                          real_command_atoms=result['metrics']['task_atoms'],
                          task_privileged_truth_in_model_input=False,
                          controller_selected_reference=result['metrics']['controller_selected_policy_identity']))
    unsafe = o/reg['schedule'][2]['id']
    physics = unsafe/'native-01/physics.jsonl'
    stops, illegal, last_sample = [], [], None
    with physics.open() as f:
        for line in f:
            d = json.loads(line)
            if d.get('kind') == 'stop':
                stops.append(d)
            if d.get('kind') == 'sample':
                last_sample = d
                if d.get('illegal_contact'):
                    illegal.append(d)
    assert len(stops) == len(illegal) == 1 and illegal[0]['step'] == last_sample['step'] == 16647
    bad_contact, = [c for c in illegal[0]['contacts'] if {c['geom1'], c['geom2']} == {73, 79}]
    audit = read(unsafe/'RESULT.private.json')['trace_audit']
    assert audit['STOP_observed'] and audit['integrations_after_first_STOP'] == 0
    query = unsafe/'native-01/g7-queries/0043/QUERY_ACTUAL.private.json'
    q = read(query)
    assert q['confirmed_atoms'] == 7 and q['native_start_step'] == 16453 and not q['full_P10']
    assert q['terminal_native_step'] == 16646 and q['partial_native_ticks'] == 18
    failure = read(o/'FAILURE.json')
    assert 'NoneType' in failure['traceback'] and failure['partial_cards'] == 3
    phases = [root/'V93'/x for x in ['REC_R4_ROUND01', 'REC_R4_ROUND01_TECH01', 'REC_R4_ROUND01_TECH02']]
    process_time = sum(read(p/'ROUND_CLOSE.private.json')['GPU_model_process_elapsed_seconds'] for p in phases)
    noise_time = read(phases[0]/'CUDA_NOISE.json')['measured_GPU_seconds']  # Same immutable bank reused, count once.
    assert all(not (root/f'V93/REC_R4_ROUND02{x}').exists() for x in ['', '_TECH01', '_TECH02'])
    out = root/'V95'
    out.mkdir(mode=0o700, exist_ok=True)
    value = dict(status='R4_R1_CLOSED_AFTER_TWO_SUCCESSES_AND_ONE_PHYSICAL_CONTACT_STOP_REMAINDER_NOT_STARTED',
          epoch=time.time(), round_close=ref(o/'ROUND_CLOSE.private.json'), unit_state=state,
          started=3, success=2, physical_safety_failures=1, safe_task_failures=0, technical_native_results=0,
          unstarted=9, cards=cards, ticks=65803, base_requests=195, components_START=195, components_COMPLETE=195,
          component_ledger=ref(o/'COMPONENT_CALLS.jsonl'), no_unknown_neural_components=True,
          all_leases_closed=True, original_R2_not_started=True, optimizer_updates=0,
          GPU_process_seconds_including_two_zero_card_attempts=process_time, noise_gpu_seconds_counted_once=noise_time,
          experience_GPU_seconds_conservative=process_time+noise_time,
          original_experience_remaining=dict(starts_global=21, ticks=856872-65803, base_requests=2880-195,
              components=8700-195, GPU_seconds=12*3600-process_time-noise_time),
          R1_nine_unstarted_not_extra_SE_authority=True,
          stop=dict(reason='ILLEGAL_CONTACT', tick=16647, integrations_after_first_STOP=0,
              physics=ref(physics), exact_record=stops[0], contact=bad_contact,
              contact_names=dict(geom73_body='x5_link6', geom79='task_blue_cube_geom', geom79_body='task_blue_cube'),
              penetration_m=bad_contact['dist'], local_force_N=bad_contact['force'][:3],
              last_query=ref(query), last_query_confirmed_atoms=7, last_query_partial_reported_ticks=18,
              physics_final_tick_ahead_of_last_query_observer_by=1,
              final_unconfirmed_native_ticks=19, final_post_RGB_missing=True,
              no_partial_atom_or_final_RGB_fabricated=True,
              original_trace_STOP_evidence=audit['input_files_sha256']),
          supervisor_reporting_error=dict(reason='detail is None on physical STOP; .get raised after third result persisted',
              evidence=ref(o/'FAILURE.json'), does_not_reclassify_safety_as_technical=True,
              original_guard_stopped_before_reporting_error=True, no_unstarted_card_retried=True),
          value_adequacy=False, RECAP_Head_ready=False, SE_needs_independent_original_safety_and_two_qualification_cards=True,
          R4_success_not_F7_A_FAST_or_A_GATE=True, no_new_network_optimizer_or_physics_in_settlement=True)
    write(out/'R4_R1_SETTLEMENT_ACTUAL.json', value)
    print(json.dumps({k: value[k] for k in ['status', 'started', 'success', 'physical_safety_failures', 'unstarted', 'ticks', 'base_requests', 'experience_GPU_seconds_conservative']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
