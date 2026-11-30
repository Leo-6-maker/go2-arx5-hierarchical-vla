"""Read the two closed F7-B qualifications; never launch or reconstruct a model."""
import argparse
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read, ref, sha, write
from v93_upper_transition import transition
from v94_recap_reward import mc_return


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def run(root):
    stage = root/'V95/SE_QUALIFICATION_01'
    closed = read(stage/'STAGE_CLOSE_ACTUAL.json')
    assert closed['reason'] == 'PHYSICAL_STOP_OR_TECHNICAL_FAILURE_REMAINDER_BLOCKED'
    assert closed['unknown_native_results'] == 0 and len(closed['results']) == 2
    assert closed['known_native_ticks'] == 44797
    assert closed['component_counts'] == dict(START=402, COMPLETE=402)
    assert closed['remaining10_not_started'] and closed['worker_exit'] == 0
    for lease in stage.rglob('LEASE.json'):
        assert read(lease)['status'] == 'CLOSED'
    assert len(list(stage.rglob('LEASE.json'))) == 4
    # CPU reader V1 stopped before writing any record on the old R4 role key.
    # Keep that empty attempt and its source; the actual F7-B role has its own key.
    out = root/'V95/SE_REAL_REPLAY_02'
    assert not out.exists(); out.mkdir(mode=0o700)
    records, episodes, value_rows, tails = [], [], [], []
    for card in closed['results']:
        result_path = Path(card['result']['path'])
        assert sha(result_path) == card['result']['sha256']
        case = result_path.parent; native = case/'native-01'
        result = read(result_path); spec = read(case/'EXECUTION_SPEC.json')
        assert sha(case/'EXECUTION_SPEC.json') == card['spec']['sha256']
        assert spec['collection_split'] == 'TRAIN' and result['shutdown_clean']
        assert not result['technical_failure'] and result['optimizer_updates'] == 0
        audit = result['trace_audit']
        assert audit['status'] == 'RECORDED_TRACE_CHECKS_PASS'
        assert not audit['errors'] and not audit['missing'] and audit['writer']['dropped'] == 0
        assert audit['applied_mixed_versions'] == audit['unmatched_apply_versions'] == 0
        outcome = 'FAILURE' if result['unsafe'] else 'SUCCESS'
        terminal = result['actual_native_integrations']
        if outcome == 'FAILURE':
            assert result['physics_stops'] == [dict(kind='stop', reason='ILLEGAL_CONTACT', steps=terminal)]
            assert audit['integrations_after_first_STOP'] == 0
        else:
            assert result['detail']['task_success'] and result['detail']['terminal_reason'] == 'TASK_SUCCESS'
        samples = rows(native/'MOBILE_SAMPLES.private.jsonl')
        by_step = {x['native_start_step']: x for x in samples}; assert len(by_step) == len(samples)
        commands = rows(native/'COMMANDS.private.jsonl')
        acknowledged = {x['wire_sha256'] for x in commands if x.get('phase') == 'installed'
                        and any(e.get('kind') == 'installed' for e in x.get('evidence', []))}
        queries = sorted((native/'g7-queries').iterdir(), key=lambda p: int(p.name))
        assert len(queries) == card['model_requests']
        observations = []
        for query in queries:
            meta = read(query/'INPUT_META.private.json'); request = read(query/'MODEL_REQUEST.private.json')
            path = Path(meta['input']['path'])
            assert path == query/'INPUT.npz' and sha(path) == meta['input']['sha256']
            assert request['input'] == meta['input'] and request['native_step'] == meta['native_step']
            assert meta['teacher_or_object_truth_in_model_input'] is False
            assert meta['previous_reference_basis'] == 'CONFIRMED_COMPLETE_NATIVE_ATOM_COMMAND_NOT_MEASURED_APERTURE'
            with np.load(path, allow_pickle=False) as f:
                state = f['state_eef10'].copy(); previous = float(f['previous_width_m'])
            assert previous == meta['previous_reference']['width_m']
            obs = dict(native_step=meta['native_step'], state_eef10=state.tolist(),
                       previous_actual_command_width_m=previous, task='HOLD-blue',
                       RGB=dict(source='REAL_NATIVE_256_UINT8_INPUT_ARCHIVE', input=meta['input'],
                                body_SHA256=meta['array_sha256']['body_rgb'], wrist_SHA256=meta['array_sha256']['wrist_rgb']),
                       input_meta=ref(query/'INPUT_META.private.json'), model_request=ref(query/'MODEL_REQUEST.private.json'),
                       behavior_noise_id=request['noise_id'])
            observations.append(obs)
            value_rows.append(dict(episode=card['id'], observation=obs, split='TRAIN', critic_role=spec['v95_critic_role'],
                                   behavior='F7_B250_DIAGNOSTIC', known_outcome=outcome,
                                   MC_return=mc_return(obs['native_step'], terminal, outcome),
                                   Actor_label_eligible=False, advantage_indicator=None))
        count = 0
        for index in range(len(queries)-1):
            pre, post = observations[index:index+2]
            query = read(queries[index]/'QUERY_ACTUAL.private.json')
            assert query['full_H40_compiled'] and query['full_P10'] and query['confirmed_atoms'] == 10
            assert pre['native_step'] == query['native_start_step'] and post['native_step'] == query['terminal_native_step']
            atoms = []
            for step in range(pre['native_step'], post['native_step'], 25):
                atom = dict(by_step[step]); assert atom['ticks'] == 25 and atom['safety_valid']
                atom['actual_installed_ACK'] = atom['installed_reference_sha256'] in acknowledged
                assert atom['actual_installed_ACK']; atoms.append(atom)
            assert len(atoms) == 10 and abs(.044*atoms[-1]['installed_EEF10'][9]-post['previous_actual_command_width_m']) < 1e-10
            value = transition(pre, post, atoms, outcome='COMPLETE', episode=card['id'],
                               lease='REAL_CLOSED_TRAIN_SAFE_EXPLORATION', base_identity='CONTROL250_PLUS_F7_B250',
                               noise=pre['behavior_noise_id'])
            value.update(Teacher_not_autonomous_success=False, physical_teacher_replay_eligible=False,
                         behavior='F7_B250_DIAGNOSTIC', split='TRAIN', critic_role=spec['v95_critic_role'],
                         source_scene_SHA256=spec['frozen_files'][spec['model_path']],
                         original_task='NATURAL_MOBILE_BLUE_HOLD', outcome_terminal_tick=terminal,
                         episode_outcome=outcome, MC_return_at_pre=mc_return(pre['native_step'], terminal, outcome),
                         main_actor_target_eligible=False, main_actor_ineligible_reason='CONSUMED_CONTROL_NONJAW_AND_JAW_INVERSE_NOT_YET_VERIFIED',
                         neural_feature_cache_available=False, privileged_object_truth_or_Teacher_phase_in_actor=False,
                         real_command_and_sample_sources=[ref(native/'COMMANDS.private.jsonl'), ref(native/'MOBILE_SAMPLES.private.jsonl')])
            records.append(value); count += 1
        last = observations[-1]['native_step']
        tail = sorted([x for x in samples if last <= x['native_start_step'] < terminal], key=lambda x: x['native_start_step'])
        cursor = last
        for atom in tail:
            assert atom['native_start_step'] == cursor and atom['native_end_step'] <= terminal
            assert atom['installed_reference_sha256'] in acknowledged and atom['safety_valid']
            cursor = atom['native_end_step']
        last_query = read(queries[-1]/'QUERY_ACTUAL.private.json')
        assert len(tail) == last_query['confirmed_atoms']
        assert cursor <= last_query['terminal_native_step'] <= terminal
        if outcome == 'SUCCESS':
            assert cursor == terminal and len(tail) == 10
        else:
            assert terminal-cursor == 16 and last_query['unconfirmed_native_ticks'] == 15
            assert terminal-last_query['terminal_native_step'] == 1
        tails.append(dict(episode=card['id'], last_real_observation_tick=last, confirmed_atoms=tail,
                          confirmed_through_tick=cursor, physics_terminal_tick=terminal,
                          unconfirmed_physics_ticks=terminal-cursor,
                          query_observer_partial_ticks=last_query['unconfirmed_native_ticks'],
                          physics_minus_query_observer_ticks=terminal-last_query['terminal_native_step'],
                          terminal_next_RGB_missing=True, post_observation=None, not_a_COMPLETE_transition=True,
                          no_rejected_or_unknown_ticks_become_Actor_label=True))
        episodes.append(dict(id=card['id'], closed=True, behavior='F7_B250_DIAGNOSTIC', natural=True, Teacher_takeover=False,
                             split='TRAIN', critic_role=spec['v95_critic_role'],
                             scene_SHA256=spec['frozen_files'][spec['model_path']], outcome=outcome,
                             terminal_and_consumption_verified=True, complete_real_transitions=count,
                             real_value_observations=len(observations), native_ticks=terminal,
                             known_consumed_tail_atoms=len(tail), unconfirmed_final_ticks=terminal-cursor,
                             original_result=card['result'], old_A_FAST_A_GATE_not_promoted=True))
    assert [e['complete_real_transitions'] for e in episodes] == [83, 49]
    for name, data in [('TRANSITIONS.jsonl', records), ('VALUE_OBSERVATIONS.jsonl', value_rows)]:
        with (out/name).open('x') as stream:
            for row in data: stream.write(json.dumps(row)+'\n')
    write(out/'EPISODES.json', episodes); write(out/'TAILS.json', tails)
    old = read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    # Full-episode return support and jaw-policy action compatibility are separate gates.
    actual = dict(status='F7B_SE_FIRST_TWO_CLOSED_ONE_TRAIN_SUCCESS_ONE_PHYSICAL_STOP_REMAINDER_BLOCKED',
                  stage_close=ref(stage/'STAGE_CLOSE_ACTUAL.json'), episodes=episodes,
                  TRANSITIONS=ref(out/'TRANSITIONS.jsonl'), VALUE_OBSERVATIONS=ref(out/'VALUE_OBSERVATIONS.jsonl'),
                  EPISODES=ref(out/'EPISODES.json'), TAILS=ref(out/'TAILS.json'),
                  SE_starts=2, SE_success=1, SE_physical_safety_failures=1, SE_safe_task_failures=0,
                  SE_ticks=44797, SE_combo_requests=134, SE_components=dict(START=402, COMPLETE=402),
                  SE_GPU_seconds_conservative=closed['model_process_seconds']+closed['prior_noise_GPU_seconds'],
                  SE_complete_transitions=len(records), SE_value_observations=len(value_rows),
                  unconfirmed_final_physics_ticks=16, zero_integration_after_STOP=True,
                  combined_experience_starts=old['started']+2, combined_experience_ticks=old['ticks']+44797,
                  combined_experience_base_requests=old['base_requests']+134,
                  combined_experience_components=old['base_requests']+402,
                  combined_experience_GPU_seconds_conservative=old['experience_GPU_seconds_conservative']+closed['model_process_seconds']+closed['prior_noise_GPU_seconds'],
                  combined_natural_TRAIN_success=3, combined_natural_TRAIN_failure=2, combined_HELDOUT=0,
                  value_data_adequacy=False, value_updates=0, REC_HEAD_updates=0,
                  actual_jaw_Actor_labels_admitted=0, SE_remaining10_not_started=True,
                  no_automatic_physical_successor=True, original_R4_nine_not_restarted=True,
                  no_A_FAST_A_GATE_promotion=True, no_new_model_calls=0, no_new_physics_ticks=0,
                  source=ref(Path(__file__)))
    write(out/'ACTUAL.json', actual)
    print(json.dumps({k:actual[k] for k in ['SE_starts','SE_success','SE_physical_safety_failures','SE_ticks',
                                          'SE_complete_transitions','SE_value_observations','combined_experience_ticks',
                                          'combined_experience_components','combined_experience_GPU_seconds_conservative']}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
