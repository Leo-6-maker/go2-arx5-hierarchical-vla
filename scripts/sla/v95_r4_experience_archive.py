"""Read real R4 query observations, full consumed atoms and STOP tails; never fabricate post RGB."""
import argparse
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read, ref, sha, write
from v93_upper_transition import transition
from v94_recap_reward import mc_return


def run(root):
    settled = read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    assert settled['started'] == 3 and settled['ticks'] == 65803
    out = root/'V95/R4_REAL_REPLAY_01'
    assert not out.exists();out.mkdir(mode=0o700)
    records, summaries = [], []
    for card in settled['cards']:
        result_path = Path(card['result']['path'])
        assert sha(result_path) == card['result']['sha256']
        case = result_path.parent;native = case/'native-01';result = read(result_path);spec = read(case/'EXECUTION_SPEC.json')
        assert read(case/'control/LEASE.json')['status'] == 'CLOSED' and spec['collection_split'] == 'TRAIN'
        samples = [json.loads(x) for x in (native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
        by = {x['native_start_step']: x for x in samples};assert len(by) == len(samples)
        commands = [json.loads(x) for x in (native/'COMMANDS.private.jsonl').read_text().splitlines()]
        acknowledged = {x['wire_sha256'] for x in commands if x.get('phase') == 'installed' and any(e.get('kind') == 'installed' for e in x.get('evidence', []))}
        queries = sorted((native/'g7-queries').iterdir(), key=lambda p: int(p.name))
        assert len(queries) == card['model_requests']
        observation = []
        for q in queries:
            meta = read(q/'INPUT_META.private.json');request = read(q/'MODEL_REQUEST.private.json')
            p = Path(meta['input']['path']);assert p == q/'INPUT.npz' and sha(p) == meta['input']['sha256']
            assert request['input'] == meta['input'] and request['native_step'] == meta['native_step']
            assert meta['teacher_or_object_truth_in_model_input'] is False
            assert meta['previous_reference_basis'] == 'CONFIRMED_COMPLETE_NATIVE_ATOM_COMMAND_NOT_MEASURED_APERTURE'
            with np.load(p, allow_pickle=False) as f:
                values = {k: f[k] for k in ['state_eef10', 'previous_width_m', 'query_native_s']}
            assert float(values['previous_width_m']) == meta['previous_reference']['width_m']
            observation.append(dict(native_step=meta['native_step'], state_eef10=values['state_eef10'].tolist(),
                 previous_actual_command_width_m=float(values['previous_width_m']), task='HOLD-blue',
                 RGB=dict(source='REAL_NATIVE_256_UINT8_INPUT_ARCHIVE', input=meta['input'],
                          body_SHA256=meta['array_sha256']['body_rgb'], wrist_SHA256=meta['array_sha256']['wrist_rgb']),
                 input_meta=ref(q/'INPUT_META.private.json'), model_request=ref(q/'MODEL_REQUEST.private.json'),
                 behavior_noise_id=request['noise_id']))
        n = 0
        for i in range(len(queries)-1):
            pre, post = observation[i:i+2]
            q = read(queries[i]/'QUERY_ACTUAL.private.json')
            assert q['full_H40_compiled'] and q['full_P10'] and q['confirmed_atoms'] == 10
            assert pre['native_step'] == q['native_start_step'] and post['native_step'] == q['terminal_native_step']
            assert post['native_step']-pre['native_step'] == 250
            atoms = []
            for step in range(pre['native_step'], post['native_step'], 25):
                atom = dict(by[step]);assert atom['ticks'] == 25 and atom['safety_valid']
                atom['actual_installed_ACK'] = atom['installed_reference_sha256'] in acknowledged
                assert atom['actual_installed_ACK']
                atoms.append(atom)
            assert abs(.044*atoms[-1]['installed_EEF10'][9]-post['previous_actual_command_width_m']) < 1e-10
            t = transition(pre, post, atoms, outcome='COMPLETE', episode=card['id'], lease='REAL_CLOSED_TRAIN_DIAGNOSTIC',
                           base_identity='R4_200_INDEPENDENT_DIAGNOSTIC', noise=pre['behavior_noise_id'])
            # Generic old Teacher replay defaults are explicitly replaced with real provenance.
            t.update(Teacher_not_autonomous_success=False, behavior='R4_200_DIAGNOSTIC', split='TRAIN',
                     critic_role=spec['v94_critic_role'], source_scene_SHA256=spec['frozen_files'][spec['model_path']],
                     original_task='NATURAL_MOBILE_BLUE_HOLD', own_policy_not_F7_or_Control=True,
                     real_command_and_sample_sources=[ref(native/'COMMANDS.private.jsonl'), ref(native/'MOBILE_SAMPLES.private.jsonl')],
                     outcome_terminal_tick=result['actual_native_integrations'],
                     episode_outcome='FAILURE' if result['unsafe'] else 'SUCCESS',
                     MC_return_at_pre=mc_return(pre['native_step'], result['actual_native_integrations'], 'FAILURE' if result['unsafe'] else 'SUCCESS'),
                     main_actor_target_eligible=False, main_actor_ineligible_reason='V95_CONTROL_NONJAW_ACTION_COMPATIBILITY_NOT_YET_MEASURED',
                     privileged_object_truth_or_Teacher_phase_in_actor=False)
            records.append(t);n += 1
        last = observation[-1]['native_step'];terminal = result['actual_native_integrations']
        tail = sorted([x for x in samples if last <= x['native_start_step'] < terminal], key=lambda x: x['native_start_step'])
        cursor = last
        for atom in tail:
            assert atom['native_start_step'] == cursor and atom['native_end_step'] <= terminal
            assert atom['installed_reference_sha256'] in acknowledged
            cursor = atom['native_end_step']
        last_query = read(queries[-1]/'QUERY_ACTUAL.private.json')
        assert len(tail) == last_query['confirmed_atoms']
        if not result['unsafe']:
            assert cursor == terminal and len(tail) == 10
        else:
            assert len(tail) == 7 and terminal-cursor == 19
        summaries.append(dict(id=card['id'], closed=True, behavior='R4_200_DIAGNOSTIC', natural=True, Teacher_takeover=False,
             split='TRAIN', critic_role=spec['v94_critic_role'], scene_SHA256=spec['frozen_files'][spec['model_path']],
             outcome='FAILURE' if result['unsafe'] else 'SUCCESS', outcome_reason='ILLEGAL_CONTACT' if result['unsafe'] else 'TASK_SUCCESS',
             terminal_and_consumption_verified=True, complete_real_transitions=n,
             first_real_observation_tick=observation[0]['native_step'], last_real_observation_tick=last,
             physics_terminal_tick=terminal, known_consumed_tail_atoms=len(tail), known_consumed_tail_ticks=cursor-last,
             unconfirmed_final_ticks=terminal-cursor, terminal_next_RGB_missing=True, terminal_RGB_fabricated=False,
             partial_STOP_never_a_COMPLETE_transition=True, original_result=card['result']))
    assert sum(x['complete_real_transitions'] for x in summaries) == 192
    path = out/'TRANSITIONS.jsonl'
    with path.open('x') as f:
        for t in records:f.write(json.dumps(t)+'\n')
    write(out/'EPISODES.json', summaries)
    value = dict(status='R4_REAL192_NONOVERLAPPING_P10_TRANSITIONS_THREE_KNOWN_TERMINALS_NO_FABRICATED_STOP_POST',
          episodes=summaries, complete_transitions=192, closed_episode_success=2, closed_episode_failure=1,
          heldout_episodes=0, transition_SHA256=sha(path), episode_SHA256=sha(out/'EPISODES.json'),
          actual_new_model_calls=0, actual_optimizer_updates=0, actual_physics_ticks=0,
          R4_diagnostic_not_F7_success=True, action_compatibility_not_yet_measured=True,
          policy_Actor_targets_admitted=0, value_training_adequacy=False, source_SHA256=sha(Path(__file__)))
    write(out/'ACTUAL.json', value)
    print(json.dumps(dict(complete_transitions=192, success=2, failure=1, heldout=0, policy_targets=0, new_network_calls=0)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    run(p.parse_args().root)
