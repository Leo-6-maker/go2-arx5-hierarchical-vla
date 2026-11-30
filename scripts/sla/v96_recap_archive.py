"""Seal closed V96 real observations/consumption/features, without fitting a value."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read, ref, sha, write
from v93_upper_transition import transition
from v94_recap_reward import mc_return


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def run(root):
    stage = root/'V96/ENTRY_02'; closed = read(stage/'STAGE_CLOSE_ACTUAL.json')
    assert closed['unknown_native_results'] == 0 and closed['worker_exit'] == 0
    leases = list(stage.rglob('LEASE.json'))
    assert all(read(p)['status'] == 'CLOSED' for p in leases)
    calls = lines(stage/'COMPONENT_CALLS.jsonl')
    counts = {k:sum(x['kind'] == k for x in calls) for k in ['START','COMPLETE']}
    assert counts == closed['component_counts'] and counts['START'] == counts['COMPLETE']
    feature_map = {}
    for p in sorted((stage/'NEURAL_INTERMEDIATES').glob('*.json')):
        d = read(p); f = p.with_suffix('.npz'); assert sha(f) == d['file_SHA256']
        assert d['additional_model_calls'] == d['optimizer_updates'] == 0
        key = d['actual_native_noise_id']; assert key not in feature_map
        feature_map[key] = (f, p, d)
    assert len(feature_map)*3 == counts['COMPLETE']
    out = root/'V96/RECAP_REAL_ARCHIVE_01'; assert not out.exists(); out.mkdir(mode=0o700)
    episodes = []; values = []; transitions = []; tails = []; features_verified = 0
    for card in closed['results']:
        assert not card['technical_failure'] and card['shutdown_clean']
        result_path = Path(card['result']['path']); case = result_path.parent; spec_path = case/'EXECUTION_SPEC.json'
        assert sha(result_path) == card['result']['sha256'] and sha(spec_path) == card['spec']['sha256']
        spec = read(spec_path); result = read(result_path); native = case/'native-01'
        assert spec['collection_split'] == 'TRAIN' and spec['mobile_condition']['mode'] == 'M_FREE'
        assert result['trace_audit']['status'] == 'RECORDED_TRACE_CHECKS_PASS'
        assert not result['trace_audit']['errors'] and not result['trace_audit']['missing']
        success = bool((result.get('detail') or {}).get('task_success', False)); terminal = result['actual_native_integrations']
        unsafe = bool(result['unsafe'])
        if unsafe:
            assert result['trace_audit']['STOP_observed'] and result['trace_audit']['integrations_after_first_STOP'] == 0
            assert result['physics_stops'] and result['physics_stops'][0]['steps'] == terminal
            outcome = 'FAILURE'
        else:
            assert card['known_safe_task_terminal']; outcome = 'SUCCESS' if success else 'FAILURE'
        samples = lines(native/'MOBILE_SAMPLES.private.jsonl'); by_start = {x['native_start_step']:x for x in samples}
        commands = lines(native/'COMMANDS.private.jsonl')
        acknowledged = {x['wire_sha256'] for x in commands if x.get('phase') == 'installed'
                        and any(y.get('kind') == 'installed' for y in x.get('evidence',[]))}
        queries = sorted((native/'g7-queries').iterdir(), key=lambda p:int(p.name))
        observations = []
        for q in queries:
            meta = read(q/'INPUT_META.private.json'); request = read(q/'MODEL_REQUEST.private.json')
            assert sha(q/'INPUT.npz') == meta['input']['sha256'] and request['input'] == meta['input']
            assert not meta['teacher_or_object_truth_in_model_input']
            assert meta['previous_reference_basis'] == 'CONFIRMED_COMPLETE_NATIVE_ATOM_COMMAND_NOT_MEASURED_APERTURE'
            fp, fm, archived = feature_map[request['noise_id']]
            with np.load(q/'INPUT.npz', allow_pickle=False) as f:
                state = f['state_eef10'].copy(); previous = float(f['previous_width_m'])
            assert previous == meta['previous_reference']['width_m']
            with np.load(fp, allow_pickle=False) as f, np.load(q/'model-response/ACTION.npz', allow_pickle=False) as a:
                assert np.array_equal(f['physical_F7B_H40'], a['physical_H40'])
                assert np.array_equal(f['normalized'], a['normalized'])
                assert np.array_equal(f['raw_Control_H40'][:,:9], a['physical_H40'][:,:9])
                assert float(f['previous_actual_width_m']) == previous
                assert f['prefix'].shape == (1,2048) and f['x'].shape == (1,2336)
                assert abs(float(f['x'][0,-1])-(previous-.022)/.020) <= 1e-6
            features_verified += 1
            obs = dict(native_step=meta['native_step'], state_eef10=state.tolist(),
                       previous_actual_command_width_m=previous, RGB_input=meta['input'],
                       input_meta=ref(q/'INPUT_META.private.json'), model_request=ref(q/'MODEL_REQUEST.private.json'),
                       behavior_noise_id=request['noise_id'], frozen_computed_features=ref(fp), feature_metadata=ref(fm),
                       no_GT_future_phase_or_Teacher_in_actor=True)
            observations.append(obs)
            values.append(dict(episode=card['id'], observation=obs, split='TRAIN', critic_role=card['critic_role'],
                               behavior='F7_B250_DIAGNOSTIC', known_outcome=outcome,
                               MC_return=mc_return(obs['native_step'], terminal, outcome),
                               Actor_label_eligible=False, advantage_indicator=None))
        before = len(transitions)
        for i in range(len(observations)-1):
            pre, post = observations[i:i+2]; q = read(queries[i]/'QUERY_ACTUAL.private.json')
            assert q['full_H40_compiled'] and q['full_P10'] and q['confirmed_atoms'] == 10
            assert pre['native_step'] == q['native_start_step'] and post['native_step'] == q['terminal_native_step']
            atoms = []
            for tick in range(pre['native_step'], post['native_step'],25):
                a = dict(by_start[tick]); assert a['ticks'] == 25 and a['safety_valid']
                a['actual_installed_ACK'] = a['installed_reference_sha256'] in acknowledged
                assert a['actual_installed_ACK']; atoms.append(a)
            assert len(atoms) == 10 and abs(.044*atoms[-1]['installed_EEF10'][9]-post['previous_actual_command_width_m']) < 1e-10
            t = transition(pre, post, atoms, outcome='COMPLETE', episode=card['id'], lease='CLOSED_V96_TRAIN_DIAGNOSTIC',
                           base_identity='CONTROL250_PLUS_F7_B250', noise=pre['behavior_noise_id'])
            t.update(Teacher_not_autonomous_success=False, physical_teacher_replay_eligible=False,
                     behavior='F7_B250_DIAGNOSTIC', split='TRAIN', critic_role=card['critic_role'],
                     source_scene_SHA256=card['scene_SHA256'], episode_outcome=outcome,
                     MC_return_at_pre=mc_return(pre['native_step'], terminal, outcome),
                     main_actor_target_eligible=False, advantage_indicator=None,
                     main_actor_ineligible_reason='ORIGINAL_COMPILER_FULL_ACTION_COMPATIBILITY_AND_VALUE_GATE_REQUIRED',
                     neural_feature_cache_available=True, terminal_post_not_fabricated=True)
            transitions.append(t)
        last = observations[-1]['native_step']
        tail = sorted((x for x in samples if last <= x['native_start_step'] < terminal), key=lambda x:x['native_start_step'])
        cursor = last
        for a in tail:
            assert a['native_start_step'] == cursor and a['native_end_step'] <= terminal and a['safety_valid']
            assert a['installed_reference_sha256'] in acknowledged; cursor = a['native_end_step']
        q = read(queries[-1]/'QUERY_ACTUAL.private.json')
        assert len(tail) == q['confirmed_atoms'] and cursor <= q['terminal_native_step'] <= terminal
        tails.append(dict(episode=card['id'], last_actual_RGB_tick=last, confirmed_tail_atoms=len(tail),
                          confirmed_through_tick=cursor, physics_terminal_tick=terminal, unconfirmed_ticks=terminal-cursor,
                          terminal_next_RGB_missing=True, post_observation=None, not_a_COMPLETE_transition=True,
                          no_illegal_or_unconfirmed_tail_actor_label=True))
        episodes.append(dict(id=card['id'], closed=True, natural=True, Teacher_takeover=False, split='TRAIN',
                             behavior='F7_B250_DIAGNOSTIC', critic_role=card['critic_role'], scene_SHA256=card['scene_SHA256'],
                             outcome=outcome, unsafe=unsafe, terminal_and_consumption_verified=True,
                             complete_real_transitions=len(transitions)-before, real_value_observations=len(observations),
                             result=card['result'], spec=card['spec'], no_A_FAST_A_GATE_promotion=True))
    for name, rows in [('VALUE_OBSERVATIONS.jsonl',values), ('TRANSITIONS.jsonl',transitions)]:
        with (out/name).open('x') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')
    write(out/'EPISODES.json',episodes); write(out/'TAILS.json',tails)
    mixed = {role:Counter() for role in ['TRAIN','HELDOUT']}; own = {role:Counter() for role in ['TRAIN','HELDOUT']}
    mixed['TRAIN'].update(SUCCESS=3,FAILURE=2); own['TRAIN'].update(SUCCESS=1,FAILURE=1)
    for e in episodes:
        mixed[e['critic_role']][e['outcome']] += 1; own[e['critic_role']][e['outcome']] += 1
    classes = lambda c:c['TRAIN']['SUCCESS']>=6 and c['TRAIN']['FAILURE']>=6 and c['HELDOUT']['SUCCESS']>=2 and c['HELDOUT']['FAILURE']>=2
    old = read(root/'V95/SE_RECAP_READINESS_ACTUAL.json')
    actual = dict(schema='V96_REAL_RECAP_READER_CPU_ACTUAL_V1', source=ref(Path(__file__)), stage=ref(stage/'STAGE_CLOSE_ACTUAL.json'),
                  new_episodes=episodes, new_value_observations=len(values), new_complete_real_P10_transitions=len(transitions),
                  new_feature_archives_verified=features_verified, component_counts=counts,
                  old5_not_replayed_again=True, mixed_known_terminal_counts={k:dict(v) for k,v in mixed.items()},
                  own_F7B_known_terminal_counts_before_action_admission={k:dict(v) for k,v in own.items()},
                  mixed_value_class_counts_ready=classes(mixed), own_class_upper_bound_ready=classes(own),
                  full_compile_link_credit_screen_ready=False, actual_Actor_labels_admitted=0,
                  learned_value_ready=False, value_updates=0, REC_HEAD_updates=0,
                  combined_experience_starts=old['experience_starts']+len(episodes),
                  combined_experience_ticks=old['experience_ticks']+closed['known_native_ticks'],
                  combined_experience_components=old['experience_components']+counts['START'],
                  combined_experience_GPU_seconds=old['experience_GPU_seconds']+closed['previous_V96_technical_GPU_seconds']+closed['model_process_seconds'],
                  noise_already_counted_once=True, quarantine_not_released=True,
                  value_observations=ref(out/'VALUE_OBSERVATIONS.jsonl'), transitions=ref(out/'TRANSITIONS.jsonl'),
                  episodes=ref(out/'EPISODES.json'), tails=ref(out/'TAILS.json'),
                  model_calls=0, optimizer_updates=0, physics_ticks=0)
    write(out/'ACTUAL.json',actual)
    print(json.dumps({k:actual[k] for k in ['new_value_observations','new_complete_real_P10_transitions','new_feature_archives_verified',
                                         'mixed_known_terminal_counts','own_F7B_known_terminal_counts_before_action_admission',
                                         'combined_experience_starts','combined_experience_ticks','combined_experience_components']}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
