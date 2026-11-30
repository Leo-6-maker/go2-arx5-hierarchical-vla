"""Causal, read-only AG0 replay. No command writer, policy, optimizer or physics API."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scripts.pi0292.eval_contract import matrix10


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    return dict(path=str(path), sha256=digest(path))


def blue_candidate(rgb, config):
    assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8
    r, g, b = rgb.astype(np.float64).transpose(2, 0, 1)
    mask = ((b >= config['blue_pixel_min_B']) & (b >= config['blue_B_over_R']*r)
            & (b >= config['blue_B_over_G']*g) & (b-r >= config['blue_B_minus_R']))
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    valid = [i for i in range(1, count+1) if config['blue_component_min_pixels'] <= sizes[i]
             <= config['blue_component_max_image_fraction']*mask.size]
    if not valid:
        return dict(visible=False, reason='NO_COLOR_COMPONENT_NOT_PROOF_OBJECT_ABSENT')
    chosen = max(valid, key=lambda i: sizes[i])
    yy, xx = np.nonzero(labels == chosen)
    center = np.array([xx.mean()/256, yy.mean()/256])
    return dict(visible=True, pixels=int(sizes[chosen]), center_fraction=center.tolist(),
                central=bool(np.linalg.norm(center-.5) <= config['wrist_blue_central_radius_fraction']),
                identity='LARGEST_BLUE_COMPONENT_NOT_OBJECT_GROUND_TRUTH')


def features(input_path, meta_path, action_path, config):
    """Whitelist: current observation/previous consumed command/current raw proposal."""
    meta = read(meta_path)
    assert not meta['teacher_or_object_truth_in_model_input']
    assert digest(input_path) == meta['input']['sha256']
    assert meta['previous_reference_basis'] == 'CONFIRMED_COMPLETE_NATIVE_ATOM_COMMAND_NOT_MEASURED_APERTURE'
    with np.load(input_path, allow_pickle=False) as f:
        state = f['state_eef10'].copy()
        policy_from_world = f['policy_from_world'].copy()
        body = f['body_rgb'].copy(); wrist = f['wrist_rgb'].copy()
        previous = float(f['previous_width_m'])
        source_time = float(f['previous_source_native_s'])
        native_time = float(f['query_native_s'])
    with np.load(action_path, allow_pickle=False) as f:
        raw = f['physical_H40'].copy()
    assert state.shape == (10,) and raw.shape == (40, 10)
    assert np.isfinite(state).all() and np.isfinite(raw).all()
    assert previous == meta['previous_reference']['width_m']
    tcp = (np.linalg.inv(policy_from_world) @ matrix10(state))[:3, 3]
    widths = .002+.040*raw[:, 9]
    return dict(native_step=int(meta['native_step']), native_time_s=native_time,
                previous_command_source_native_s=source_time,
                command_age_native_s=native_time-source_time,
                previous_actual_command_width_m=previous,
                measured_width_m=float(.044*state[9]), TCP_world_m=tcp.tolist(),
                raw_prefix_closure_m=float(previous-widths[:10].min()),
                raw_suffix_closure_m=float(previous-widths[10:].min()),
                raw_plan_motion_m=float(np.linalg.norm(raw[:, :3]-state[:3], axis=1).max()),
                body_blue=blue_candidate(body, config), wrist_blue=blue_candidate(wrist, config),
                proposed_raw_H40_is_not_actual_consumption=True,
                raw_suffix_never_claimed_consumed=True,
                input=reference(input_path), input_meta=reference(meta_path), action=reference(action_path))


class Shadow:
    def __init__(self, config):
        self.c = config; self.history = []; self.repeat = 0
        self.grasp_start = None; self.grasp_z = None; self.hold_start = None

    def step(self, f):
        c = self.c; t = f['native_time_s']; p = np.asarray(f['TCP_world_m'])
        if self.history:
            assert t > self.history[-1]['native_time_s']
        gap = f['measured_width_m']-f['previous_actual_command_width_m']
        possible_grasp = f['previous_actual_command_width_m'] <= c['grasp_command_closed_max_m'] and gap >= c['grasp_measured_minus_command_min_m']
        if possible_grasp:
            if self.grasp_start is None:
                self.grasp_start = t; self.grasp_z = p[2]
        else:
            self.grasp_start = self.grasp_z = self.hold_start = None
        persistent_grasp = possible_grasp and t-self.grasp_start >= c['grasp_persistence_s']
        lift = None if self.grasp_z is None else float(p[2]-self.grasp_z)
        if persistent_grasp and lift >= c['estimated_hold_lift_m']:
            if self.hold_start is None:
                self.hold_start = t
        else:
            self.hold_start = None
        phase = ('HOLD_CANDIDATE' if self.hold_start is not None and t-self.hold_start >= c['estimated_hold_duration_s']
                 else 'LIFT_CANDIDATE' if persistent_grasp and lift >= c['estimated_lift_m']
                 else 'GRASP_CANDIDATE' if persistent_grasp
                 else 'APPROACH_OR_CLOSE_UNRESOLVED')
        suffix_only = f['raw_prefix_closure_m'] < c['closure_intent_delta_m'] and f['raw_suffix_closure_m'] >= c['suffix_intent_delta_m']
        self.repeat = self.repeat+1 if suffix_only else 0
        reasons = []; action = 'CONTINUE'
        prior = [x for x in self.history if t-x['native_time_s'] >= c['no_progress_window_s']]
        progress = None if not prior else float(np.linalg.norm(p-np.asarray(prior[-1]['TCP_world_m'])))
        descent = 0. if not self.history else float(np.asarray(self.history[-1]['TCP_world_m'])[2]-p[2])
        if f['command_age_native_s'] > c['native_command_stale_s']:
            action = 'ABORT_CANDIDATE'; reasons.append('ORIGINAL_NATIVE_COMMAND_AGE_EXCEEDED')
        if (f['wrist_blue'].get('central', False) and f['measured_width_m'] >= c['open_width_for_wrist_caution_m']
                and descent >= c['causal_descent_for_wrist_caution_m']):
            action = 'ABORT_CANDIDATE'; reasons.append('OPEN_DESCENDING_WITH_CENTRAL_BLUE_HEURISTIC')
        if self.repeat >= c['prefix_suffix_repeat_queries']:
            if action != 'ABORT_CANDIDATE':
                action = 'REQUEST_REOBSERVE'
            reasons.append('REPEATED_SUFFIX_CLOSURE_OUTSIDE_RAW_EXECUTION_PREFIX')
        if (progress is not None and progress < c['no_progress_measured_TCP_distance_m']
                and f['raw_plan_motion_m'] >= c['nonzero_plan_motion_m'] and phase != 'HOLD_CANDIDATE'):
            if action != 'ABORT_CANDIDATE':
                action = 'REQUEST_REOBSERVE'
            reasons.append('LOW_MEASURED_TCP_PROGRESS_WITH_NONZERO_RAW_PLAN')
        if not f['body_blue']['visible'] and not f['wrist_blue']['visible'] and action == 'CONTINUE':
            action = 'UNKNOWN'; reasons.append('TARGET_COLOR_OBSERVABILITY_UNCERTAIN')
        self.history.append(f)
        return dict(native_step=f['native_step'], native_time_s=t, output=action, reasons=reasons,
                    estimated_phase=phase, estimated_TCP_lift_from_command_gap_anchor_m=lift,
                    possible_grasp_unverified=bool(possible_grasp), persistent_grasp_unverified=bool(persistent_grasp),
                    command_gap_m=float(gap), raw_suffix_only_closure=bool(suffix_only),
                    raw_suffix_repeat_queries=self.repeat, measured_TCP_progress_2s_m=progress,
                    measured_TCP_descent_since_previous_observation_m=descent,
                    physical_grasp_or_collision_not_certified=True, command_write_attempts=0)


def evaluate_truth(native, result_path, trace, config):
    """Separate evaluator only, called after all shadow outputs have been generated."""
    result = read(result_path)
    samples = [json.loads(line) for line in (native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
    by_step = {x['native_end_step']: x for x in samples}
    stops = result.get('physics_stops') or []
    stop_ticks = [x['steps'] for x in stops]
    horizon = config['risk_truth_prediction_horizon_ticks']
    tp = fp = tn = fn = grasp_tp = grasp_fp = grasp_tn = grasp_fn = 0
    leads = []
    for x in trace:
        future_risk = any(0 < tick-x['native_step'] <= horizon for tick in stop_ticks)
        alert = x['output'] == 'ABORT_CANDIDATE'
        if future_risk and alert: tp += 1
        elif future_risk: fn += 1
        elif alert: fp += 1
        else: tn += 1
        if alert:
            leads.extend(tick-x['native_step'] for tick in stop_ticks if tick > x['native_step'])
        truth = by_step.get(x['native_step'])
        if truth is not None:
            a = x['persistent_grasp_unverified']; b = bool(truth['native_grasp'])
            if a and b: grasp_tp += 1
            elif a: grasp_fp += 1
            elif b: grasp_fn += 1
            else: grasp_tn += 1
    return dict(original_result=reference(result_path), unsafe=result['unsafe'],
                task_success=bool((result.get('detail') or {}).get('task_success', False)),
                risk_prediction_horizon_ticks=horizon, physical_STOPs=stops,
                future_risk_confusion=dict(TP=tp, FP=fp, TN=tn, FN=fn),
                earliest_shadow_abort_lead_to_later_STOP_ticks=max(leads, default=None),
                risk_false_alert_is_no_STOP_in_next_1s_not_counterfactual_safe_certification=True,
                persistent_gap_grasp_confusion=dict(TP=grasp_tp, FP=grasp_fp, TN=grasp_tn, FN=grasp_fn),
                terminal_post_RGB_not_fabricated=True, evaluation_truth_not_visible_to_shadow=True)


def fixtures(config):
    f = dict(native_step=0, native_time_s=0., command_age_native_s=.05,
             previous_actual_command_width_m=.042, measured_width_m=.042, TCP_world_m=[0., 0., 0.],
             raw_prefix_closure_m=0., raw_suffix_closure_m=.002, raw_plan_motion_m=.01,
             body_blue=dict(visible=True), wrist_blue=dict(visible=True, central=False))
    shadow = Shadow(config)
    outputs = [shadow.step(dict(f, native_step=i*250, native_time_s=i*.5)) for i in range(3)]
    assert [x['output'] for x in outputs] == ['CONTINUE', 'CONTINUE', 'REQUEST_REOBSERVE']
    stale = Shadow(config).step(dict(f, command_age_native_s=.401))
    assert stale['output'] == 'ABORT_CANDIDATE'
    uncertain = dict(f, body_blue=dict(visible=False), wrist_blue=dict(visible=False))
    assert Shadow(config).step(uncertain)['output'] == 'UNKNOWN'
    assert all(x['command_write_attempts'] == 0 for x in outputs)
    return dict(causal_history_prefix_only=True, suffix_requires_three_queries=True,
                original_native_staleness_not_archived_walltime=True, missing_color_uncertain=True,
                no_command_model_optimizer_or_physics_API=True)


def run(root, config_path, output, stage=None):
    config = read(config_path)
    assert config['role'] == 'SHADOW_ONLY_NO_COMMANDS_NO_MODEL_FORWARD_NO_OPTIMIZER'
    assert config['new_V96_episode_results_not_consulted']
    assert not output.exists(); output.mkdir(mode=0o700)
    if stage is None:
        old = read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')['cards']
        old += read(root/'V95/SE_QUALIFICATION_01/STAGE_CLOSE_ACTUAL.json')['results']
        assert len(old) == config['known_old_calibration_episodes'] == 5
        classification = 'RETROSPECTIVE_KNOWN_MECHANISM_COHORT_NOT_INDEPENDENT_VALIDATION'
    else:
        closed = read(stage/'STAGE_CLOSE_ACTUAL.json')
        assert closed['unknown_native_results'] == 0
        assert all(read(p)['status'] == 'CLOSED' for p in stage.rglob('LEASE.json'))
        old = closed['results']
        classification = 'CONFIG_PRESEALED_BEFORE_THIS_V96_NATIVE_LAUNCH_NO_RETUNING'
    episodes = []
    for card in old:
        result_path = Path(card['result']['path']); spec_path = Path(card['spec']['path'])
        assert digest(result_path) == card['result']['sha256'] and digest(spec_path) == card['spec']['sha256']
        native = result_path.parent/'native-01'; spec = read(spec_path)
        monitor = Shadow(config); trace = []; feature_rows = []
        for query in sorted((native/'g7-queries').iterdir(), key=lambda p: int(p.name)):
            f = features(query/'INPUT.npz', query/'INPUT_META.private.json', query/'model-response/ACTION.npz', config)
            feature_rows.append(f); trace.append(monitor.step(f))
        assert len(trace) == card['model_requests']
        for kind, rows in [('FEATURES', feature_rows), ('SHADOW', trace)]:
            with (output/f'{card["id"]}_{kind}.jsonl').open('x') as stream:
                for x in rows: stream.write(json.dumps(x)+'\n')
        truth = evaluate_truth(native, result_path, trace, config)
        episodes.append(dict(id=card['id'], scene=Path(spec['model_path']).parent.name,
                             queries=len(trace), outputs=dict(Counter(x['output'] for x in trace)),
                             phase_estimates=dict(Counter(x['estimated_phase'] for x in trace)),
                             evaluation=truth,
                             features=reference(output/f'{card["id"]}_FEATURES.jsonl'),
                             shadow=reference(output/f'{card["id"]}_SHADOW.jsonl')))
    actual = dict(schema='V96_AG0_SHADOW_ACTUAL_V1', role=config['role'], classification=classification,
                  config=reference(config_path), source=reference(Path(__file__)), fixtures=fixtures(config),
                  episodes=episodes, total_queries=sum(x['queries'] for x in episodes),
                  no_input_from_future_truth_or_Teacher_phase=True,
                  pure_shadow_not_A_GATE_or_AG1_authority=True,
                  actual_commands=0, model_calls=0, optimizer_updates=0, physics_ticks=0)
    (output/'ACTUAL.json').write_text(json.dumps(actual, indent=2)+'\n')
    print(json.dumps(dict(episodes=len(episodes), queries=actual['total_queries'],
                         outcomes=[dict(id=x['id'], outputs=x['outputs'], evaluation=x['evaluation']) for x in episodes])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('config', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--stage', type=Path)
    a = p.parse_args(); run(a.root, a.config, a.output, a.stage)
