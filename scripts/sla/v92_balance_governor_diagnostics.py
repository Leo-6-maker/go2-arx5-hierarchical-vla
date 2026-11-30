"""CPU rawG60/Governor sensitivity of the four sealed BALANCE output panels."""
import argparse
import json
import statistics
from pathlib import Path
import numpy as np
from gq_reference_governor import generate, CLOSED
from v92_diag_eval import score
from v91_runtime_audit import sha, write


def joint(metrics, speed):
    return all(v['peak_value'] <= (speed if channel == 'finger_velocity' else v['threshold']) * (1 + 1e-10)
        for path in metrics['original_envelope']['paths'].values()
        for channel, v in path['channels'].items()) and metrics['jaw']['maximum_speed_m_s'] <= speed + 1e-10


def run(root):
    result = root / 'F5_BALANCE_RAW_G60_GOVERNOR_CPU_ACTUAL.json'
    assert not result.exists()
    panels = {}
    for step in (100, 250):
        for panel in ('FIXED', 'EXTRA'):
            folder = root / f'F5_BALANCE_{panel}_STEP{step:04d}_01'
            original = json.loads((folder / 'ACTUAL.json').read_bytes())
            packets = root / ('F3_DIAG24_PACKETS' if panel == 'FIXED' else 'F5_EXTRA24_PACKETS')
            actors = json.loads((packets / 'ACTOR_MANIFEST.json').read_bytes())['packets']
            contexts = json.loads((packets / 'SCORING_CONTEXT.private.json').read_bytes())['rows']
            rows = []
            assert len(actors) == len(contexts) == len(original['rows']) == 24
            for actor, context, row in zip(actors, contexts, original['rows'], strict=True):
                assert actor['id'] == context['id'] == row['id']
                path = folder / (actor['id'] + '.npz')
                assert sha(path) == row['output_sha256']
                with np.load(path, allow_pickle=False) as f:
                    raw = f['physical_H40'].copy()
                with np.load(packets / actor['file'], allow_pickle=False) as f:
                    packet = {k: f[k] for k in f.files}
                assert sha(packets / actor['file']) == actor['sha256'] == row['packet_sha256']
                previous = actor['previous_reference']['width_m']
                raw_metrics = row['metrics']
                analyses = {}
                for speed in (.04, .06):
                    key = str(round(speed * 1000))
                    try:
                        generated = generate(raw, previous, [previous, previous], speed_m_s=speed)
                    except ValueError as exc:
                        analyses[key] = dict(status='INFEASIBLE_NOT_REPAIRED', reason=str(exc))
                        continue
                    action = generated['emitted_H40']
                    assert np.array_equal(action[:, :9], raw[:, :9])
                    metrics = score(action, packet, context, actor['previous_reference'])
                    for name, value in raw_metrics['original_envelope']['paths'].items():
                        for channel, v in value['channels'].items():
                            if channel != 'finger_velocity':
                                assert v == metrics['original_envelope']['paths'][name]['channels'][channel]
                    widths = CLOSED + .040 * raw[:, 9]
                    delta = 1000 * (generated['emitted_width_m'] - widths)
                    error = abs(metrics['p10_candidate_jaw_change_mm'] - metrics['p10_teacher_jaw_change_mm'])
                    analyses[key] = dict(status='SYNTHETIC_INTERNAL_EQUALS_LAST_COMMAND_ONLY_NOT_NATIVE',
                        full_joint_counterfactual_pass=bool(joint(metrics, speed)),
                        full_H40_max_abs_distortion_mm=float(abs(delta).max()),
                        P10_endpoint_distortion_mm=float(delta[9]),
                        generated_CLOSE_endpoint_error_mm=float(error),
                        maximum_jaw_speed_m_s=metrics['jaw']['maximum_speed_m_s'],
                        nonjaw_evaluator_all_fields_exact=True,
                        first_target_minimum_reach_seconds=float(abs(widths[0] - previous) / speed),
                        raw_target_persistence_and_task_timing_not_known=True)
                rows.append(dict(id=row['id'], group=row['group'],
                    raw_G40_joint_pass=bool(raw_metrics['original_envelope']['original_full_H40_pass']
                        and not raw_metrics['jaw']['original_execution_speed_exceeded']),
                    raw_G60_joint_pass=bool(joint(raw_metrics, .06)),
                    raw_endpoint_error_mm=abs(raw_metrics['p10_candidate_jaw_change_mm'] - raw_metrics['p10_teacher_jaw_change_mm']),
                    analyses=analyses))
            summary = dict(raw_G40_joint_legal=sum(x['raw_G40_joint_pass'] for x in rows),
                raw_G60_joint_legal=sum(x['raw_G60_joint_pass'] for x in rows))
            for speed in ('40', '60'):
                ok = [x for x in rows if 'full_joint_counterfactual_pass' in x['analyses'][speed]]
                close = [x for x in ok if x['group'] == 'CLOSE']
                summary['Governor_G' + speed] = dict(n=24, generated=len(ok),
                    joint_legal=sum(x['analyses'][speed]['full_joint_counterfactual_pass'] for x in ok),
                    maximum_distortion_mm=max((x['analyses'][speed]['full_H40_max_abs_distortion_mm'] for x in ok), default=None),
                    CLOSE_MAE_mm=statistics.mean(x['analyses'][speed]['generated_CLOSE_endpoint_error_mm'] for x in close) if close else None,
                    actual_internal_reference_telemetry_missing=True, distortion_or_task_acceptance_not_established=True)
            panels[f'{panel}{step}'] = dict(summary=summary, rows=rows,
                original_panel_SHA256=sha(folder / 'ACTUAL.json'))
    write(result, dict(status='BALANCE_LOCKED96_OUTPUTS_RAW_G60_AND_SYNTHETIC_GOVERNOR_CPU_ONLY',
        panels=panels, model_calls=0, optimizer_updates=0, physics_ticks=0,
        original_G40_decisions_unchanged=True, new_runtime_contract=False,
        actual_internal_references_not_measured=True, native_admitted=False,
        no_teacher_or_phase_input_to_Governor=True,
        source_SHA256=sha(Path(__file__)),
        original_governor_SHA256=sha(Path(__import__('gq_reference_governor').__file__))))
    print(json.dumps({k: v['summary'] for k, v in panels.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
