"""Sealed positive/negative timing and local-intent audit, no network or World."""
import argparse
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read, ref, write
from v97_f9_dataset_contract import pinned


def timeline(case):
    assert read(case/'control/LEASE.json')['status'] == 'CLOSED'
    result = read(case/'RESULT.private.json')
    rows, atoms = [], []
    for folder in sorted((case/'native-01/g7-queries').iterdir()):
        a = read(folder/'QUERY_ACTUAL.private.json')
        with np.load(folder/'model-response/ACTION.npz') as f: w = .002+.040*f['physical_H40'][:, 9]
        rows.append(dict(query=int(folder.name), input=ref(folder/'INPUT.npz'),
            P10_min_width_m=float(w[:10].min()), H40_min_width_m=float(w.min()),
            confirmed_atoms=a['confirmed_atoms'], full_P10=a['full_P10']))
        for x in a['confirmed_intervals']:
            atoms.append(dict(query=int(folder.name), native_end_step=x['native_end_step'],
                emitted_width_m=x['emitted_gripper_width_m'], measured_width_m=x['measured_gripper_width_m']))
    firsts = {}
    for tag, threshold in [('BELOW38MM', .038), ('BELOW32MM', .032), ('BELOW22MM', .022)]:
        p10 = next((x['query'] for x in rows if x['P10_min_width_m'] < threshold), None)
        h40 = next((x['query'] for x in rows if x['H40_min_width_m'] < threshold), None)
        actual = next((x for x in atoms if x['emitted_width_m'] < threshold), None)
        firsts[tag] = dict(raw_P10_first_query=p10, raw_H40_first_query=h40, first_consumed=actual)
    return dict(case=ref(case/'RESULT.private.json'), ticks=result['actual_native_integrations'],
        queries=len(rows), confirmed_atoms=len(atoms),
        minimum_emitted_width_m=min(x['emitted_width_m'] for x in atoms),
        minimum_measured_width_m=min(x['measured_width_m'] for x in atoms),
        firsts=firsts, rows=rows)


def run(root):
    from scripts.pi0292.eval_contract import matrix10
    from v914_noise_observation_cross import distance
    out = root/'V914/POSITIVE_TIMELINE_AUDIT_01'; out.mkdir(mode=0o700)
    cross = root/'V914/NOISE_OBSERVATION_CROSS_01'
    scope = read(cross/'PRESPEC.json'); actual = read(cross/'ACTUAL.json')
    assert actual['components_START'] == actual['components_COMPLETE'] == 24
    cases = [root/'V96/ENTRY_02/V95X_F7B_DATA_01', root/'V914/D0_03/V914_D0_00_B0']
    write(out/'PRESPEC.json', dict(source=ref(Path(__file__)), cross=ref(cross/'ACTUAL.json'),
        cases=[ref(x/'RESULT.private.json') for x in cases],
        interpretation='Actual past TRAIN success versus current exposed unsafe failure, no new task denominator',
        descriptive_jaw_thresholds_m=[.038, .032, .022], no_new_safety_or_success_gate=True,
        centered_translation='Subtract each archived current TCP expressed in the same policy frame',
        no_Teacher_assistance_no_network_no_training_no_World=True))
    values, positions = {}, {}
    for cell in scope['cells']:
        with np.load(pinned(cell['input'])) as f:
            current = f['T_policy_from_mount']@matrix10(f['state_eef10'])
        key = (cell['window_query'], cell['observation_id'], cell['noise_source_id'])
        with np.load(cross/(cell['id']+'.npz')) as f: v = f['physical_H40'].copy()
        v[:, :3] -= current[:3, 3]
        values[key] = v
        positions[key[:2]] = current[:3, 3]
    centered = []
    for q in [0, 60]:
        for factor in ['NOISE', 'OBSERVATION']:
            for held in ['HISTORICAL_SUCCESS', 'CURRENT_FAILURE']:
                a = (q, held, 'HISTORICAL_SUCCESS') if factor == 'NOISE' else (q, 'HISTORICAL_SUCCESS', held)
                b = (q, held, 'CURRENT_FAILURE') if factor == 'NOISE' else (q, 'CURRENT_FAILURE', held)
                centered.append(dict(query=q, varied_factor=factor, held_level=held,
                    relative_translation_H40=distance(values[a], values[b]),
                    relative_translation_P10=distance(values[a][:10], values[b][:10]),
                    only_translation_centered_orientation_still_policy_frame=True))
    initial_delta = {str(q):float(1000*np.linalg.norm(positions[(q,'HISTORICAL_SUCCESS')]-positions[(q,'CURRENT_FAILURE')])) for q in [0,60]}
    timelines = [timeline(c) for c in cases]
    write(out/'ACTUAL.json', dict(source=ref(Path(__file__)), prespec=ref(out/'PRESPEC.json'),
        current_TCP_between_observations_distance_mm=initial_delta,
        centered_contrasts=centered, timelines=timelines,
        full_failure_run_censored_at_STOP_not_equivalent_long_horizon_failure=True,
        no_cherry_picked_new_seed_or_relabeling_of_historical_success=True,
        same_scene_reset_and_components_does_not_imply_identical_physics_or_observations=True,
        new_neural_calls=0, new_Ridge_fits=0, new_optimizer_updates=0, new_Worlds=0, new_physics_ticks=0))
    print('POSITIVE_TIMELINE_AND_CENTERED_INTENT_COMPLETE', flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
