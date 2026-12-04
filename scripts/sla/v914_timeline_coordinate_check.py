"""Correct the scalar relative-motion analysis using tick-matched archived TCPs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(root):
    source = root / 'V914/NOISE_OBSERVATION_CROSS_01'
    old = root / 'V914/POSITIVE_TIMELINE_AUDIT_01/ACTUAL.json'
    scope, actual = read(source / 'PRESPEC.json'), read(source / 'ACTUAL.json')
    rows = {row['id']: row for row in actual['rows']}
    centered, positions, frames, checks = {}, {}, [], []
    for cell in scope['cells']:
        key = cell['window_query'], cell['observation_id'], cell['noise_source_id']
        input_path = Path(cell['input']['path'])
        assert digest(input_path) == cell['input']['sha256']
        folder = input_path.parent
        step = read(folder / 'QUERY_ACTUAL.private.json')['confirmed_intervals'][0]['native_start_step']
        ledger = folder.parents[1] / 'MOBILE_SAMPLES.private.jsonl'
        with ledger.open() as log:
            sample = next(x for x in map(json.loads, log) if x['native_end_step'] == step)
        with np.load(input_path, allow_pickle=False) as obs:
            now = obs['state_eef10'][:3].copy()
            frame = obs['policy_from_world']
            truth = (frame @ np.asarray(sample['actual_TCP']))[:3, 3]
            frames.append(frame)
        error_mm = 1000*np.linalg.norm(now-truth)
        assert error_mm < 1e-6
        output_path = source / (cell['id']+'.npz')
        assert digest(output_path) == rows[cell['id']]['output_SHA256']
        with np.load(output_path, allow_pickle=False) as prediction:
            centered[key] = prediction['physical_H40'][:, :3]-now
        if key[:2] not in positions:
            checks.append(dict(query=key[0], observation=key[1], native_tick=step,
                               state_to_policy_actual_mm=float(error_mm),
                               actual_TCP_to_object_origin_mm=float(1000*np.linalg.norm(
                                   np.asarray(sample['actual_TCP'])[:3,3]-np.asarray(sample['object_pose'])[:3,3]))))
        positions[key[:2]] = now
    assert len(centered) == 8 and len(positions) == 4
    assert all(np.array_equal(f, frames[0]) for f in frames)
    comparisons = []
    for q in (0, 60):
        for factor in ('NOISE', 'OBSERVATION'):
            for level in ('HISTORICAL_SUCCESS', 'CURRENT_FAILURE'):
                a, b = [(q, level, x) if factor == 'NOISE' else (q, x, level)
                        for x in ('HISTORICAL_SUCCESS', 'CURRENT_FAILURE')]
                mm = 1000*np.linalg.norm(centered[a]-centered[b],axis=1)
                comparisons.append(dict(query=q, varied=factor, held=level,
                        P10_RMS_mm=float(np.sqrt(np.mean(mm[:10]**2))), H40_RMS_mm=float(np.sqrt(np.mean(mm**2)))))
    return dict(superseded_relative_metrics_sha256=digest(old), forward_actual_sha256=digest(source/'ACTUAL.json'),
        source_sha256=digest(Path(__file__)), coordinate_check=checks, comparisons=comparisons,
        current_TCP_separation_mm={q:float(1000*np.linalg.norm(positions[q,'HISTORICAL_SUCCESS']-
                                   positions[q,'CURRENT_FAILURE'])) for q in (0,60)},
        selected_scope='Only current TCP separation and position-centered contrast superseded. Eight raw outputs and actual jaw timeline preserved.',
        new_forwards=0, new_optimizations=0, new_Worlds=0, new_ticks=0)


if __name__=='__main__':
    root=Path(sys.argv[1])
    value=audit(root)
    with (root/'V914/POSITIVE_TIMELINE_CENTERING_CORRECTION_ACTUAL.json').open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(value))
