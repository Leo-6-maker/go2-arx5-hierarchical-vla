"""Select an outcome-blind <=400-window head-only experiment; no model forward."""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    import numpy as np
    rows_file = root / 'F0/PACKAGE/ROWS.jsonl'
    rows = [json.loads(x) for x in rows_file.read_text().splitlines()]
    fixed = json.loads((root / 'F0/PACKAGE/DIAG24.json').read_bytes())['rows']
    extra = json.loads((root / 'F5_PROGRESS_DATA/ACTUAL.json').read_bytes())['extra24']
    protected = {x['local_row'] for x in [*fixed, *extra]}
    assert len(rows) == 1419 and len(protected) == 48
    inventory = collections.Counter(x['group'] for x in rows)
    assert dict(inventory) == dict(APPROACH_DESCEND=1139, CLOSE=60, LIFT=180, HOLD=40)
    episodes = sorted({x['episode'] for x in rows})
    assert len(episodes) == 20
    selected = {i for i, x in enumerate(rows) if x['group'] != 'APPROACH_DESCEND'}
    for episode in episodes:
        candidates = sorted((i for i, x in enumerate(rows)
            if x['episode'] == episode and x['group'] == 'APPROACH_DESCEND'),
            key=lambda i: rows[i]['anchor'])
        required = [i for i in candidates if i in protected]
        assert len(required) <= 6
        # Six temporal quantiles per episode; retain all pre-existing mechanism
        # rows before filling. No network outputs, scores or labels select rows.
        priority = [candidates[round(j * (len(candidates) - 1) / 5)] for j in range(6)]
        priority += sorted(candidates, key=lambda i: hashlib.sha256(f'F6-ROSTER-01:{rows[i]["original_row"]}'.encode()).digest())
        chosen = list(required)
        for i in priority:
            if i not in chosen and len(chosen) < 6:
                chosen.append(i)
        assert len(chosen) == 6
        selected.update(chosen)
    assert len(selected) == 400 and protected <= selected
    support = np.load(root / 'F0/PACKAGE/support.npy', allow_pickle=False)
    assert support.shape == (1419, 40)
    rank = lambda e: hashlib.sha256(('F6-HEAD-VALID-01:' + e).encode()).digest()
    heldout = []
    for family in ('F1', 'F2'):
        candidates = [e for e in episodes if next(x['family'] for x in rows if x['episode'] == e) == family]
        pairs = sorted(itertools.combinations(candidates, 2), key=lambda p: tuple(sorted(map(rank, p))))
        # Feasibility only: retain new P10-valid validation windows for every
        # phase. This selection never reads model performance.
        pair = next(p for p in pairs if all(sum(i in selected and i not in protected
            and rows[i]['episode'] in p and rows[i]['group'] == group and support[i, :10].all()
            for i in selected) >= 2 for group in ('APPROACH_DESCEND', 'CLOSE', 'LIFT', 'HOLD')))
        heldout.extend(pair)
    train = [i for i in sorted(selected) if rows[i]['episode'] not in heldout and i not in protected]
    validation = []
    for group in ('APPROACH_DESCEND', 'CLOSE', 'LIFT', 'HOLD'):
        for family in ('F1', 'F2'):
            candidates = [i for i in selected if i not in protected and rows[i]['episode'] in heldout
                and rows[i]['group'] == group and rows[i]['family'] == family and support[i, :10].all()]
            candidates.sort(key=lambda i: hashlib.sha256(f'F6-HEAD-VALID-ROWS-01:{rows[i]["original_row"]}'.encode()).digest())
            validation.extend(candidates[:min(4, len(candidates))])
    assert set(train).isdisjoint(validation) and set(train).isdisjoint(protected)
    assert not ({rows[i]['episode'] for i in train} & {rows[i]['episode'] for i in validation})
    records = [dict(rows[i], head_train=i in train, original_mechanism=i in protected,
        head_validation_episode=rows[i]['episode'] in heldout, head_validation_panel=i in validation,
        support_points=int(support[i].sum()), valid_P10=bool(support[i, :10].all())) for i in sorted(selected)]
    result = dict(status='F6_CPU400_WINDOW_ROSTER_LOCKED_NO_MODEL_FORWARD_OR_FORMAL_ALLOCATION',
        selection_is_outcome_blind=True, selected_unique_windows=400,
        selected_phase_counts=dict(collections.Counter(x['group'] for x in records)),
        original_mechanism48_excluded_head_training=True, head_train_windows=len(train),
        head_train_phase_counts=dict(collections.Counter(rows[i]['group'] for i in train)),
        head_validation_episodes=heldout, head_validation_panel_windows=len(validation),
        head_validation_phase_counts=dict(collections.Counter(rows[i]['group'] for i in validation)),
        base_Control250_previously_saw_all20_episodes=True,
        head_holdout_is_not_end_to_end_independent_test=True,
        minimum_supported_points=min(x['support_points'] for x in records),
        unsupported_knots_must_be_masked=True, rows=records,
        identity_sources={str(p.relative_to(root)): digest(p) for p in [rows_file,
            root / 'F0/PACKAGE/DIAG24.json', root / 'F5_PROGRESS_DATA/ACTUAL.json', root / 'F0/PACKAGE/support.npy']},
        source_SHA256=digest(Path(__file__)), model_calls=0, optimizer_updates=0, physics_ticks=0)
    out = root / 'F6'; out.mkdir(mode=0o700, exist_ok=True)
    with (out / 'F6_ROSTER_CPU_ACTUAL.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'identity_sources')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    prepare(parser.parse_args().root)
