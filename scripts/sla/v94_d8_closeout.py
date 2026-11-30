"""Seal completed D8 ledgers and saved cold outputs without new network calls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root):
    scope = root / 'V93/D8'
    old = json.loads((scope/'HEAD_EVAL_OLD_01/ACTUAL.json').read_bytes())
    added = json.loads((scope/'HEAD_EVAL_ADDED_01/ACTUAL.json').read_bytes())
    paths = [root/'V93/D8_CACHE_01', root/'V93/D8_CACHE_02']
    paths += [scope/n for n in ['HEAD_EVAL_OLD_01', 'HEAD_EVAL_ADDED_01', 'END_TO_END_01', 'END_TO_END_02']]
    expected = [(1, 0), (192, 192), (156, 156), (48, 48), (12, 12), (9, 9)]
    counts = []
    for directory, pair in zip(paths, expected):
        p = directory/'COMPONENT_CALLS.jsonl'
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        starts = sum(x['kind'] == 'START' for x in rows)
        complete = sum(x['kind'] == 'COMPLETE' for x in rows)
        assert (starts, complete) == pair, (directory, starts, complete)
        counts.append(dict(path=str(p), SHA256=sha(p), START=starts, COMPLETE=complete))
    prevalidation = root/'V93/D8_CACHE_01/PREVALIDATION_RECONCILED_ACTUAL.json'
    assert prevalidation.exists()
    for step in ['100', '250']:
        assert not old['results'][step]['all_necessary_pass']
        assert not added['results'][step]['all_original_and_new_necessary_pass']
    cold = []
    for name in ['DIAG00', 'DIAG06', 'DIAG12']:
        values = []
        for repeat in [1, 2]:
            directory = scope/f'END_TO_END_{repeat:02d}'
            assert (directory/'ACTUAL.json').exists()
            with np.load(directory/(name+'.npz'), allow_pickle=False) as f:
                values.append({k: f[k] for k in ['physical_H40', 'base', 'x']})
        a, b = values
        assert all(np.array_equal(v['physical_H40'][:, :9], v['base'][:, :9]) for v in values)
        cold.append(dict(id=name, base_xyz_peak_difference_mm=float(1000*np.max(abs(a['base'][:, :3]-b['base'][:, :3]))),
                         jaw_peak_difference_mm=float(40*np.max(abs(a['physical_H40'][:, 9]-b['physical_H40'][:, 9]))),
                         actual_command_slot_equal=bool(a['x'][0, -1] == b['x'][0, -1]),
                         own_base_nonjaw_bitwise_exact=True))
    previous = json.loads((root/'V93/F7_B/SCOPE_TERMINAL_ACTUAL.json').read_bytes())
    assert previous['global_fixed_offline_attempts_before_D8'] == 1766
    assert previous['global_fixed_offline_COMPLETE_before_D8'] == 1765
    result = dict(status='D8_NEGATIVE_ROLE_CLOSED_WITH_ALL_PRELOCKED_EVALUATIONS_AND_SEVEN_LIVE_REQUESTS',
                  job='742266.hopper-m-02', formal_updates=250, engineering_updates=4,
                  component_START=sum(x['START'] for x in counts), component_COMPLETE=sum(x['COMPLETE'] for x in counts),
                  component_cap=420, ledger_counts=counts, known_prevalidation_rejection=1,
                  prevalidation_reconciliation_SHA256=sha(prevalidation), unknown_components_in_this_role=0,
                  head_evaluations=204, candidate_head_evaluations=180, matched_B_head_evaluations=24,
                  live_requests=7, live_components=21, cold_process_comparison=cold,
                  old78_tests={k: v['necessary_tests'] for k, v in old['results'].items()},
                  new12_results=added['results'], native_admitted=False, no_automatic_continuation=True,
                  global_new_formal=2250, global_new_engineering=52, historical_engineering=26,
                  global_fixed_offline_attempts=2184, global_fixed_offline_COMPLETE=2182,
                  missing_complete_reasons={'legacy_unknown': 1, 'known_prevalidation_before_network': 1},
                  new_native_starts=0, new_physics_ticks=0, new_value_updates=0,
                  no_new_network_or_optimizer_in_this_closeout=True)
    assert result['component_START'] == 418 and result['component_COMPLETE'] == 417
    p = scope/'SCOPE_TERMINAL_ACTUAL.json'
    with p.open('x') as f:
        f.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'component_START', 'component_COMPLETE',
                     'global_new_formal', 'global_fixed_offline_attempts', 'global_fixed_offline_COMPLETE']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
