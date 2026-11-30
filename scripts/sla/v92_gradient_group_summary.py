"""Reconcile existing six gradient snapshots; no model load or new sample."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def summarize(source):
    raw = source.read_bytes()
    data = json.loads(raw)
    assert data['status'] == 'F5_POSTTRAIN_SEPARATE_FM_AUX_GRADIENT30_READONLY_COMPLETE'
    assert data['job'] == '741075.hopper-m-02'
    rows = []
    identities = set()
    maximum_error = 0.
    for record in data['results']:
        identity = (record['role'], record['step'], record['bank'])
        assert identity not in identities
        identities.add(identity)
        nf, na, dot = (record[k] for k in ('FM_norm', 'aux_norm', 'dot'))
        assert nf > 0 and na > 0 and all(math.isfinite(v) for v in (nf, na, dot))
        groups = record['groups']
        assert set(groups) == {'expert', 'io', 'vlm_lora'}
        errors = [
            abs(sum(v['FM_norm'] ** 2 for v in groups.values()) - nf ** 2) / nf ** 2,
            abs(sum(v['aux_norm'] ** 2 for v in groups.values()) - na ** 2) / na ** 2,
            abs(sum(v['dot'] for v in groups.values()) - dot) / max(abs(dot), 1e-30),
        ]
        # Check the saved disjoint partitions actually reconstruct the full gradient.
        assert max(errors) < 1e-5, (identity, errors)
        maximum_error = max(maximum_error, *errors)
        coefficient = min(1., .25 * nf / na)
        group_rows = {}
        for name, v in groups.items():
            group_rows[name] = {
                'FM_norm': v['FM_norm'], 'aux_norm': v['aux_norm'],
                'raw_dot': v['dot'], 'raw_cosine': v['cosine'],
                'FM_squared_norm_fraction': v['FM_norm'] ** 2 / nf ** 2,
                'aux_squared_norm_fraction': v['aux_norm'] ** 2 / na ** 2,
                # Signed contributions; a positive/negative group may offset another.
                'signed_fraction_of_global_dot': v['dot'] / dot,
                'hypothetical_global_cap_weighted_group_ratio': coefficient * v['aux_norm'] / v['FM_norm'],
                'hypothetical_raw_FM_projection_normalized':
                    1. + coefficient * v['dot'] / v['FM_norm'] ** 2,
            }
        rows.append({
            'role': identity[0], 'step': identity[1], 'bank': identity[2],
            'groups': group_rows,
            'hypothetical_global_cap_coefficient': coefficient,
            'hypothetical_raw_global_FM_projection_normalized': 1. + coefficient * dot / nf ** 2,
            'partition_relative_errors': errors,
        })
    expected = {(role, step, bank) for role, step in [('CONTROL', 250), ('F5', 100), ('F5', 250)]
                for bank in (382, 527)}
    assert identities == expected
    return {
        'status': 'EXISTING6_GRADIENT_SNAPSHOTS_18_DISJOINT_GROUPS_CPU_DECOMPOSITION_ONLY',
        'source_receipt': source.name,
        'source_SHA256': hashlib.sha256(raw).hexdigest(),
        'source_GPU_job': data['job'],
        'logical_snapshots': 6, 'group_rows': 18,
        'maximum_partition_relative_error': maximum_error,
        'rows': rows,
        'fixed_hypothetical_global_cap': .25,
        'global_cap_is_not_per_group_cap': True,
        'global_raw_gradient_bound': {
            'FM_projection_normalized_lower_bound': .75,
            'combined_norm_relative_bounds': [.75, 1.25],
            'maximum_angle_degrees': math.degrees(math.asin(.25)),
            'applies_before_Adam_momentum_rounding_and_parameter_change': True,
        },
        'no_causal_group_freezing_or_behavior_retention_conclusion': True,
        'no_new_gradient_arrays_or_Adam_update': True,
        'model_calls': 0, 'optimizer_updates': 0, 'physics_ticks': 0,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report_directory', type=Path)
    args = parser.parse_args()
    result = summarize(args.report_directory / 'F5_POSTTRAIN_GRADIENT_ACTUAL.json')
    target = args.report_directory / 'F5_GRADIENT_GROUP_DECOMPOSITION_CPU_ACTUAL.json'
    encoded = (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if target.exists():
        assert target.read_bytes() == encoded, 'Immutable result differs'
    else:
        with target.open('xb') as out:
            out.write(encoded)
    print(json.dumps({k: result[k] for k in ('status', 'logical_snapshots', 'group_rows',
                     'maximum_partition_relative_error', 'model_calls', 'optimizer_updates', 'physics_ticks')}))
