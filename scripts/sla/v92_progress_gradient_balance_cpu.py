"""Replay scalar gradient geometry from existing receipts, never tune a live run."""
import argparse, json, math, statistics
from pathlib import Path
from v91_runtime_audit import sha, write


def run(root):
    initial_path = root / 'F5_GRADIENT_LAMBDA_ACTUAL.json'
    post_path = root / 'F5_POSTTRAIN_GRADIENT_ACTUAL.json'
    initial = json.loads(initial_path.read_bytes())['calibration']
    post = json.loads(post_path.read_bytes())['results']
    assert len(initial) == 4 and len(post) == 6
    cases = []
    for record in initial:
        cases.append(dict(record, role='INITIAL', step=0))
    cases.extend(post)
    rows = []
    for record in cases:
        fm, aux, cosine = (float(record[k]) for k in ['FM_norm', 'aux_norm', 'cosine'])
        assert all(math.isfinite(v) for v in [fm, aux, cosine]) and min(fm, aux) > 0
        assert -1.000001 <= cosine <= 1.000001
        dot = cosine * fm * aux
        for target in [.1, .25, .5]:
            coefficient = min(1., target * fm / aux)
            ratio = coefficient * aux / fm
            combined = math.sqrt(max(0., fm * fm + coefficient * coefficient * aux * aux + 2 * coefficient * dot))
            projection = fm * fm + coefficient * dot
            assert ratio <= target + 1e-12 and projection > 0
            rows.append(dict(role=record['role'], step=record['step'], bank=record['bank'],
                             hypothetical_ratio_cap=target, hypothetical_lambda=coefficient,
                             hypothetical_weighted_ratio=ratio,
                             original_lambda1_ratio=aux / fm,
                             raw_gradient_combined_norm=combined,
                             combined_dot_FM=projection,
                             raw_combined_cosine_FM=projection / fm / combined))
    initial_median = statistics.median(x['aux_norm'] / x['FM_norm'] for x in cases if x['role'] == 'INITIAL')
    late_median = statistics.median(x['aux_norm'] / x['FM_norm'] for x in cases if x['role'] == 'F5' and x['step'] == 250)
    # Original median-ratio band, without pretending it was a dynamic contract.
    initial_interval = [.1 / initial_median, .5 / initial_median]
    late_interval = [.1 / late_median, .5 / late_median]
    assert max(initial_interval[0], late_interval[0]) > min(initial_interval[1], late_interval[1])
    target = root / 'F5_GRADIENT_BALANCE_CPU_ACTUAL.json'
    assert not target.exists()
    write(target, dict(status='EXISTING_GRADIENT_SCALAR_GEOMETRY30_COUNTERFACTUALS_CPU_ONLY',
                       source_receipts={str(p.name): sha(p) for p in [initial_path, post_path]},
                       scalar_counterfactuals=len(rows), rows=rows,
                       initial4_median_aux_FM=initial_median, F5_250_two_batch_median_aux_FM=late_median,
                       hypothetical_original_median_band_lambda_intervals=dict(initial=initial_interval, F5_250=late_interval),
                       intervals_disjoint_for_these_measured_batches=True,
                       no_actual_gradient_arrays_Adam_updates_or_new_forward=True,
                       positive_raw_FM_projection_not_Adam_projection_or_behavior_retention=True,
                       no_claim_dynamic_scaling_solves_task_or_nonjaw_regression=True,
                       original_lambda1_negative_results_unchanged=True,
                       not_registered_new_training_or_selected_coefficient=True,
                       model_calls=0, optimizer_updates=0, physics_ticks=0,
                       source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(counterfactuals=len(rows), initial_lambda_interval=initial_interval,
                          late_F5_lambda_interval=late_interval, no_new_updates=True)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
