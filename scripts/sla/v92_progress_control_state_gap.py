"""Read existing1419 scalar inputs/causal commands; no RGB/model/native replay."""
import argparse, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write


def distribution(values):
    v = np.asarray(values, np.float64)
    return dict(n=len(v), signed_mean_mm=float(v.mean() * 1000),
                absolute_mean_mm=float(np.abs(v).mean() * 1000),
                absolute_p50_mm=float(np.quantile(abs(v), .5) * 1000),
                absolute_p95_mm=float(np.quantile(abs(v), .95) * 1000),
                absolute_max_mm=float(np.max(abs(v)) * 1000),
                abs_gt_1mm=int((abs(v) > .001).sum()),
                abs_gt_5mm=int((abs(v) > .005).sum()))


def run(root):
    assert os.getuid() == 2009
    target = root / 'F5_CONTROL_STATE_GAP_CPU_ACTUAL.json'
    assert not target.exists()
    package = root / 'F0/PACKAGE'
    context = root / 'F4_PREVIOUS_COMMAND_INVENTORY_01/CAUSAL_CONTEXT.private.json'
    proof_path = root / 'F5_PROGRESS_DATA/ACTUAL.json'
    proof = json.loads(proof_path.read_bytes())
    assert sha(context) == proof['prior_real_consumption_context_SHA256']
    rows = [json.loads(x) for x in (package / 'ROWS.jsonl').read_text().splitlines()]
    causal = json.loads(context.read_bytes())['rows']
    state = np.load(package / 'state.npy', allow_pickle=False, mmap_mode='r')
    previous = np.load(root / 'F5_PROGRESS_DATA/PREVIOUS_WIDTH.npy', allow_pickle=False)
    endpoint = np.load(root / 'F5_PROGRESS_DATA/TEACHER_ENDPOINT.npy', allow_pickle=False)
    support = np.load(package / 'support.npy', allow_pickle=False, mmap_mode='r')
    assert len(rows) == len(causal) == len(state) == len(previous) == len(endpoint) == 1419
    stats = json.loads((package / 'STATISTICS.json').read_bytes())['roles']['state']
    # State codec stores the measured opening fraction, not the action logit.
    decoded = (np.asarray(state[:, :7], np.float64) + 1) / 2 * (
        np.asarray(stats['q99']) - stats['q01'] + 1e-6) + stats['q01']
    measured = .044 * decoded[:, 6]
    recorded_measured = np.asarray([x['measured_width_m'] for x in causal])
    recorded_previous = np.asarray([x['width_m'] for x in causal])
    error = float(np.max(abs(measured - recorded_measured)))
    assert error < 1e-8
    assert np.max(abs(previous - recorded_previous)) < 1e-8
    assert np.isfinite([*measured, *previous, *endpoint]).all()
    assert np.asarray(support[:, :10]).all()
    for i, (row, old) in enumerate(zip(rows, causal, strict=True)):
        assert old['local_row'] == row['local_row'] == i
        for key in ['original_row', 'episode', 'anchor', 'group']: assert row[key] == old[key]
        assert abs(old['query_native_s'] - old['source_native_s'] - .05) < 1e-7
    gap = measured - previous
    groups = {}
    for group in ['APPROACH_DESCEND', 'CLOSE', 'LIFT', 'HOLD']:
        take = np.array([x['group'] == group for x in rows])
        groups[group] = dict(
            n=int(take.sum()), measured_minus_previous_command=distribution(gap[take]),
            teacher_endpoint_minus_previous_command=distribution(endpoint[take] - previous[take]),
            teacher_endpoint_minus_measured_state=distribution(endpoint[take] - measured[take]))
    # This tests jaw-coordinate ambiguity only, never identical full observations.
    bins = defaultdict(list)
    for i, width in enumerate(measured): bins[int(np.rint(width / .0001))].append(i)
    ambiguous = []
    for key, indices in bins.items():
        spread = float(np.ptp(previous[indices]))
        if len(indices) >= 2 and spread > .001:
            ambiguous.append(dict(measured_jaw_bin_center_mm=key * .1, rows=len(indices),
                                  previous_command_spread_mm=spread * 1000,
                                  groups=sorted({rows[i]['group'] for i in indices})))
    sources = [context, proof_path, package / 'state.npy', package / 'ROWS.jsonl',
               package / 'STATISTICS.json', package / 'support.npy',
               root / 'F5_PROGRESS_DATA/PREVIOUS_WIDTH.npy', root / 'F5_PROGRESS_DATA/TEACHER_ENDPOINT.npy']
    write(target, dict(
        status='ACTUAL1419_MODEL_STATE_VS_REAL_CONSUMED_COMMAND_SCALAR_AUDIT_COMPLETE',
        windows=1419, episodes=len({x['episode'] for x in rows}), all_P10_supported=True,
        state_fraction_to_measured_width_scale_m=.044,
        decoded_model_state_vs_recorded_measured_max_error_m=error,
        all_query_previous_command_offsets_s=.05, groups=groups,
        overall_measured_minus_command=distribution(gap),
        measured_jaw_only_0p1mm_bins_with_previous_command_spread_gt1mm=ambiguous,
        no_claim_identical_full_state_RGB_history_or_prompts=True,
        no_claim_missing_control_state_is_unique_cause_of_F5_failure=True,
        no_new_consumed_command_conditioning_or_label_rewrite=True,
        original_endpoint_loss_same_anchor_cancels=True,
        source_SHA256=sha(Path(__file__)), sources_SHA256={str(p.relative_to(root)): sha(p) for p in sources},
        new_model_calls=0, optimizer_updates=0, physics_ticks=0,
        full8245_or_RGB_reader_not_repeated=True, no_native_or_training_admission=True))
    print(json.dumps(dict(windows=1419, groups=groups, ambiguous_jaw_only_bins=len(ambiguous),
                          new_model_calls=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
