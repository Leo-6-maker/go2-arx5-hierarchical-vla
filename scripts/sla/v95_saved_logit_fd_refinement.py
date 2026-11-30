"""Resolve finite-difference quantization; test the continuous FP64 training decoder math."""
import argparse
import json
from pathlib import Path
import numpy as np
from v95_p10_clip_diagnostic import read, write, sha, saved_logit_jacobian
import f7_bounded_decoder as decoder


def run(root):
    prior = root/'V95/P10_CLIP_DIAG_01'
    result = read(prior/'ACTUAL.json')
    assert result['decision'] == 'F8_S_CPU_MATH_PRIORITY_NOT_FORMAL_ADMISSION'
    with np.load(root/'V93/D8_INPUTS_01/CACHE.npz', allow_pickle=False) as f:
        cache = {k: f[k] for k in ['base', 'previous']}
    rows = read(root/'V93/D8_INPUTS_01/ROWS.json')
    index = {r['actor_id']: i for i, r in enumerate(rows)}
    failed = {r['id'] for r in result['B250_nonclosing_CLOSE']}
    names = sorted(failed | {'DIAG06', 'DIAG12', 'DIAG18', 'EXTRA06'})
    records = []
    for name in names:
        p = root/f'V93/F7_B/HEAD_EVAL_01/0250-{name}.npz'
        with np.load(p, allow_pickle=False) as f:
            logits32 = f['logits'][0]
        h = logits32.astype(np.float64)
        i = index[name]
        base, previous = cache['base'][i], float(cache['previous'][i])
        q, jac, strict, direct, ties, _ = saved_logit_jacobian(base, previous, h)
        deployed = decoder.numpy_decode(base[None], np.array([previous]), logits32[None])['width_m'][0]
        errors = []
        selected = list(range(10)) if name in failed else [0, 4, 9, 19]
        endpoint_errors = []
        for k in selected:
            eps = 1e-5
            plus, minus = h.copy(), h.copy()
            plus[k] += eps
            minus[k] -= eps
            a = decoder.numpy_decode(base[None], np.array([previous]), plus[None])['width_m'][0]
            b = decoder.numpy_decode(base[None], np.array([previous]), minus[None])['width_m'][0]
            finite = (a-b)/(plus[k]-minus[k])
            errors.append(float(abs(finite-jac[:, k]).max()))
            endpoint_errors.append(float(abs(finite[9]-jac[9, k])))
        records.append(dict(id=name, saved_logits_dtype=str(logits32.dtype),
                            continuous_training_math_dtype='float64',
                            FP64_math_vs_FP32_deployed_width_max_m=float(abs(q-deployed).max()),
                            max_finite_difference_error=float(max(errors)),
                            P10_endpoint_max_finite_difference_error=float(max(endpoint_errors)),
                            P10_endpoint_all_early_logit_sensitivity_L1=float(abs(jac[9, :10]).sum()),
                            nonclosing_case=name in failed, strict_prefix_knots=int(strict[:10].sum()),
                            piecewise_kinks=int(ties.sum()), source_SHA256=sha(p)))
    assert max(r['max_finite_difference_error'] for r in records) < 1e-8
    assert all(r['P10_endpoint_all_early_logit_sensitivity_L1'] == 0 and r['P10_endpoint_max_finite_difference_error'] == 0
               for r in records if r['nonclosing_case'])
    write(prior/'FINITE_DIFFERENCE_REFINEMENT_ACTUAL.json', dict(status='CONTINUOUS_FP64_RECURRENCE_FD_PASS_SIX_NONCLOSING_P10_ENDPOINTS_LOCAL_ZERO',
          original_diagnostic=sha(prior/'ACTUAL.json'), records=records,
          original_FP32_counterfactual_max_error_retained=max(x['max_abs_derivative_difference'] for x in result['finite_differences']),
          explanation='Original saved logits and np.tanh used FP32; small finite differences include rounding. FP64 continuous extension matches existing training decoder math; original deployed outputs unchanged.',
          no_old_output_or_decoder_modified=True, no_claim_whole_network_gradient_zero=True,
          source_SHA256=sha(Path(__file__)), model_calls=0, optimizer_updates=0, physics_ticks=0))
    print(json.dumps(dict(max_FD_error=max(r['max_finite_difference_error'] for r in records),
                          max_math_deploy_width_difference_m=max(r['FP64_math_vs_FP32_deployed_width_max_m'] for r in records),
                          six_nonclosing_endpoint_zero_confirmed=True, new_model_calls=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
