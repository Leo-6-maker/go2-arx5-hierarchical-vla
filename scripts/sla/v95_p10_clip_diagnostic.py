"""Read sealed outputs only: supported segment losses and recurrent logit Jacobians."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import f7_bounded_decoder as decoder


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, v):
    with p.open('x') as f:
        f.write(json.dumps(v, indent=2)+'\n')


def saved_logit_jacobian(base, previous, logits):
    """Piecewise analytic derivative through all40 causal intervals, not NN gradients."""
    raw = .002+.040*base[:, 9]
    q, strict, direct, ties, fractions = [], [], [], [], []
    jac = np.zeros((40, 40), np.float64)
    prior = float(previous)
    for k, (b, z) in enumerate(zip(raw, logits)):
        lo, hi = max(.002, prior-.002), min(.042, prior+.002)
        span = hi-lo
        assert span > 0
        dl, dh = float(prior-.002 > .002), float(prior+.002 < .042)
        projected = min(hi, max(lo, b))
        dp = dl if b < lo else dh if b > hi else 0.
        ds = dh-dl
        r = (projected-lo)/span
        t = r+np.tanh(z)
        clipped = min(1., max(0., t))
        value = lo+span*clipped
        is_tie = bool(abs(t) < 1e-10 or abs(t-1) < 1e-10 or abs(b-lo) < 1e-12 or abs(b-hi) < 1e-12)
        if 0 < t < 1:
            dr = ((dp-dl)*span-(projected-lo)*ds)/span**2
            a = dl+ds*t+span*dr
            d = span*(1-np.tanh(z)**2)
        else:
            a, d = (dl if t <= 0 else dh), 0.
        if z == 0 and lo <= b <= hi:
            value = b
        if k:
            jac[k] = a*jac[k-1]
        jac[k, k] += d
        q.append(value)
        direct.append(d)
        strict.append(bool(t < 0 or t > 1))
        ties.append(is_tie)
        fractions.append(t)
        prior = value
    return np.asarray(q), jac, np.asarray(strict), np.asarray(direct), np.asarray(ties), np.asarray(fractions)


def metrics(q, target, mask, previous, jac=None):
    safe_target = np.where(mask, target, 0.)
    err = np.where(mask, (q-safe_target)/.005, 0.)
    huber = np.where(abs(err) <= 1, .5*err**2, abs(err)-.5)
    p, s = mask.copy(), mask.copy()
    p[10:] = False
    s[:10] = False
    np_, ns = int(p.sum()), int(s.sum())
    assert np_ == 10
    result = dict(prefix_support=np_, suffix_support=ns,
                  P10_supported_MAE_mm=float(1000*abs(q[p]-target[p]).mean()),
                  suffix_supported_MAE_mm=float(1000*abs(q[s]-target[s]).mean()) if ns else None,
                  P10_Huber5mm=float(huber[p].mean()), suffix_Huber5mm=float(huber[s].mean()) if ns else None,
                  full_H40_Huber5mm=float(huber[mask].mean()),
                  prefix_contribution_to_old_Huber=float(huber[p].sum()/mask.sum()),
                  suffix_contribution_to_old_Huber=float(huber[s].sum()/mask.sum()),
                  P10_endpoint_error_mm=float(1000*abs(q[9]-target[9])),
                  signed_P10_error_mm=float(1000*(q[9]-target[9])),
                  predicted_P10_delta_mm=float(1000*(q[9]-previous)),
                  teacher_P10_delta_mm=float(1000*(target[9]-previous)),
                  exact_no_closure=bool(abs(q[9]-previous) < 1e-12 and target[9] < previous-1e-6),
                  nonclosing_or_opening=bool(q[9] >= previous-1e-10 and target[9] < previous-1e-6),
                  working_stroke=bool(np.all((q >= .002-1e-15)&(q <= .042+1e-15))),
                  first_seam_and_G40=bool(np.max(abs(np.diff(np.r_[previous, q])))/.05 <= .04+1e-12))
    if jac is not None:
        gpq = np.where(p, np.clip(err, -1, 1)/.005/np_, 0.)
        gsq = np.where(s, np.clip(err, -1, 1)/.005/max(1, ns), 0.)
        gp, gs = jac.T@gpq, jac.T@gsq
        ap, ass = gp[:10]*np_/mask.sum(), gs[:10]*ns/mask.sum()
        denom = np.linalg.norm(ap)*np.linalg.norm(ass)
        result.update(prefix_saved_logit_gradient_norm=float(np.linalg.norm(gp)),
                      suffix_saved_logit_gradient_norm=float(np.linalg.norm(gs)),
                      old_prefix_weighted_early_gradient_norm=float(np.linalg.norm(ap)),
                      old_suffix_weighted_early_gradient_norm=float(np.linalg.norm(ass)),
                      early_prefix_suffix_gradient_cosine=float(ap@ass/denom) if denom > 0 else None,
                      P10_endpoint_all_early_logit_sensitivity_L1=float(abs(jac[9, :10]).sum()))
    return result


def run(root):
    out = root/'V95/P10_CLIP_DIAG_01'
    assert not out.exists()
    out.mkdir(mode=0o700)
    write(out/'INTENT.json', dict(status='LOCKED_BEFORE_OUTPUT_DIAGNOSTIC', source_SHA256=sha(Path(__file__)),
          new_network_calls=0, optimizer_updates=0, physics_ticks=0,
          cohorts='original78 A/B/D8 at100/250; new12 D8 and matchedB100/250; paired raw/zero',
          selection_rule='S priority if all nonclosing B250 CLOSE endpoints have zero full-recursion early-logit sensitivity and mean strict prefix fraction>=.8; P if nonsaturated prefix and suffix domination/conflict; otherwise ambiguous no formal',
          derivative_scope='piecewise analytic saved-logit recurrence plus finite difference; not NN parameter gradients',
          original_scientific_and_physical_gates_unchanged=True))
    data = root/'V93/D8_INPUTS_01'
    binding = read(root/'V93/D8/HEAD_STATES_01/BINDING.json')
    assert sha(Path(decoder.__file__)) == binding['decoder_source_SHA256']
    assert sha(data/'CACHE.npz') == binding['cache_SHA256'] and sha(data/'ROWS.json') == binding['rows_SHA256']
    rows = read(data/'ROWS.json')
    with np.load(data/'CACHE.npz', allow_pickle=False) as f:
        cache = {k: f[k] for k in ['base', 'teacher', 'mask', 'previous']}
    old = [i for i, r in enumerate(rows[:360]) if r['original_mechanism'] or r['head_validation_panel']]
    new = [i for i, r in enumerate(rows) if i >= 360 and r['extra_head_evaluation']]
    assert len(old) == 78 and len(new) == 12
    observed, jacobians, file_sources, fd = [], [], [], []
    scopes = [('F7_A', root/'V93/F7_A/HEAD_EVAL_01', old, ''),
              ('F7_B', root/'V93/F7_B/HEAD_EVAL_01', old, ''),
              ('D8_OLD', root/'V93/D8/HEAD_EVAL_OLD_01', old, ''),
              ('D8_NEW', root/'V93/D8/HEAD_EVAL_ADDED_01', new, '-D8_HEAD'),
              ('B_MATCHED_NEW', root/'V93/D8/HEAD_EVAL_ADDED_01', new, '-MATCHED_F7_B_HEAD')]
    for label, directory, selected, suffix in scopes:
        ledger = [json.loads(x) for x in (directory/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        complete_hashes = {x['output_SHA256'] for x in ledger if x['kind'] == 'COMPLETE' and 'output_SHA256' in x}
        for step in [100, 250]:
            for i in selected:
                r = rows[i]
                p = directory/f'{step:04d}-{r["actor_id"]}{suffix}.npz'
                digest = sha(p)
                assert digest in complete_hashes
                with np.load(p, allow_pickle=False) as f:
                    value, logits = f['physical_H40'], f['logits'][0]
                base, target, mask, prev = cache['base'][i], cache['teacher'][i].astype(np.float64), cache['mask'][i].astype(bool), float(cache['previous'][i])
                q, jac, strict, direct, ties, t = saved_logit_jacobian(base, prev, logits)
                exact = decoder.numpy_decode(base[None], np.asarray([prev]), logits[None])['width_m'][0]
                assert np.max(abs(q-exact)) < 1e-14 and np.max(abs(q-(.002+.040*value[:, 9]))) < 1e-14
                assert np.array_equal(value[:, :9], base[:, :9])
                result = dict(model=label, step=step, id=r['actor_id'], episode=r['episode'], phase=r['group'],
                              family=r['family'], panel=('ADDED12' if i >= 360 else 'FIXED' if r['actor_id'].startswith('DIAG') else 'EXTRA' if r['actor_id'].startswith('EXTRA') else 'HEAD_VALIDATION'),
                              source_SHA256=digest, **metrics(q, target, mask, prev, jac),
                              prefix_strict_clip_fraction=float(strict[:10].mean()),
                              supported_strict_clip_fraction=float(strict[mask].mean()),
                              prefix_direct_zero_derivative_knots=int((direct[:10] == 0).sum()),
                              tanh_saturated_supported_knots=int((abs(np.tanh(logits[mask])) > .999).sum()),
                              piecewise_kink_knots=int(ties.sum()), nonjaw_bitwise=True)
                observed.append(result)
                jacobians.append(jac)
                file_sources.append(dict(path=str(p), SHA256=digest))
                if label == 'F7_B' and step == 250 and r['actor_id'] in ['DIAG06', 'DIAG12', 'DIAG18', 'EXTRA06']:
                    for k in [0, 4, 9, 19]:
                        eps = 1e-5
                        plus, minus = logits.copy(), logits.copy()
                        plus[k] += eps
                        minus[k] -= eps
                        a = decoder.numpy_decode(base[None], np.asarray([prev]), plus[None])['width_m'][0]
                        b = decoder.numpy_decode(base[None], np.asarray([prev]), minus[None])['width_m'][0]
                        fd.append(dict(id=r['actor_id'], input_knot=k, max_abs_derivative_difference=float(abs((a-b)/(2*eps)-jac[:, k]).max()),
                                       kink_count=int(ties.sum()), finite_difference_on_saved_logits_only=True))
    assert len(observed) == 516
    for i in old+new:
        r = rows[i]
        base, target, mask, prev = cache['base'][i], cache['teacher'][i].astype(np.float64), cache['mask'][i].astype(bool), float(cache['previous'][i])
        for model, q in [('RAW_CONTROL', .002+.040*base[:, 9]),
                         ('ZERO_F7_DECODER', decoder.numpy_decode(base[None], np.asarray([prev]), np.zeros((1, 40)))['width_m'][0])]:
            observed.append(dict(model=model, step=0, id=r['actor_id'], episode=r['episode'], phase=r['group'], family=r['family'],
                                 panel='ADDED12' if i >= 360 else 'ORIGINAL78', **metrics(q, target, mask, prev)))
    with (out/'ROWS.jsonl').open('x') as f:
        for row in observed:
            f.write(json.dumps(row)+'\n')
    with (out/'RECURRENT_SAVED_LOGIT_JACOBIANS.npz').open('xb') as f:
        np.savez_compressed(f, jacobian=np.asarray(jacobians))
    groups = defaultdict(list)
    for row in observed:
        groups[(row['model'], row['step'], row['panel'], row['phase'])].append(row)
    summaries = []
    keys = ['P10_supported_MAE_mm', 'suffix_supported_MAE_mm', 'P10_Huber5mm', 'suffix_Huber5mm',
            'prefix_contribution_to_old_Huber', 'suffix_contribution_to_old_Huber', 'P10_endpoint_error_mm',
            'prefix_strict_clip_fraction', 'P10_endpoint_all_early_logit_sensitivity_L1']
    for key, values in sorted(groups.items()):
        means = {k: float(np.mean([r[k] for r in values if r.get(k) is not None])) for k in keys if any(r.get(k) is not None for r in values)}
        summaries.append(dict(model=key[0], step=key[1], panel=key[2], phase=key[3], rows=len(values),
                              prefix_support=sum(r['prefix_support'] for r in values), suffix_support=sum(r['suffix_support'] for r in values),
                              exact_no_closure=sum(r['exact_no_closure'] for r in values), **means))
    b = [r for r in observed if r['model'] == 'F7_B' and r['step'] == 250 and r['phase'] == 'CLOSE']
    failed = [r for r in b if r['nonclosing_or_opening']]
    prefer_s = bool(failed and all(r['P10_endpoint_all_early_logit_sensitivity_L1'] <= 1e-12 for r in failed)
                    and np.mean([r['prefix_strict_clip_fraction'] for r in failed]) >= .8)
    prefer_p = bool(failed and np.mean([r['prefix_strict_clip_fraction'] for r in failed]) < .5 and
                    sum(r['suffix_contribution_to_old_Huber'] > r['prefix_contribution_to_old_Huber'] or
                        (r['early_prefix_suffix_gradient_cosine'] is not None and r['early_prefix_suffix_gradient_cosine'] < -.1)
                        for r in failed) >= len(failed)/2)
    decision = 'F8_S_CPU_MATH_PRIORITY_NOT_FORMAL_ADMISSION' if prefer_s else 'F8_P_PRIORITY_NOT_FORMAL_ADMISSION' if prefer_p else 'MIXED_AMBIGUOUS_NO_FORMAL_CHOICE'
    value = dict(status='V95_P10_SUFFIX_AND_FULL_RECURRENT_SAVED_LOGIT_DIAGNOSTIC_COMPLETE_NO_NEW_NETWORK',
                 input_cache_SHA256=sha(data/'CACHE.npz'), original78=78, new12=12, sealed_head_outputs=516,
                 baseline_rows=180, summaries=summaries, B250_nonclosing_CLOSE=failed, finite_differences=fd,
                 decision=decision, formal_training_admitted=False, source_SHA256=sha(Path(__file__)),
                 rows_SHA256=sha(out/'ROWS.jsonl'), jacobians_SHA256=sha(out/'RECURRENT_SAVED_LOGIT_JACOBIANS.npz'),
                 exact_saved_output_sources=file_sources, analytic_derivatives_not_neural_gradients=True,
                 no_claim_of_entire_network_zero_gradient_or_unique_cause=True,
                 original_scientific_gates_and_physical_safety_unchanged=True, new_network_calls=0, optimizer_updates=0, physics_ticks=0)
    write(out/'ACTUAL.json', value)
    print(json.dumps(dict(decision=decision, nonclosing_CLOSE=len(failed), strict_prefix=[r['prefix_strict_clip_fraction'] for r in failed],
                          endpoint_early_sensitivity=[r['P10_endpoint_all_early_logit_sensitivity_L1'] for r in failed],
                          max_fd_difference=max(x['max_abs_derivative_difference'] for x in fd), saved_outputs=516, new_network_calls=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
