"""Six finite engineering applies for batch-gradient balance and cold recovery."""
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from v92_fast_worker import append, load_data, optimizer, save, restore, digest_tree
from v92_perf_r2_worker import clone, separate
from v92_progress import load_aux, make_inputs
from v92_progress_balance import make_update, TARGET_RATIO
from v92_progress_qualification import compile_bound


def apply(out, compiled, p, f, o, e, inputs, evidence, logical, label):
    import jax
    append(out / 'ACTUAL_VISITS.jsonl', dict(label=label, **evidence))
    effect = dict(label=label, logical_step=logical, FM_backward=1, aux_group_backward=4,
                  optimizer_updates=1, PID=os.getpid())
    append(out / 'OPTIMIZER_INVOCATIONS.jsonl', dict(kind='START', **effect))
    start = time.monotonic()
    p, o, e, m = compiled(p, f, o, e, inputs)
    jax.block_until_ready((p, o, e, m))
    names = ['loss', 'FM', 'progress', 'FM_norm', 'auxiliary_norm', 'auxiliary_coefficient',
             'weighted_aux_FM_ratio', 'raw_aux_FM_cosine', 'combined_dot_FM',
             'actual_parameter_delta_FM_dot', 'actual_parameter_delta_aux_dot',
             'actual_parameter_delta_norm', 'gradient_norm', 'clip_multiplier']
    row = dict(kind='COMPLETE', **effect, **{k: float(m[k]) for k in names},
               all_finite=bool(m['all_finite']),
               group_gradient_norms={k: float(v) for k, v in m['group_gradient_norms'].items()},
               eligible=int(np.asarray(m['auxiliary']['valid']).sum()),
               saturated=int(np.asarray(m['auxiliary']['saturated']).sum()),
               wall_seconds=time.monotonic() - start)
    # Record a returned apply even if a subsequent technical check rejects it.
    append(out / 'OPTIMIZER_INVOCATIONS.jsonl', row)
    print('F5_BALANCE_REAL_ENGINEERING_UPDATE', json.dumps(row), flush=True)
    assert row['all_finite'] and row['eligible'] == 16
    assert row['FM_norm'] > 0 and row['auxiliary_norm'] > 0
    assert row['weighted_aux_FM_ratio'] <= TARGET_RATIO + 5e-6
    assert row['combined_dot_FM'] > 0 and 0 < row['auxiliary_coefficient'] <= 1
    assert all(x > 0 for x in row['group_gradient_norms'].values())
    return p, o, e, row


def run(root, out, mode):
    import jax
    from hopper_pbs import native
    from v91_sla_single_task import init_official
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    assert os.getuid() == 22182 and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    assert 'H200' in jax.devices()[0].device_kind
    pbs = native(os.environ['PBS_JOBID'])
    assert pbs['job_state'] == 'R' and pbs['Job_Owner'].split('@')[0] == 'e1192548'
    b = json.loads((out / 'BINDING.json').read_bytes()); bsha = sha(out / 'BINDING.json')
    assert b['scope'] == 'F5_BALANCE_ENGINEERING_ONLY6_APPLIES_NO_FORMAL_AUTHORITY'
    assert b['engineering_updates_max'] == 6 and b['formal_updates'] == 0
    jax.config.update('jax_default_matmul_precision', None)
    jax.config.update('jax_compilation_cache_dir', str(out / 'PRIVATE_JAX_CACHE'))
    data, aux = load_data(root), load_aux(root)
    inputs = [make_inputs(data, aux, s) for s in range(5)]
    stats = json.loads((root / 'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions']
    quantiles = Quantiles(stats['q01'], stats['q99']); tx = optimizer()
    if mode == 'cold':
        graph, state, _ = restore(out / 'STEP0004', bsha)
        expected = json.loads((out / 'NEXT_WITNESS.json').read_bytes())
        separate(state['parameters'], state['optimizer'], state['ema'], state['frozen'])
        fn = make_update(graph, tx, quantiles)
        p, o, e, result = apply(out, fn, state['parameters'], state['frozen'], state['optimizer'], state['ema'],
                                *inputs[4], 4, 'COLD_NEXT')
        checks = dict(parameters=digest_tree(p) == expected['parameters'],
                      optimizer=digest_tree(o) == expected['optimizer'], EMA=digest_tree(e) == expected['EMA'],
                      frozen=digest_tree(state['frozen']) == expected['frozen'],
                      loss=result['loss'] == expected['loss'],
                      coefficient=result['auxiliary_coefficient'] == expected['coefficient'])
        assert all(checks.values()), checks
        rows = [json.loads(x) for x in (out / 'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        complete = [x for x in rows if x['kind'] == 'COMPLETE']
        assert len(complete) == sum(x['kind'] == 'START' for x in rows) == 6
        write(out / 'QUALIFICATION.json', dict(
            status='F5_DYNAMIC_GRADIENT_BALANCE6_ENGINEERING_APPLIES_AND_COLD_PASS_NOT_SCIENCE',
            job=os.environ['PBS_JOBID'], actual_engineering_updates=6,
            engineering_forward_backward_model_calls=30, formal_updates=0, offline_diagnostic_calls_added=0,
            actual_FM_visits=384, aux_trajectory_visits=96,
            cold_checks=checks, all_finite=True, actual_ratio_cap=TARGET_RATIO,
            maximum_observed_weighted_ratio=max(x['weighted_aux_FM_ratio'] for x in complete),
            engineering_weights_never_formal_or_native_parent=True,
            no_formal_training_or_native_or_new_arm_release=True,
            original_FM_sampler_data_codec_masks_LR_optimizer_freeze=True,
            original_F5_lambda1_negative_preserved=True, physics_ticks=0))
        print('F5_BALANCE_FINITE_QUALIFICATION_COMPLETE', flush=True)
        return
    asset = json.loads((root / 'ASSET_SITE_READY.json').read_bytes())
    identity = dict(repo='haofuly/SLA_base', revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
                    verified_destination_root=asset['model_root'])
    graph, p0, f, ancestry = init_official(Path(asset['model_root']) / 'params', identity)
    initial, frozen = digest_tree(p0), digest_tree(f)
    prior = json.loads((root / 'F5-PROGRESS-QUALIFICATION-01/GPU_STARTED.json').read_bytes())
    assert initial == prior['initial_parameters'] and frozen == prior['frozen']
    write(out / 'GPU_STARTED.json', dict(job=os.environ['PBS_JOBID'], initial_parameters=initial,
        frozen=frozen, ancestry=ancestry, fresh_Adam_EMA=True, device=str(jax.devices()[0]),
        memory_stats=jax.devices()[0].memory_stats(), source_SHA256=sha(Path(__file__))))
    p = clone(p0); o = clone(tx.init(p)); e = clone(p0); del p0; gc.collect()
    separate(p, o, e, f)
    fn = make_update(graph, tx, quantiles)
    fn = compile_bound(fn, p, f, o, e, inputs[0][0], out / 'COMPILE.json')
    for s in range(4):
        p, o, e, _ = apply(out, fn, p, f, o, e, *inputs[s], s, 'CONSECUTIVE_ENGINEERING')
    assert digest_tree(f) == frozen
    save(out / 'STEP0004', graph, p, f, o, e, 4, bsha)
    p, o, e, result = apply(out, fn, p, f, o, e, *inputs[4], 4, 'REFERENCE_NEXT')
    write(out / 'NEXT_WITNESS.json', dict(parameters=digest_tree(p), optimizer=digest_tree(o),
        EMA=digest_tree(e), loss=result['loss'], coefficient=result['auxiliary_coefficient'], frozen=frozen))
    os.execv(sys.executable, [sys.executable, '-Bu', str(Path(__file__)), 'cold', str(root), str(out)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run', 'cold'])
    parser.add_argument('root', type=Path); parser.add_argument('out', type=Path)
    args = parser.parse_args()
    try:
        run(args.root, args.out, args.mode)
    except BaseException as exc:
        if args.out.exists() and not (args.out / 'FAILURE.json').exists():
            write(args.out / 'FAILURE.json', dict(error_type=type(exc).__name__, error=str(exc),
                preserve_actual_apply_START_COMPLETE=True, max_engineering_updates=6,
                no_automatic_retry=True, formal_updates=0, physics_ticks=0))
        raise
