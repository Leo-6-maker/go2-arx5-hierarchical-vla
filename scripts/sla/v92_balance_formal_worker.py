"""Prepared fresh-base balanced-progress250 worker; explicit formal allocation required."""
import argparse, json, os, threading, time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from v92_fast_worker import load_data, optimizer, save, digest_tree, append
from v92_progress import load_aux, make_inputs
from v92_progress_balance import make_update, TARGET_RATIO
from v92_perf_kernels import Prefetch
from v92_perf_r2_worker import clone, separate


def formal_step(out, compiled, p, f, o, e, inputs, evidence, step):
    import jax
    append(out / 'ACTUAL_VISITS.jsonl', dict(label='FORMAL_BALANCE', **evidence))
    effect = dict(logical_step=step, label='FORMAL_BALANCE', formal_updates=1,
                  engineering_updates=0, FM_backward=1, aux_group_backward=4, PID=os.getpid())
    append(out / 'OPTIMIZER_INVOCATIONS.jsonl', dict(kind='START', **effect))
    p, o, e, m = compiled(p, f, o, e, inputs); jax.block_until_ready((p, o, e, m))
    names = ['loss', 'FM', 'progress', 'FM_norm', 'auxiliary_norm', 'auxiliary_coefficient',
             'weighted_aux_FM_ratio', 'raw_aux_FM_cosine', 'combined_dot_FM',
             'actual_parameter_delta_FM_dot', 'actual_parameter_delta_aux_dot',
             'actual_parameter_delta_norm', 'gradient_norm', 'clip_multiplier']
    result = dict(kind='COMPLETE', **effect, **{k: float(m[k]) for k in names},
                  all_finite=bool(m['all_finite']), eligible=int(np.asarray(m['auxiliary']['valid']).sum()),
                  saturated=int(np.asarray(m['auxiliary']['saturated']).sum()),
                  group_gradient_norms={k: float(v) for k, v in m['group_gradient_norms'].items()})
    append(out / 'OPTIMIZER_INVOCATIONS.jsonl', result)
    assert result['all_finite'] and result['eligible'] == 16
    assert result['FM_norm'] > 0 and result['auxiliary_norm'] > 0
    assert result['weighted_aux_FM_ratio'] <= TARGET_RATIO + 5e-6
    assert result['combined_dot_FM'] > 0 and 0 < result['auxiliary_coefficient'] <= 1
    print('BALANCE_FORMAL_REAL_UPDATE', json.dumps(result), flush=True)
    return p, o, e


def run(root, out):
    import jax
    from hopper_pbs import native
    from v91_sla_single_task import init_official
    from v92_perf_worker import model_telemetry
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    assert os.getuid() == 22182 and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    assert 'H200' in jax.devices()[0].device_kind
    job = native(os.environ['PBS_JOBID'])
    assert job['job_state'] == 'R' and job['Job_Owner'].split('@')[0] == 'e1192548'
    binding = out / 'BINDING.json'; b = json.loads(binding.read_bytes()); bsha = sha(binding)
    assert b['scope'] == 'F5_BALANCE_FRESH_OFFICIAL_FORMAL250_NO_NATIVE'
    assert b['start_step'] == 0 and b['end_step'] == 250 and b['formal_updates_max'] == 250
    assert b['budget_seconds'] == 3600 and time.time() + 3600 < 1796445712
    allocation = Path(b['allocation']['path'])
    assert sha(allocation) == b['allocation']['SHA256']
    grant = json.loads(allocation.read_bytes())
    assert grant['status'] == 'USER_APPROVED_F5_BALANCE_FORMAL250_OFFLINE96_REALLOCATION'
    assert grant['formal_updates_max'] == 250 and grant['offline_calls_max'] == 96
    assert grant['original_fallback_Control250_reallocated_to_balance'] and grant['physics_ticks'] == 0
    qpath = root / 'F5-BALANCE-ENGINEERING-01/QUALIFICATION.json'
    assert sha(qpath) == b['qualification_SHA256']
    q = json.loads(qpath.read_bytes())
    assert q['actual_engineering_updates'] == 6 and all(q['cold_checks'].values())
    assert q['actual_ratio_cap'] == TARGET_RATIO == .25
    assert sha(Path(__import__('v92_progress_balance').__file__)) == 'f8093fd8e123601e2d0fab48a462971d67aefc6ded6f1d1a761af4ecb794c1ca'
    jax.config.update('jax_default_matmul_precision', None)
    jax.config.update('jax_compilation_cache_dir', str(out / 'PRIVATE_JAX_CACHE'))
    start = time.monotonic(); data = load_data(root); aux = load_aux(root); tx = optimizer()
    statistics = json.loads((root / 'F0/PACKAGE/STATISTICS.json').read_bytes())['roles']['actions']
    quantiles = Quantiles(statistics['q01'], statistics['q99'])
    stop = threading.Event(); watch = threading.Thread(target=model_telemetry, args=(out, stop), daemon=True)
    watch.start(); pipe = None
    try:
        asset = json.loads((root / 'ASSET_SITE_READY.json').read_bytes())
        identity = dict(repo='haofuly/SLA_base', revision='5bbdf3012ab643554aa2eb83ddeae9ace3dce476',
                        verified_destination_root=asset['model_root'])
        graph, p, f, ancestry = init_official(Path(asset['model_root']) / 'params', identity)
        previous = json.loads((root / 'F5-BALANCE-ENGINEERING-01/GPU_STARTED.json').read_bytes())
        assert digest_tree(p) == previous['initial_parameters'] and digest_tree(f) == previous['frozen']
        write(out / 'INITIALIZATION.json', ancestry)
        p = clone(p); o = clone(tx.init(p)); e = clone(p); separate(p, o, e, f)
        write(out / 'GPU_STARTED.json', dict(job=os.environ['PBS_JOBID'], PID=os.getpid(),
            initial_parameters=previous['initial_parameters'], frozen=previous['frozen'],
            fresh_official_base_new_Adam_EMA=True, engineering_or_failed_weights_loaded=False,
            target_gradient_ratio=TARGET_RATIO, formal_updates=0, memory_stats=jax.devices()[0].memory_stats()))
        save(out / 'STEP0000', graph, p, f, o, e, 0, bsha)
        pipe = Prefetch(data, range(250), depth=2)
        fn = make_update(graph, tx, quantiles); compiled = None; times = []
        for logical in range(250):
            clock = time.monotonic(); index, payload, rows = next(pipe); assert index == logical
            inputs, evidence = make_inputs(data, aux, logical, (payload, rows))
            if compiled is None:
                started = time.monotonic(); compiled = fn.lower(p, f, o, e, inputs).compile()
                memory = compiled.memory_analysis(); device = jax.devices()[0].memory_stats()
                bound = device['bytes_in_use'] + memory.temp_size_in_bytes + memory.output_size_in_bytes - memory.alias_size_in_bytes
                write(out / 'COMPILE.json', dict(seconds=time.monotonic()-started, memory_bound=bound, memory_limit=device['bytes_limit']))
                assert bound <= device['bytes_limit']; clock = time.monotonic()
            p, o, e = formal_step(out, compiled, p, f, o, e, inputs, evidence, logical)
            times.append(time.monotonic()-clock)
            append(out / 'PERFORMANCE.jsonl', dict(logical_step=logical, seconds=times[-1], first_excludes_compile=logical == 0,
                includes_other_steps='PREFETCH_WAIT_H2D_PREPROCESS_FULL_UPDATE_FINITE_AND_LOG', checkpoint_save_excluded=True))
            del inputs, payload, rows
            if logical + 1 in [100, 250]:
                assert digest_tree(f) == previous['frozen']
                seal = save(out / f'STEP{logical+1:04d}', graph, p, f, o, e, logical+1, bsha, frozen_reference=out / 'STEP0000')
                write(out / f'STEP{logical+1:04d}_SEALED.json', dict(job=os.environ['PBS_JOBID'], step=logical+1,
                    checkpoint_SHA256=seal, actual_formal_updates=logical+1, actual_FM_visits=64*(logical+1),
                    auxiliary_trajectory_visits=16*(logical+1), frozen_bytes_unchanged=True, raw_EMA_Adam_complete=True))
        ledger = [json.loads(x) for x in (out / 'OPTIMIZER_INVOCATIONS.jsonl').read_text().splitlines()]
        assert sum(x['kind'] == 'START' for x in ledger) == sum(x['kind'] == 'COMPLETE' for x in ledger) == 250
        write(out / 'TERMINAL.json', dict(status='BALANCED_PROGRESS_FORMAL250_COMPLETE_SCIENCE_EVALUATION_PENDING',
            job=os.environ['PBS_JOBID'], actual_formal_updates=250, actual_FM_visits=16000, auxiliary_trajectory_visits=4000,
            checkpoint_SHA256=sha(out / 'STEP0250/COMPLETE.json'), fresh_official_base_new_Adam_EMA=True,
            end_to_end_median_s=float(np.median(times[1:])), wall_seconds=time.monotonic()-start,
            native_admitted=False, automatic_continuation=False, physics_ticks=0))
    finally:
        if pipe is not None: pipe.close()
        stop.set(); watch.join(timeout=3)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path); p.add_argument('out', type=Path)
    args = p.parse_args()
    try: run(args.root, args.out)
    except BaseException as exc:
        if args.out.exists() and not (args.out / 'FAILURE.json').exists():
            write(args.out / 'FAILURE.json', dict(error_type=type(exc).__name__, error=str(exc),
                preserve_actual_update_START_COMPLETE=True, no_automatic_retry=True, physics_ticks=0))
        raise
