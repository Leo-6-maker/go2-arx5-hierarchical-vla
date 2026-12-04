"""Eight prelocked frozen forwards on archived TRAIN observations, no World."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from v97_f9_dataset_contract import read, sha, pinned
from v911_study import write


def distance(a, b):
    from scripts.pi0292.eval_contract import matrix10
    from scipy.spatial.transform import Rotation
    x, y = matrix10(a), matrix10(b)
    mm = 1000*np.linalg.norm(x[:, :3, 3]-y[:, :3, 3], axis=1)
    deg = np.rad2deg(Rotation.from_matrix(
        x[:, :3, :3]@np.swapaxes(y[:, :3, :3], -1, -2)).magnitude())
    jaw = 40*np.abs(a[:, 9]-b[:, 9])
    return dict(TCP_RMS_mm=float(np.sqrt(np.mean(mm**2))),
                TCP_max_mm=float(mm.max()), SO3_max_deg=float(deg.max()),
                jaw_RMS_mm=float(np.sqrt(np.mean(jaw**2))), jaw_max_mm=float(jaw.max()))


def run(root):
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_diag_eval import GPU, LOCK
    import v913_evaluate as counter
    out = root/'V914/NOISE_OBSERVATION_CROSS_01'
    scope = read(out/'PRESPEC.json')
    binding = read(out/'EXECUTION_BINDING.json')
    assert binding['source_SHA256'] == sha(Path(__file__))
    assert binding['prespec_SHA256'] == sha(out/'PRESPEC.json')
    pinned(scope['authority']); pinned(scope['identity'])
    assert scope['max_composite_calls'] == 8 and scope['max_components'] == 24
    assert scope['new_Worlds'] == scope['new_optimizer_updates'] == scope['new_physics_ticks'] == 0
    assert os.getuid() == 2009 and time.time() < 1796445712
    assert os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] == '.50'
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'
    assert not (out/'STARTED.json').exists()
    counter.ROLE = scope['role']
    prior = counter.events(root)
    assert not any(x['role'] == scope['role'] for x in prior)
    assert sum(x['kind'] == 'START' and x['role'].startswith('DIAG_') for x in prior)+24 <= 512
    assert sum(x['kind'] == 'START' for x in prior)+24 <= 3104
    for value in scope['behavior'].values():
        if isinstance(value, dict) and set(value) == {'path', 'sha256'}: pinned(value)
    for cell in scope['cells']:
        pinned(cell['input']); pinned(cell['request'])
        if cell['diagonal_historical_output']: pinned(cell['diagonal_historical_output'])
    with closing(OwnerLock(LOCK)):
        admission = check_gpu(GPU, scope['allocator_limit_bytes'], scope['host_minimum_bytes'])
        write(out/'STARTED.json', dict(epoch=time.time(), pid=os.getpid(), admission=admission,
              binding_SHA256=sha(out/'EXECUTION_BINDING.json'), zero_Worlds=True))
        started = time.monotonic()
        try:
            import jax
            from flax import nnx
            from openpi.models import pi0
            from v91_sla_single_task import config
            import v92_provider
            from v92_provider import Provider, actor_observation
            from f6_gripper_head import make_prefix_extractor, features
            from f6_head_train import restore
            import f7_bounded_decoder as jaw
            assert jax.default_backend() == 'gpu' and not jax.config.jax_enable_x64
            assert sha(Path(v92_provider.__file__)) == binding['provider_SHA256']
            behavior = scope['behavior']
            assert sha(Path(jaw.__file__)) == behavior['decoder_SHA256']
            checkpoint = pinned(behavior['Control_inference']).parent
            assets = root/'F0/PACKAGE'
            transfer = read(checkpoint/'TRANSFER_ACTUAL.json')
            model = Provider(checkpoint, inference_sha256=transfer['inference_sha256'],
                statistics=assets/'STATISTICS.json', statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model', tokenizer_sha256=sha(assets/'tokenizer.model'),
                stream_arrays=True)
            graph = {}
            def shape(key):
                m = pi0.Pi0(config(), rngs=nnx.Rngs(key))
                g, state = nnx.split(m); graph['value'] = g
                return state
            jax.eval_shape(shape, jax.random.PRNGKey(529910))
            prefix = make_prefix_extractor(graph['value'])
            hb = pinned(behavior['head_binding'])
            (params, _), step = restore(hb.parent/'STEP0250', sha(hb)); assert step == 250
            rows, outputs = [], {}
            for cell in scope['cells']:
                assert time.monotonic()-started < 850
                request = read(pinned(cell['request']))
                with np.load(pinned(cell['input'])) as f: v = {k: f[k].copy() for k in f.files}
                previous = request['previous_reference']['width_m']
                generated = counter.call(root, 0, cell['id'], 'BASE_CONTROL250', lambda: model.predict(
                    v['state_eef10'], [v['body_rgb'], v['wrist_rgb']], request['language'],
                    v['T_policy_from_mount'], noise_id=cell['actual_noise_key']-2026111200,
                    previous_reference=request['previous_reference']))
                assert generated['actual_noise_sha256'] == cell['actual_noise_SHA256']
                obs, _ = actor_observation(v['state_eef10'], [v['body_rgb'], v['wrist_rgb']],
                    request['language'], v['T_policy_from_mount'], model.statistics, model.tokenizer, model.resize)
                h = np.asarray(counter.call(root, 0, cell['id'], 'PREFIX_CONTROL250',
                    lambda: prefix(model.active, model.frozen, obs)))
                x = np.array(features(h, generated['normalized'], obs.state[..., :7],
                    np.zeros((1, 1), np.float32)), copy=True)
                x[:, -1] = np.float32((previous-.022)/.020)
                logits = np.asarray(counter.call(root, 0, cell['id'], 'F7B_JAW',
                    lambda: jaw.head_logits(params, x)))
                physical = jaw.numpy_decode(generated['physical_H40'][None],
                    np.array([previous], np.float64), logits)['physical_H40'][0]
                assert np.isfinite(physical).all() and np.array_equal(physical[:, :9], generated['physical_H40'][:, :9])
                p = out/(cell['id']+'.npz')
                with p.open('xb') as f: np.savez_compressed(f, physical_H40=physical,
                    base=generated['physical_H40'], normalized=generated['normalized'], prefix=h, features=x, logits=logits)
                row = {k: cell[k] for k in ['id', 'window_query', 'observation_id', 'noise_source_id', 'actual_noise_key', 'actual_noise_SHA256']}
                width = 2+40*physical[:, 9]
                row.update(output_SHA256=sha(p), raw_H40_width_min_mm=float(width.min()),
                           raw_P10_width_min_mm=float(width[:10].min()), previous_reference_width_mm=previous*1000,
                           motion_component_unchanged_by_jaw_head=True)
                if cell['diagonal_historical_output']:
                    with np.load(pinned(cell['diagonal_historical_output'])) as f: expected = f['physical_H40']
                    d = distance(physical, expected)
                    row['diagonal_original_parity'] = dict(**d,
                        pass_original_tolerances=bool(d['TCP_max_mm'] <= .1 and d['SO3_max_deg'] <= .1 and d['jaw_max_mm'] <= .05))
                rows.append(row); outputs[(cell['window_query'], cell['observation_id'], cell['noise_source_id'])] = physical
                write(out/(cell['id']+'.json'), row)
                print('CELL_COMPLETE', cell['id'], flush=True)
            contrasts = []
            for q in [0, 60]:
                for factor, held in [('NOISE', 'OBSERVATION'), ('OBSERVATION', 'NOISE')]:
                    for level in ['HISTORICAL_SUCCESS', 'CURRENT_FAILURE']:
                        a = (q, level, 'HISTORICAL_SUCCESS') if factor == 'NOISE' else (q, 'HISTORICAL_SUCCESS', level)
                        b = (q, level, 'CURRENT_FAILURE') if factor == 'NOISE' else (q, 'CURRENT_FAILURE', level)
                        contrasts.append(dict(window_query=q, varied_factor=factor, held_factor=held,
                            held_level=level, H40=distance(outputs[a], outputs[b]),
                            P10=distance(outputs[a][:10], outputs[b][:10])))
            memory = jax.devices()[0].memory_stats()
            actual = dict(status='COMPLETE', rows=rows, within_current_pipeline_contrasts=contrasts,
                epoch=time.time(), seconds=time.monotonic()-started,
                device_memory=memory, process_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                components_START=24, components_COMPLETE=24, actual_noise_all_exact=True,
                physics_ticks=0, Worlds=0, optimizer_updates=0, archived_TRAIN_only=True,
                original_diagonal_parity_reported_not_assumed=True,
                not_a_closed_loop_counterfactual_or_new_success=True,
                source_SHA256=sha(Path(__file__)), prespec_SHA256=sha(out/'PRESPEC.json'))
            write(out/'ACTUAL.json', actual)
            print('EIGHT_CELLS_COMPLETE', flush=True)
        except BaseException as error:
            write(out/'FAILURE.json', dict(type=type(error).__name__, error=str(error), epoch=time.time(),
                actual_counter_preserved=True, no_automatic_retry=True, Worlds=0, optimizer_updates=0))
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
