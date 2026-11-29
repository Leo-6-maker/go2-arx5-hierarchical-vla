"""Prepared candidate-only24 panel; reuse original Provider/scorer and GPU owner."""
import argparse, json, os, time
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from v92_diag_eval import GPU, LOCK, score, append
from v92_progress_eval import progress_metrics


def run(root, panel, step):
    import jax
    from scripts.pi0292.durable import OwnerLock
    from v92_shared_resource import check
    from v92_provider import Provider
    assert os.getuid() == 2009 and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    assert panel in ['FIXED', 'EXTRA'] and step in [100, 250]
    allocation = root / 'F5_BALANCE_FORMAL_ALLOCATION_ACTUAL.json'
    granted = json.loads(allocation.read_bytes())
    assert granted['status'] == 'USER_APPROVED_F5_BALANCE_FORMAL250_OFFLINE96_REALLOCATION'
    assert granted['offline_calls_max'] == 96 and granted['physics_ticks'] == 0
    authority = root / f'F5_BALANCE_{panel}_{step:04d}_AUTHORITY.json'
    a = json.loads(authority.read_bytes())
    assert a['allocation_SHA256'] == sha(allocation) and a['maximum_new_calls'] == 24
    assert a['offline_attempts_before'] + 24 <= 1800
    folder = root / ('F3_DIAG24_PACKETS' if panel == 'FIXED' else 'F5_EXTRA24_PACKETS')
    manifest = folder / 'ACTOR_MANIFEST.json'; context = folder / 'SCORING_CONTEXT.private.json'
    actors = json.loads(manifest.read_bytes())['packets']; contexts = json.loads(context.read_bytes())
    assert contexts['actor_manifest_sha256'] == sha(manifest) and len(actors) == len(contexts['rows']) == 24
    checkpoint = root / f'F5_BALANCE_STEP{step:04d}_STAGING'
    transfer = json.loads((checkpoint / 'TRANSFER_ACTUAL.json').read_bytes())
    assert transfer['files'] == 63 and transfer['step'] == step
    out = root / f'F5_BALANCE_{panel}_STEP{step:04d}_01'
    assert not out.exists(), 'Reconcile existing or unknown model START; no retry'
    with closing(OwnerLock(LOCK)):
        resources = check(root, GPU, Path(__import__('v92_provider').__file__))
        assert jax.default_backend() == 'gpu' and len(jax.devices()) == 1
        out.mkdir(mode=0o700)
        write(out / 'INTENT.json', dict(role='BALANCE', panel=panel, step=step, max_new_calls=24,
            authority_SHA256=sha(authority), actor_manifest_SHA256=sha(manifest), scoring_context_SHA256=sha(context),
            provider_SHA256=sha(Path(__import__('v92_provider').__file__)), resources=resources,
            raw_original_G40_no_Governor=True, raw_not_EMA=True, native_admitted=False))
        try:
            assets = root / 'F0/PACKAGE'; clock = time.monotonic()
            model = Provider(checkpoint, inference_sha256=transfer['inference_sha256'],
                statistics=assets / 'STATISTICS.json', statistics_sha256=sha(assets / 'STATISTICS.json'),
                tokenizer=assets / 'tokenizer.model', tokenizer_sha256=sha(assets / 'tokenizer.model'), stream_arrays=True)
            write(out / 'LOAD_ACTUAL.json', dict(identity=model.identity, seconds=time.monotonic()-clock))
            results = []
            for actor, label in zip(actors, contexts['rows'], strict=True):
                assert actor['id'] == label['id']; packet = folder / actor['file']; assert sha(packet) == actor['sha256']
                with np.load(packet, allow_pickle=False) as f: values = {k: f[k] for k in f.files}
                assert set(values) == {'state_eef10', 'body_rgb', 'wrist_rgb', 'T_policy_from_mount'}
                append(out / 'MODEL_CALLS.jsonl', dict(kind='START', id=actor['id'], packet_SHA256=actor['sha256']))
                value = model.predict(values['state_eef10'], [values['body_rgb'], values['wrist_rgb']], actor['prompt'],
                    values['T_policy_from_mount'], noise_id=actor['noise_id'], previous_reference=actor['previous_reference'])
                action = value['physical_H40']; assert action.shape == (40, 10) and np.isfinite(action).all()
                saved = out / (actor['id'] + '.npz')
                with saved.open('xb') as f: np.savez(f, physical_H40=action, normalized=value['normalized'])
                append(out / 'MODEL_CALLS.jsonl', dict(kind='COMPLETE', id=actor['id'],
                    actual_noise_SHA256=value['actual_noise_sha256'], output_SHA256=sha(saved)))
                row = dict(id=actor['id'], group=label['group'], phase=label['phase'], family=label['family'], episode=label['episode'],
                    packet_sha256=actor['sha256'], actual_noise_sha256=value['actual_noise_sha256'], output_sha256=sha(saved),
                    metrics=score(action, values, label, actor['previous_reference']),
                    consumption_aware_progress=progress_metrics(action, label, actor['previous_reference']))
                results.append(row); write(out / (actor['id'] + '.json'), row)
            write(out / 'ACTUAL.json', dict(status='BALANCE_LOCKED24_TRAIN_RAW_MECHANISM_COMPLETE_NOT_NATIVE',
                role='BALANCE', panel=panel, step=step, rows=results, actual_model_calls=24,
                actual_inference_sha256=transfer['inference_sha256'], source_SHA256=sha(Path(__file__)),
                raw_original40_and_complete_nonjaw_gates=True, optimizer_updates=0, physics_ticks=0, native_attempts=0))
        except BaseException as exc:
            write(out / 'FAILURE.json', dict(error_type=type(exc).__name__, error=str(exc),
                model_START_unknown_not_zero_or_replayed=True, optimizer_updates=0, physics_ticks=0)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('panel', choices=['FIXED', 'EXTRA']); p.add_argument('step', type=int, choices=[100, 250])
    run(**vars(p.parse_args()))
