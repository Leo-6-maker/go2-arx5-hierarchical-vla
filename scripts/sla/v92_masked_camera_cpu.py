"""Check pinned attention masks/positions on real sealed rows, without a model.

This establishes only the structural prerequisite for a future camera-token
optimization. It does not qualify full-model actions, gradients or throughput.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, output):
    import jax, jax.numpy as jnp
    from openpi.models.pi0 import make_attn_mask
    import openpi.models.pi0 as module
    assert jax.default_backend() == 'cpu'
    package = root / 'F0' / 'PACKAGE'
    manifest = json.loads((root / 'F0/ACTUAL.json').read_text())['manifest_files']
    for name in ('IMAGES.json', 'token_masks.npy', 'DIAG24.json'):
        row = next(x for x in manifest if x['file'] == name)
        assert sha(package / name) == row['sha256']
    slots = json.loads((package / 'IMAGES.json').read_text())['slots']
    masks = np.load(package / 'token_masks.npy', mmap_mode='r', allow_pickle=False)
    diag = json.loads((package / 'DIAG24.json').read_text())
    # Use actual sealed diagnostic row IDs, not an invented text-length model.
    rows = diag['rows'] if isinstance(diag, dict) else diag
    indices = [x['local_row'] for x in rows]
    image_mask = np.concatenate([np.full(256, x['active'], bool) for x in slots.values()])
    keep_image = np.concatenate([np.full(256, x['active'], bool) for x in slots.values()])
    assert len(slots) == 3 and sum(x['active'] for x in slots.values()) == 2
    mask_fn = jax.jit(make_attn_mask)
    checks = []
    for index in indices:
        for dropped in (0, 1):
            text = np.asarray(masks[dropped, index], bool)
            valid = np.concatenate((image_mask, text, np.ones(40, bool)))[None]
            ar = np.zeros(valid.shape[1], bool); ar[-40] = True
            keep = np.concatenate((keep_image, np.ones(len(text) + 40, bool)))
            positions = np.cumsum(valid, axis=1) - 1
            reduced_positions = np.cumsum(valid[:, keep], axis=1) - 1
            full = np.asarray(mask_fn(jnp.asarray(valid), jnp.asarray(ar)))
            reduced = np.asarray(mask_fn(jnp.asarray(valid[:, keep]), jnp.asarray(ar[keep])))
            assert np.array_equal(positions[:, keep], reduced_positions)
            assert np.array_equal(full[:, keep][:, :, keep], reduced)
            assert not valid[:, ~keep].any()
            checks.append(dict(local_row=int(index), state_token_dropped=bool(dropped),
                               full_tokens=int(valid.shape[1]), reduced_tokens=int(keep.sum()),
                               retained_position_and_mask_exact=True))
    result = dict(status='REAL24_BOTH_STATE_DROPOUT_MASK_POSITION_SUBMATRICES_EXACT_CPU_ONLY',
                  cases=len(checks), checks=checks, removed_camera_names=[k for k,v in slots.items() if not v['active']],
                  input_SHA256={x: sha(package / x) for x in ('IMAGES.json','token_masks.npy','DIAG24.json')},
                  pinned_pi0_source_SHA256=sha(Path(module.__file__)),
                  actual_neural_calls=0, optimizer_updates=0, physics_ticks=0,
                  full_model_gradient_action_parity='NOT_RUN', GPU_throughput='NOT_RUN',
                  original_preprocessing_RNG_must_be_retained=True,
                  invalid_query_hidden_outputs_not_claimed_equal=True,
                  training_or_deployment_change_allowed=False,
                  code_SHA256=sha(Path(__file__)))
    with output.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status','cases','removed_camera_names')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('output', type=Path)
    run(**vars(p.parse_args()))
