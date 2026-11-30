"""Zero-network CUDA noise and full native-interpreter preflight for a fixed V94 round."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from v94_r4_experience_prepare import read, ref, sha, write
from v94_r4_experience_native import entry, validate_registration, validate_case, TEMPLATE_CASE, ORIGINAL


def noise(root, round_index):
    import jax
    import numpy as np
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    spec = read(out/'worker/PROPOSED_SPEC.json')
    reg = read(out/'COMPARISON.json')
    validate_registration(reg)
    target = out/'CUDA_NOISE.json'
    assert not target.exists() and not (out/'control/LEASE.json').exists()
    assert jax.default_backend() == 'gpu' and len(jax.local_devices()) == 1
    assert not jax.config.jax_enable_x64
    # Original .75 native profile; do not silently substitute the newer offline pool.
    assert os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] == str(spec['JAX_memory_fraction']) == '0.75'
    site = read(ORIGINAL/'worker/SITE.json')
    with closing(OwnerLock(Path(spec['neural_owner_lock']))):
        resources = check_gpu(spec['GPU_uuid'], spec['allocator_limit_bytes']+site['GPU_headroom_bytes'], 36*1024**3)
        clock = time.monotonic()
        bank = read(Path(read(ORIGINAL/'worker/EXECUTION_SPEC.json')['sample_noise']['path']))
        def fingerprint(seed):
            sample = jax.random.normal(jax.random.PRNGKey(seed), (1, 40, 32), dtype=np.float32)
            return hashlib.sha256(np.asarray(sample).tobytes()).hexdigest()
        sentinels = [bank['tensors'][i] for i in [0, len(bank['tensors'])//2, -1]]
        assert all(fingerprint(x['noise_id']) == x['gpu_sha256'] for x in sentinels)
        previous_ids = {x['noise_id'] for x in bank['tensors']}
        previous_hashes = {x['gpu_sha256'] for x in bank['tensors']}
        rows = []
        for card in reg['schedule']:
            for query in range(120):
                seed = (card['policy_seed']+query) % 2**31
                digest = fingerprint(seed)
                assert seed not in previous_ids and digest not in previous_hashes
                previous_ids.add(seed)
                previous_hashes.add(digest)
                rows.append(dict(case=card['id'], query=query, noise_id=seed, gpu_sha256=digest))
        assert len(rows) == 1440
        write(target, dict(plan=reg['plan'], split='TRAIN_RECAP_DIAGNOSTIC', roster=reg['v94_roster'],
                           round=round_index, tensors=rows, sampler_sentinels=3, zero_network_calls=True,
                           model_forwards=0, optimizer_updates=0, native_ticks=0,
                           measured_GPU_seconds=time.monotonic()-clock, resource_actual=resources))
        print(json.dumps(dict(status='CUDA_NOISE1440_AND_THREE_OLD_SENTINELS_PASS', zero_network_calls=True)))


def bind(root, round_index):
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    reg = read(out/'COMPARISON.json')
    validate_registration(reg)
    m = entry()
    old = read(TEMPLATE_CASE)
    worker = read(out/'worker/PROPOSED_SPEC.json')
    noise_path = out/'CUDA_NOISE.json'
    assert read(noise_path)['zero_network_calls']
    worker['sample_noise'] = ref(noise_path)
    final_worker = out/'worker/PREPARED_SPEC.json'
    assert not final_worker.exists()
    write(final_worker, worker)
    parent = read(out/'PROPOSED_PARENT.json')
    parent['resident_server_spec'] = ref(final_worker)
    write(out/'PREPARED_PARENT.json', parent)
    cases = []
    for row in reg['schedule']:
        folder = out/row['id']
        spec = read(folder/'PROPOSED_SPEC.json')
        spec['resident_server_spec'] = ref(final_worker)
        spec['terminal_fence_path'] = '/dev/shm/v94-CPU-PREFLIGHT-ONLY/terminal'
        p = folder/'PREFLIGHT_SPEC.json'
        write(p, spec)
        validate_case(spec, reg, row, old)
        cases.append(dict(id=row['id'], spec=ref(p)))
    write(out/'PREPARED_ENTRY.json', dict(cases=cases, worker=ref(final_worker), parent=ref(out/'PREPARED_PARENT.json'),
                                         role='TRAIN_RECAP_DIAGNOSTIC', no_ACTIVE_lease=True, no_model_calls=True))
    print(json.dumps(dict(status='BOUND_NOISE_AND_STATIC_SERVER_12_CASES', cases=len(cases))))


def native_interpreter(root, round_index):
    """Run from the ORIGINAL native interpreter/environment, not the SLA GPU Python."""
    out = root/f'V93/REC_R4_ROUND{round_index:02d}'
    prepared = read(out/'PREPARED_ENTRY.json')
    m = entry()
    checks = []
    for row in prepared['cases']:
        p = Path(row['spec']['path'])
        assert sha(p) == row['spec']['sha256']
        assert m.case_main(p, None, preflight=True) == 0
        checks.append(row)
    write(out/'NATIVE_INTERPRETER_CPU_ACTUAL.json', dict(status='FULL_ORIGINAL_NATIVE_ENTRY_PREFLIGHT12_PASS_ZERO_PHYSICS',
          cases=checks, interpreter=__import__('sys').executable, original_physical_guards=True,
          model_forwards=0, optimizer_updates=0, native_ticks=0, no_ACTIVE_lease=True,
          actual_checks_not_mock=True, source=ref(Path(__file__))))
    print(json.dumps(dict(status='NATIVE_INTERPRETER_CPU12_PASS', native_ticks=0)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['noise', 'bind', 'native_interpreter'])
    p.add_argument('root', type=Path)
    p.add_argument('round', type=int, choices=[1, 2])
    a = p.parse_args()
    globals()[a.mode](a.root, a.round)
