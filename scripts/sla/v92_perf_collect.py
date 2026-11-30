"""Summarize one existing PBS performance capsule; never dispatch computation."""
import argparse, hashlib, json, statistics
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def run(root, output):
    from hopper_pbs import native, charged
    job = read(root / 'JOB.json')['job']
    pbs = native(job)
    assert pbs['Job_Owner'].split('@')[0] == 'e1192548'
    assert pbs['job_state'] == 'F', 'Existing job still active: do not seal or duplicate'
    journal = lines(root / 'OPTIMIZER_INVOCATIONS.jsonl')
    starts = [x for x in journal if x['kind'] == 'START']
    complete = [x for x in journal if x['kind'] == 'COMPLETE']
    assert len(starts) == len(complete) <= 8
    selection = read(root / 'SELECTION.json') if (root / 'SELECTION.json').exists() else None
    qualification = read(root / 'QUALIFICATION.json') if (root / 'QUALIFICATION.json').exists() else None
    telemetry = lines(root / 'GPU_TELEMETRY.jsonl')
    stages = lines(root / 'STAGES.jsonl')
    intervals = [(s['monotonic_s'] - s['seconds'], s['monotonic_s'])
                 for s in stages if s['label'] == 'REAL_FULL_STEP_DONE']
    device_samples = [s for s in telemetry if 'GPU' in s]
    updates = [s for s in device_samples
               if any(a <= s['monotonic_s'] <= b for a, b in intervals)]
    def stats(samples, key):
        values = [float(s['GPU'][key]) for s in samples]
        return dict(n=len(values), min=min(values), median=statistics.median(values),
                    max=max(values)) if values else dict(n=0, missing=True)
    hardware = device_samples[0]['GPU'] if device_samples else {}
    gpu = dict(name=hardware.get('name'), UUID=hardware.get('uuid'),
               total_MiB=hardware.get('memory.total'), MIG=hardware.get('mig.mode.current'),
               full_job_samples=len(device_samples), update_samples=len(updates),
               physical_memory_used_MiB=stats(device_samples, 'memory.used'),
               actual_update_GPU_util_percent=stats(updates, 'utilization.gpu'),
               actual_update_memory_util_percent=stats(updates, 'utilization.memory'),
               actual_update_SM_MHz=stats(updates, 'clocks.sm'),
               actual_update_power_W=stats(updates, 'power.draw'))
    rng = lines(root / 'ACTUAL_RNG.jsonl')
    visits = lines(root / 'ACTUAL_VISITS.jsonl')
    by_arm = {}
    for row in rng:
        by_arm.setdefault(row['microbatch'], {})[row['step']] = row
    rng_matched = all(all(by_arm[64][s][k] == by_arm[32][s][k]
                         for k in ('noise_sha256', 'tau_sha256', 'drop'))
                      for s in (250, 251, 252)) if 64 in by_arm and 32 in by_arm else None
    visit_maps = {m: {x['step']: x for x in visits if x['microbatch'] == m}
                  for m in by_arm}
    rows_matched = all(all(visit_maps[64][s][k] == visit_maps[32][s][k]
                          for k in ('rows', 'keys_sha256')) for s in (250, 251, 252)) \
        if 64 in by_arm and 32 in by_arm else None
    members = ['BINDING.json', 'GPU_STARTED.json', 'SELECTION.json', 'QUALIFICATION.json',
               'NEXT_WITNESS.json', 'FAILURE.json', 'GPU_TELEMETRY.jsonl', 'STAGES.jsonl',
               'OPTIMIZER_INVOCATIONS.jsonl', 'ACTUAL_VISITS.jsonl', 'ACTUAL_RNG.jsonl',
               'ORIGINAL8_GRAD_ONLY.json', 'MICRO64_GRAD_ONLY.json', 'MICRO32_GRAD_ONLY.json',
               'MICRO64_END_TO_END.json', 'MICRO32_END_TO_END.json']
    numerical = {m: read(root / f'MICRO{m}_GRAD_ONLY.json')
                 for m in (64, 32) if (root / f'MICRO{m}_GRAD_ONLY.json').exists()}
    full = root / 'STEP0253' / 'COMPLETE.json'
    result = dict(status='F_PERF_R2_PBS_TERMINAL_ACTUAL_ENGINEERING_ONLY', job=job, PBS=pbs,
                  actual_engineering_updates=len(complete), actual_formal_updates=0,
                  qualification=qualification, selection=selection, numerical=numerical,
                  matched_all3_rows_keys=rows_matched, matched_all3_actual_RNG=rng_matched,
                  GPU=gpu, stages=stages,
                  full_engineering_checkpoint_SHA256=sha(full) if full.exists() else None,
                  sources_SHA256={f: sha(root / f) for f in members if (root / f).exists()},
                  conservative_actual_seconds=charged(pbs, 'e1192548', {'reserved_seconds': 3343}),
                  additional_formal_successor_allowed=False,
                  formal250_scientific_gate_separate=True,
                  n3_per_arm_timing_not_long_run_stability=True,
                  Tensor_Core_occupancy='NOT_MEASURED', kernel_operator_trace='NOT_COLLECTED',
                  pool_allocation_not_live_tensor_memory=True,
                  no_weight_from_engineering_becomes_formal_parent=True,
                  physics_ticks=0, code_SHA256=sha(Path(__file__)))
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'job', 'actual_engineering_updates',
                                            'qualification', 'GPU', 'conservative_actual_seconds')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    run(**vars(p.parse_args()))
