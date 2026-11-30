"""Use the existing binary relay/receiver for the allocated BALANCE raw endpoints."""
import argparse
import json
import shlex
import shutil
import struct
import subprocess
from pathlib import Path
from v92_inference_transfer import ROOT, DEST, RECEIVER
from v92_progress_transfer import GETTER as ORIGINAL_GETTER


def producer_program():
    code = ORIGINAL_GETTER
    substitutions = [
        ("capsule=r/('F5-TREATMENT-FORMAL-0000-0250-01'if role=='F5'else'F4-CONTROL-FORMAL-0000-0250-01')",
         "assert role=='F5';capsule=r/'F5-BALANCE-FORMAL-0000-0250-01'"),
        ("b['fresh_official_base_Adam_EMA']", "b['fresh_official_base_new_Adam_EMA']"),
    ]
    for before, after in substitutions:
        assert code.count(before) == 1, before
        code = code.replace(before, after)
    marker = "full=(s/'COMPLETE.json').read_bytes();raw=(s/'INFERENCE.json').read_bytes();m=json.loads(raw)"
    guard = """assert b['scope']=='F5_BALANCE_FRESH_OFFICIAL_FORMAL250_NO_NATIVE' and b['target_ratio']==.25
allocation=r/'F5_BALANCE_FORMAL_ALLOCATION_ACTUAL.json';grant=json.loads(allocation.read_bytes())
assert h(allocation.read_bytes())==b['allocation']['SHA256']
assert grant['status']=='USER_APPROVED_F5_BALANCE_FORMAL250_OFFLINE96_REALLOCATION'
assert grant['formal_updates_max']==250 and grant['offline_calls_max']==96 and grant['physics_ticks']==0
assert grant['contract_commit']=='0cff9db0e339db835dc8d522aac57722076371be'
assert grant['candidate_registry_SHA256']==h((r/'F5_BALANCE_FORMAL_CANDIDATE_REGISTRY.json').read_bytes())
"""
    assert code.count(marker) == 1
    code = code.replace(marker, guard + marker)
    compile(code, '<BALANCE_PRODUCER>', 'exec')
    return code


def transfer(step, state):
    assert step in (100, 250) and not state.exists(), 'Reconcile existing or unknown transfer first'
    get = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'nus-hopper',
        shlex.join(['python3', '-c', producer_program(), ROOT, str(step), 'F5'])],
        capture_output=True, timeout=60)
    if get.returncode:
        raise RuntimeError(get.stderr.decode(errors='replace'))
    header = get.stdout
    metadata = json.loads(header)
    dest = f'{DEST}/F5_BALANCE_STEP{step:04d}_STAGING'
    intent = dict(status='BALANCE_SEALED_RAW_ENDPOINT_TRANSFER_INTENT_RECONCILE_IF_INTERRUPTED',
        source=metadata['source'], destination=dest, job=metadata['job'], step=step,
        inference_sha256=metadata['inference_sha256'], members=len(metadata['files']))
    with state.open('x', encoding='utf-8') as f:
        json.dump(intent, f, indent=2); f.write('\n')
    producer = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'nus-hopper',
        shlex.join(['tar', '-C', metadata['source'], '-cf', '-',
                    *[x for x in metadata['files'] if x not in metadata['reuse_files']]])],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    inner = shlex.join(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'corelab-4080s',
        shlex.join(['python3', '-c', RECEIVER, dest])])
    consumer = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
        'corelab-amd-server', inner], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    intent.update(producer_pid=producer.pid, consumer_pid=consumer.pid)
    state.write_text(json.dumps(intent, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(intent), flush=True)
    try:
        consumer.stdin.write(struct.pack('>Q', len(header)))
        consumer.stdin.write(header)
        shutil.copyfileobj(producer.stdout, consumer.stdin, length=2**20)
    finally:
        consumer.stdin.close(); consumer.stdin = None
    out, err = consumer.communicate(timeout=600)
    producer_status = producer.wait(timeout=30)
    if producer_status or consumer.returncode:
        raise RuntimeError(repr((producer_status, consumer.returncode, out, err, producer.stderr.read())))
    intent.update(status='BALANCE_RAW_INFERENCE_ALL63_MEMBERS_SHA_VERIFIED_NOT_FULL_TRAINING_STATE',
                  actual=json.loads(out))
    state.write_text(json.dumps(intent, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(intent), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int, choices=[100, 250])
    parser.add_argument('state', type=Path)
    transfer(**vars(parser.parse_args()))
