"""Versioned compute resource admission; never changes model or physical limits."""
import json,os
from v91_runtime_audit import sha


def check(root,uuid,provider):
    from m38_gpu_preflight_v1 import check_gpu
    assert os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED'
    assert os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')=='.60'
    assert os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')=='false'
    receipt=root/'F5_SHARED_CURRENT_MATCHED_RESOURCE_AUTHORITY.json';p=json.loads(receipt.read_bytes())
    assert p['status']=='SHARED_MEMORY_BOUND_PASS_COLD_DRIFT_PRESERVED_NEW_MATCHED_BASELINES_REQUIRED'
    assert p['original_provider_SHA256']==sha(provider)and not p['historical_parity_qualified']
    proof=root/'F5_SHARED_RESOURCE_PROBE_01/ACTUAL.json';prior=json.loads(proof.read_bytes());assert sha(proof)==p['memory_proof_SHA256']
    assert prior['process_peak_RSS_bytes']<20*1024**3 and prior['device_memory']['peak_bytes_in_use']<20610813132
    current=check_gpu(uuid,20610813132,32*1024**3)
    current.update(profile='F5_60_CURRENT_MATCHED_RESOURCE_ONLY',qualification_SHA256=sha(receipt),historical_cold_parity=False,
        process_MemoryMax_bytes=24*1024**3,original36GiB_dot75_profile_preserved=True)
    return current
