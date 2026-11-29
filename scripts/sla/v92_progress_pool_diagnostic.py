"""One known observation per cold process to distinguish pool and cold effects."""
import argparse,json,os,resource
from pathlib import Path
from contextlib import closing
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import LOCK,GPU,append


def run(root,fraction):
    import jax
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_provider import Provider
    assert fraction in('.75','.60')and os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']==fraction
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'and os.getuid()==2009
    out=root/('F5_POOL_DIAGNOSTIC_'+fraction[1:]+'_01');assert not out.exists()
    measured=json.loads((root/'F5_SHARED_RESOURCE_PROBE_01/ACTUAL.json').read_bytes())
    assert measured['device_memory']['peak_bytes_in_use']<15*1024**3 and measured['process_peak_RSS_bytes']<10*1024**3
    with closing(OwnerLock(LOCK)):
        check=check_gpu(GPU,measured['device_memory']['peak_bytes_in_use'],32*1024**3)
        out.mkdir(mode=0o700);write(out/'INTENT.json',dict(status='COLD_POOL_DIAGNOSTIC_ONE_KNOWN_INPUT_NOT_FORMAL_PANEL',fraction=fraction,
            actual_memory_prior_bound_SHA256=sha(root/'F5_SHARED_RESOURCE_PROBE_01/ACTUAL.json'),model_calls_max=1,
            resource_admission_uses_prior_measured_live_peak_plus_original_HEADROOM=True,preallocate=False,resources=check,
            original_allocator_cap_and_memory_profile_preserved_as_baseline=True,process_MemoryMax_bytes=24*1024**3,
            no_provider_sampler_weights_noise_or_precision_change=True,optimizer_updates=0,physics_ticks=0))
        try:
            actor=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets'][6];assert actor['id']=='DIAG06'
            packet=root/'F3_DIAG24_PACKETS'/actor['file'];assert sha(packet)==actor['sha256']
            with np.load(packet,allow_pickle=False)as f:values={k:f[k]for k in f.files}
            ck=root/'F4_CONTROL_STEP0250_STAGING';spec=json.loads((ck/'TRANSFER_ACTUAL.json').read_bytes());assets=root/'F0/PACKAGE'
            model=Provider(ck,inference_sha256=spec['inference_sha256'],statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
            append(out/'MODEL_CALLS.jsonl',dict(kind='START',id='DIAG06'))
            v=model.predict(values['state_eef10'],[values['body_rgb'],values['wrist_rgb']],actor['prompt'],values['T_policy_from_mount'],noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
            append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id='DIAG06',actual_noise_SHA256=v['actual_noise_sha256']))
            with(out/'OUTPUT.npz').open('xb')as f:np.savez(f,normalized=v['normalized'],physical_H40=v['physical_H40'])
            write(out/'ACTUAL.json',dict(status='COLD_POOL_KNOWN_OBSERVATION_DIAGNOSTIC_COMPLETE_NOT_RESOURCE_QUALIFICATION',fraction=fraction,
                actual_noise_SHA256=v['actual_noise_sha256'],output_SHA256=sha(out/'OUTPUT.npz'),memory=jax.devices()[0].memory_stats(),
                peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,original_provider_SHA256=sha(Path(__import__('v92_provider').__file__)),
                source_SHA256=sha(Path(__file__)),model_calls=1,optimizer_updates=0,physics_ticks=0))
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),preserve_actual_model_START=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('fraction',choices=('.75','.60'));run(**vars(p.parse_args()))
