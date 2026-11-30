"""Finite shared-Core inference qualification; ordinary provider/math unchanged."""
import argparse,json,os,resource,time
from pathlib import Path
from contextlib import closing
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import GPU,LOCK,append


def run(root):
    import jax
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_provider import Provider
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'and jax.default_backend()=='gpu'
    assert os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']=='.60'and os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
    out=root/'F5_SHARED_RESOURCE_PROBE_01';assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resources=check_gpu(GPU,20610813132,32*1024**3)
        out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(status='ONE_KNOWN_CONTROL250_SAME_NOISE_SHARED_RESOURCE_QUALIFICATION',
            user_authority='LATEST_EXPLICIT_GPU_SHARING_PERMISSION',allocator_fraction=.60,allocator_admission_bytes=20610813132,
            host_minimum_bytes=32*1024**3,process_cgroup_MemoryMax_bytes=24*1024**3,
            resource_check=resources,model_calls_max=1,optimizer_updates=0,physics_ticks=0,
            old_model_provider_sampler_dtype_inputs_and_safety_unchanged=True,
            resource_contract_revision_only_not_original36GiB_admission_pass=True))
        try:
            folder=root/'F3_DIAG24_PACKETS';actors=json.loads((folder/'ACTOR_MANIFEST.json').read_bytes())['packets'];actor=actors[6];assert actor['id']=='DIAG06'
            packet=folder/actor['file'];assert sha(packet)==actor['sha256']
            with np.load(packet,allow_pickle=False)as f:values={k:f[k]for k in f.files}
            ck=root/'F4_CONTROL_STEP0250_STAGING';transfer=json.loads((ck/'TRANSFER_ACTUAL.json').read_bytes());assets=root/'F0/PACKAGE'
            start=time.monotonic();model=Provider(ck,inference_sha256=transfer['inference_sha256'],statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
            append(out/'MODEL_CALLS.jsonl',dict(kind='START',id='DIAG06',noise_id=actor['noise_id']))
            predicted=model.predict(values['state_eef10'],[values['body_rgb'],values['wrist_rgb']],actor['prompt'],values['T_policy_from_mount'],
                noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
            append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id='DIAG06',actual_noise_SHA256=predicted['actual_noise_sha256']))
            actual=predicted['physical_H40'];old=root/'F4_CONTROL_DIAG_STEP0250_03';reference=json.loads((old/'ACTUAL.json').read_bytes())['rows'][6]
            assert reference['id']=='DIAG06'and reference['actual_noise_sha256']==predicted['actual_noise_sha256']
            with np.load(old/'DIAG06.npz',allow_pickle=False)as f:expected=f['physical_H40'];old_normalized=f['normalized']
            from scipy.spatial.transform import Rotation
            from scripts.pi0292.eval_contract import matrix10
            a,b=matrix10(actual),matrix10(expected)
            xyz=float(np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1).max());angle=float(np.rad2deg(Rotation.from_matrix(a[:,:3,:3]@np.swapaxes(b[:,:3,:3],-1,-2)).magnitude()).max())
            jaw=float(np.max(abs(.040*(actual[:,9]-expected[:,9]))))
            memory=jax.devices()[0].memory_stats();peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            pass_=xyz<=.0001 and angle<=.1 and jaw<=.00005 and peak_rss<20*1024**3 and memory['peak_bytes_in_use']<20610813132
            with(out/'OUTPUT.npz').open('xb')as f:np.savez(f,normalized=predicted['normalized'],physical_H40=actual)
            write(out/'ACTUAL.json',dict(status='SHARED_CORE_DOT60_POOL_SEQUENTIAL_READER_KNOWN_INFERENCE_PASS'if pass_ else'SHARED_CORE_RESOURCE_OR_PARITY_QUALIFICATION_NEGATIVE',
                known_Control250_same_actor_noise=True,TCP_max_m=xyz,SO3_max_deg=angle,jaw_max_m=jaw,
                normalized_max_abs=float(np.max(abs(predicted['normalized']-old_normalized))),
                process_peak_RSS_bytes=peak_rss,device_memory=memory,seconds=time.monotonic()-start,
                original_provider_SHA256=sha(Path(__import__('v92_provider').__file__)),source_SHA256=sha(Path(__file__)),
                allocator_fraction=.60,host_admission_bytes=32*1024**3,process_cgroup_MemoryMax_bytes=24*1024**3,
                measured_peak_RSS_must_below20GiB=True,measured_gpu_peak_must_below20610813132=True,
                scope='SHARED_INFERENCE_RESOURCE_PROFILE_ONLY;NOT_PHYSICAL_GATE_OR_MODEL_CHANGE',
                original36GiB_and_dot75_profile_preserved_as_baseline=True,model_calls=1,optimizer_updates=0,physics_ticks=0,passed=pass_))
            assert pass_,'Shared profile fails resource or original physical sampler parity'
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),actual_MODEL_START_not_assumed_zero=True,no_automatic_retry=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
