"""Real Core raw STEP0000 reader check:4 fixed packets +1 fresh-process repeat.

The existing GPU owner lock/resource gate is used. Actor packets have no
dataset reader/teacher/object/phase fields. This is deployment engineering,
not a candidate native screen or evidence of task success. No optimizer.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
GPU='GPU-fef928e1-b12e-2f20-4b2e-a868e6e0faad'
LOCK=Path('/var/cache/users/liuyu-nfs/Projects/GR00T-WBC/runs/PI0294/20261018T182956Z-localpc-pv1/control/wm02-auto1-20261104-01/control/corelab-world-owners-v3/sla-pt-gpu0-owner.lock')

def append(path,value):
    with path.open('a')as f:f.write(json.dumps(value)+'\n');f.flush();os.fsync(f.fileno())

def worker(root,out,cold):
    from v92_provider import Provider
    import jax
    assert jax.default_backend()=='gpu'and len(jax.devices())==1
    packetroot=root/'F3_PROVIDER_ACTOR_PACKETS';manifest=json.loads((packetroot/'MANIFEST.json').read_bytes())
    selected=manifest['packets'][:1]if cold else manifest['packets']
    checkpoint=root/'F3_PROVIDER_STEP0000_STAGING';transfer=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes())
    assert transfer['step']==0 and transfer['files']==63 and transfer['inference_sha256']=='e4e87b3d56c1c59b8709f493345ff736e20febfd52fda11348e34f7a1a3febfd'
    assets=root/'F0/PACKAGE';stats=assets/'STATISTICS.json';tokenizer=assets/'tokenizer.model'
    started=time.monotonic();model=Provider(checkpoint,inference_sha256=transfer['inference_sha256'],
        statistics=stats,statistics_sha256=sha(stats),tokenizer=tokenizer,tokenizer_sha256=sha(tokenizer))
    write(out/('COLD_LOAD.json'if cold else'FIRST_LOAD.json'),dict(provider=model.identity,pid=os.getpid(),
        backend=jax.default_backend(),devices=[str(d)for d in jax.devices()],load_seconds=time.monotonic()-started))
    for row in selected:
        packet=packetroot/row['file'];assert sha(packet)==row['sha256']
        with np.load(packet,allow_pickle=False)as f:values={k:f[k]for k in f.files}
        assert set(values)=={'state_eef10','body_rgb','wrist_rgb','T_policy_from_mount'}
        key=('COLD_'if cold else'FIRST_')+row['id'];clock=time.monotonic()
        append(out/'MODEL_CALLS.jsonl',dict(kind='START',id=key,pid=os.getpid(),noise_id=row['noise_id'],packet_sha256=row['sha256']))
        result=model.predict(values['state_eef10'],[values['body_rgb'],values['wrist_rgb']],row['prompt'],values['T_policy_from_mount'],
            noise_id=row['noise_id'],previous_reference=row['previous_reference'])
        action=result['physical_H40'];assert action.shape==(40,10)and np.isfinite(action).all()
        path=out/(key+'.npz')
        with path.open('xb')as f:np.savez(f,normalized=result['normalized'],physical_H40=action)
        append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id=key,pid=os.getpid(),noise_id=row['noise_id'],packet_sha256=row['sha256'],
            output_sha256=sha(path),actual_noise_sha256=result['actual_noise_sha256'],G7=result['G7_gripper_speed'],
            seconds=time.monotonic()-clock,provider_identity=result['provider_identity']))
        print('REAL_CORE_RAW_PROVIDER_CALL',key,flush=True)

def run(root):
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    authority=json.loads((root/'F3_PROVIDER_AUTHORITY.json').read_bytes())
    assert authority['plan']==PLAN and authority['fixed_offline_max']==1800 and authority['prior_fixed_offline_actual']==1 and authority['requested_provider_calls']==5
    out=root/'F3_PROVIDER_GPU_QUAL_01';assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resources=check_gpu(GPU,25763516416,36*1024**3)
        out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(plan=PLAN,scope='RAW_STEP0000_4PACKET_COLD_PROVIDER5_NOT_CANDIDATE_SCREEN',
            maximum_model_calls=5,source_transfer_sha256=sha(root/'F3_PROVIDER_STEP0000_STAGING/TRANSFER_ACTUAL.json'),
            actor_manifest_sha256=sha(root/'F3_PROVIDER_ACTOR_PACKETS/MANIFEST.json'),resources=resources,
            authority_sha256=sha(root/'F3_PROVIDER_AUTHORITY.json'),GPU=GPU,owner_lock=str(LOCK),new_optimizer_updates=0,physics_ticks=0))
        try:
            for mode in('first','cold'):
                subprocess.run([sys.executable,'-Bu',str(Path(__file__)),'worker',str(root),str(out),mode],check=True)
            rows=[json.loads(l)for l in(out/'MODEL_CALLS.jsonl').read_text().splitlines()]
            done=[r for r in rows if r['kind']=='COMPLETE'];assert len(done)==5 and sum(r['kind']=='START'for r in rows)==5
            a,b=done[0],done[-1];assert a['pid']!=b['pid']and a['packet_sha256']==b['packet_sha256']and a['actual_noise_sha256']==b['actual_noise_sha256']
            with np.load(out/(a['id']+'.npz'),allow_pickle=False)as fa,np.load(out/(b['id']+'.npz'),allow_pickle=False)as fb:
                difference={k:float(np.max(np.abs(fa[k]-fb[k])))for k in fa.files}
            assert all(v<1e-6 for v in difference.values()),difference
            write(out/'ACTUAL.json',dict(status='REAL_CORE_RAW_PROVIDER4_PLUS_FRESH_PROCESS_REPEAT_PASS_NOT_TASK_SUCCESS',
                time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),plan=PLAN,
                actual_new_model_calls=5,fixed_offline_cumulative=6,actual_optimizer_updates=0,physics_ticks=0,native_attempts=0,
                cold_repeat_max_abs=difference,actual_noise_matches=True,first_pid=a['pid'],cold_pid=b['pid'],
                G7_violation_count=sum(r['G7']['original_execution_speed_exceeded']for r in done[:4]),
                raw_unsafe_outputs_not_repaired=True,original_G7_threshold_m_s=.04,
                inference_manifest_sha256='e4e87b3d56c1c59b8709f493345ff736e20febfd52fda11348e34f7a1a3febfd',
                inference_does_not_load_Adam_EMA_dataset_or_teacher=True,
                actual_full_H40_geometry_safety_and_candidate_gate='NOT_YET_QUALIFIED'))
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),model_calls_ledger=str(out/'MODEL_CALLS.jsonl'),
                do_not_repeat_unknown=True,actual_optimizer_updates=0,physics_ticks=0))
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','worker'));p.add_argument('root',type=Path);p.add_argument('output',nargs='?',type=Path);p.add_argument('mode',nargs='?',choices=('first','cold'))
    a=p.parse_args()
    if a.command=='run':run(a.root)
    else:worker(a.root,a.output,a.mode=='cold')
