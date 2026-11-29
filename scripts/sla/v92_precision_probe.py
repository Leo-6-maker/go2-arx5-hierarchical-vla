"""Eight sealed inference calls: default/highest x two cold processes x two rows.

Only matrix precision changes. No model, state encoding, cache treatment,
noise, output repair, optimizer or physical execution changes are permitted.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from contextlib import closing
import numpy as np
from v91_runtime_audit import sha,write


def append(path,row):
    with path.open('a')as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())


def prepare(root,output):
    import jax
    packets=root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json'
    all_rows=json.loads(packets.read_bytes())['packets']
    rows=[x for x in all_rows if x['id']in('DIAG08','DIAG11')]
    assert len(rows)==2
    write(output,dict(status='PRECISION_DIAGNOSTIC8_PREREGISTERED_NOT_EXECUTED',
        plan='3af4c69f74f1e907bc520fc32655918d72cfdd48',actor_manifest_SHA256=sha(packets),
        rows=rows,processes=['DEFAULT_A','DEFAULT_B','HIGHEST_A','HIGHEST_B'],
        maximum_new_model_calls=8,fixed_offline_upper_before=104,fixed_offline_cap=1800,
        inference_SHA256='470da454684b5564214300f8ed12bdc786d1598cf611f29948079b77b2f134c6',
        weights_step=250,only_factor='JAX_DEFAULT_MATMUL_PRECISION',
        baseline_precision=jax.config.jax_default_matmul_precision,
        baseline_cache_dir=jax.config.jax_compilation_cache_dir,
        no_shared_cache_change=True,old_cold_max_abs_gate=1e-6,
        no_optimizer_or_native=True,source_SHA256=sha(Path(__file__)),
        provider_source_SHA256=sha(Path(__file__).with_name('v92_provider.py'))))


def worker(root,folder,roster,label):
    import jax
    from v92_provider import Provider
    spec=json.loads(roster.read_bytes())
    assert jax.config.jax_default_matmul_precision==spec['baseline_precision']
    assert jax.config.jax_compilation_cache_dir==spec['baseline_cache_dir']
    precision='highest'if label.startswith('HIGHEST')else spec['baseline_precision']
    jax.config.update('jax_default_matmul_precision',precision)
    assert jax.default_backend()=='gpu'and len(jax.devices())==1
    assets=root/'F0/PACKAGE'
    model=Provider(root/'F3_PROVIDER_STEP0250_STAGING',inference_sha256=spec['inference_SHA256'],
        statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
        tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'))
    write(folder/'LOAD.json',dict(PID=os.getpid(),label=label,
        actual_precision=jax.config.jax_default_matmul_precision,
        compilation_cache_dir=jax.config.jax_compilation_cache_dir,provider=model.identity))
    for row in spec['rows']:
        path=root/'F3_DIAG24_PACKETS'/row['file'];assert sha(path)==row['sha256']
        with np.load(path,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
        append(folder/'MODEL_CALLS.jsonl',dict(kind='START',label=label,id=row['id'],PID=os.getpid()))
        clock=time.monotonic()
        value=model.predict(packet['state_eef10'],[packet['body_rgb'],packet['wrist_rgb']],row['prompt'],
            packet['T_policy_from_mount'],noise_id=row['noise_id'],previous_reference=row['previous_reference'])
        target=folder/(row['id']+'.npz')
        with target.open('xb')as f:np.savez(f,normalized=value['normalized'],physical_H40=value['physical_H40'])
        append(folder/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',label=label,id=row['id'],PID=os.getpid(),
            noise_SHA256=value['actual_noise_sha256'],output_SHA256=sha(target),G7=value['G7_gripper_speed'],seconds=time.monotonic()-clock))


def run(root,output,roster):
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_diag_eval import LOCK,GPU,score
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'and not output.exists()
    spec=json.loads(roster.read_bytes())
    assert spec['maximum_new_model_calls']==8 and spec['fixed_offline_upper_before']+8<=1800
    assert sha(Path(__file__))==spec['source_SHA256']
    assert sha(Path(__file__).with_name('v92_provider.py'))==spec['provider_source_SHA256']
    assert sha(root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json')==spec['actor_manifest_SHA256']
    with closing(OwnerLock(LOCK)):
        resources=check_gpu(GPU,25763516416,36*1024**3);output.mkdir(mode=0o700)
        write(output/'INTENT.json',dict(spec=spec,resources=resources,roster_SHA256=sha(roster),PID=os.getpid()))
        try:
            loads={};ledger={}
            for label in spec['processes']:
                folder=output/label;folder.mkdir()
                subprocess.run([sys.executable,'-Bu',str(Path(__file__)),'worker',str(root),str(folder),'--roster',str(roster),'--label',label],check=True)
                loads[label]=json.loads((folder/'LOAD.json').read_bytes())
                ledger[label]=[json.loads(x)for x in(folder/'MODEL_CALLS.jsonl').read_text().splitlines()]
                assert sum(x['kind']=='START'for x in ledger[label])==sum(x['kind']=='COMPLETE'for x in ledger[label])==2
            assert len({x['PID']for x in loads.values()})==4
            assert len({str(x['compilation_cache_dir'])for x in loads.values()})==1
            contexts={x['id']:x for x in json.loads((root/'F3_DIAG24_PACKETS/SCORING_CONTEXT.private.json').read_bytes())['rows']}
            results={};cold={}
            for row in spec['rows']:
                samples={}
                with np.load(root/'F3_DIAG24_PACKETS'/row['file'],allow_pickle=False)as f:packet={k:f[k]for k in f.files}
                for label in spec['processes']:
                    done=next(x for x in ledger[label]if x['kind']=='COMPLETE'and x['id']==row['id'])
                    with np.load(output/label/(row['id']+'.npz'),allow_pickle=False)as f:samples[label]={k:f[k].copy()for k in f.files}
                    metrics=score(samples[label]['physical_H40'],packet,contexts[row['id']],row['previous_reference'])
                    results[label+'_'+row['id']]=dict(noise_SHA256=done['noise_SHA256'],G7=done['G7'],metrics=metrics)
                assert len({results[label+'_'+row['id']]['noise_SHA256']for label in spec['processes']})==1
                cold[row['id']]={}
                for kind in ('DEFAULT','HIGHEST'):
                    difference={k:float(np.max(abs(samples[kind+'_A'][k]-samples[kind+'_B'][k])))for k in ('normalized','physical_H40')}
                    cold[row['id']][kind]=dict(max_abs=difference,original_cold_threshold_pass=all(v<1e-6 for v in difference.values()))
            write(output/'ACTUAL.json',dict(status='PRECISION8_DIAGNOSTIC_COMPLETE_NO_AUTOMATIC_DEPLOYMENT_ADMISSION',
                actual_new_model_calls=8,optimizer_updates=0,physics_ticks=0,
                fixed_offline_upper_after_max=spec['fixed_offline_upper_before']+8,loads=loads,cold=cold,results=results,
                same_actual_noise_all_processes=True,no_model_or_noise_or_output_repair=True,
                previous_negatives_and_raw250_results_preserved=True,source_SHA256=sha(Path(__file__))))
            print(json.dumps(dict(status='PRECISION8_COMPLETE',cold=cold)),flush=True)
        except BaseException as exc:
            write(output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),
                preserve_all_started_ledgers=True,optimizer_updates=0,physics_ticks=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','run','worker'))
    p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--roster',type=Path);p.add_argument('--label')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root,a.output)
    elif a.mode=='worker':worker(a.root,a.output,a.roster,a.label)
    else:run(a.root,a.output,a.roster)
