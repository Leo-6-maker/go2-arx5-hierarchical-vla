"""F5 locked fixed/extra TRAIN mechanism inference; original provider and gates."""
import argparse,datetime,json,os,time
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import score,append,GPU,LOCK


def progress_metrics(action,context,previous):
    anchor=float(previous['width_m']);teacher=np.asarray(context['teacher_corrected_nominal'])
    predicted=.002+.040*float(action[9,9]);expected=.002+.040*float(teacher[9,9])
    return dict(previous_actual_consumed_command_mm=1000*anchor,
        predicted_P10_endpoint_width_mm=1000*predicted,teacher_P10_endpoint_width_mm=1000*expected,
        predicted_consumed_command_progress_mm=1000*(predicted-anchor),teacher_consumed_command_progress_mm=1000*(expected-anchor),
        endpoint_absolute_error_mm=1000*abs((predicted-anchor)-(expected-anchor)),
        teacher_requests_close=expected<anchor,predicted_requests_close=predicted<anchor,
        anchor_is_not_measured_position_or_new_neural_input=True)


def run(root,role,panel,step):
    import jax
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_provider import Provider
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert role in('CONTROL','F5')and panel in('FIXED','EXTRA')and step in(100,250)
    if role=='CONTROL'and step==250 and panel=='FIXED':
        assert os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED','Historical baseline only remeasured for declared shared profile'
    folder=root/('F3_DIAG24_PACKETS'if panel=='FIXED'else'F5_EXTRA24_PACKETS')
    suffix='_SHARED_AUTHORITY.json'if os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED'else'_AUTHORITY.json'
    authority=root/f'F5_{role}_{panel}_{step:04d}{suffix}';a=json.loads(authority.read_bytes())
    assert a['plan']=='89e03b01fc761acbb27999cf3aa83a591a1c7909'and a['maximum_new_calls']==24
    assert a['offline_attempts_before']+24<=1800
    checkpoint=root/(f'F5_TREATMENT_STEP{step:04d}_STAGING'if role=='F5'else('F5_CONTROL_STEP0100_STAGING'if step==100 else'F4_CONTROL_STEP0250_STAGING'))
    transfer=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes());assert transfer['files']==63 and transfer['step']==step
    manifest=folder/'ACTOR_MANIFEST.json';actors=json.loads(manifest.read_bytes())['packets']
    context_path=folder/'SCORING_CONTEXT.private.json';contexts=json.loads(context_path.read_bytes())
    assert contexts['actor_manifest_sha256']==sha(manifest)and len(actors)==len(contexts['rows'])==24
    out=root/f'F5_{role}_{panel}_STEP{step:04d}_01';assert not out.exists(),'Reconcile prior model START; no automatic retry'
    with closing(OwnerLock(LOCK)):
        if os.environ.get('V92_SHARED_PROFILE')=='F5_60_CURRENT_MATCHED':
            from v92_shared_resource import check
            resources=check(root,GPU,Path(__import__('v92_provider').__file__))
        else:resources=check_gpu(GPU,25763516416,36*1024**3)
        assert jax.default_backend()=='gpu'and len(jax.devices())==1
        out.mkdir(mode=0o700);write(out/'INTENT.json',dict(plan=a['plan'],role=role,panel=panel,step=step,max_new_calls=24,
            authority_SHA256=sha(authority),actor_manifest_SHA256=sha(manifest),scoring_context_SHA256=sha(context_path),
            provider_SHA256=sha(Path(__import__('v92_provider').__file__)),resources=resources,
            original_raw_H40_G40_no_governor=True,raw_not_EMA=True,no_optimizer_or_physics=True))
        try:
            assets=root/'F0/PACKAGE';clock=time.monotonic()
            model=Provider(checkpoint,inference_sha256=transfer['inference_sha256'],statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
            write(out/'LOAD_ACTUAL.json',dict(identity=model.identity,seconds=time.monotonic()-clock))
            results=[]
            for actor,context in zip(actors,contexts['rows'],strict=True):
                assert actor['id']==context['id'];packet=folder/actor['file'];assert sha(packet)==actor['sha256']
                with np.load(packet,allow_pickle=False)as f:values={k:f[k]for k in f.files}
                assert set(values)=={'state_eef10','body_rgb','wrist_rgb','T_policy_from_mount'}
                append(out/'MODEL_CALLS.jsonl',dict(kind='START',id=actor['id'],noise_id=actor['noise_id'],packet_SHA256=actor['sha256']))
                value=model.predict(values['state_eef10'],[values['body_rgb'],values['wrist_rgb']],actor['prompt'],values['T_policy_from_mount'],
                    noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
                action=value['physical_H40'];assert action.shape==(40,10)and np.isfinite(action).all()
                path=out/(actor['id']+'.npz')
                with path.open('xb')as f:np.savez(f,physical_H40=action,normalized=value['normalized'])
                append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id=actor['id'],actual_noise_SHA256=value['actual_noise_sha256'],output_SHA256=sha(path)))
                metrics=score(action,values,context,actor['previous_reference'])
                result=dict(id=actor['id'],group=context['group'],phase=context['phase'],family=context['family'],episode=context['episode'],
                    packet_sha256=actor['sha256'],actual_noise_sha256=value['actual_noise_sha256'],output_sha256=sha(path),metrics=metrics,
                    consumption_aware_progress=progress_metrics(action,context,actor['previous_reference']))
                results.append(result);write(out/(actor['id']+'.json'),result);print('F5_RAW_MECHANISM',role,panel,step,actor['id'],flush=True)
            write(out/'ACTUAL.json',dict(status='F5_LOCKED_TRAIN_RAW_MECHANISM_PANEL_COMPLETE_NOT_NATIVE_ADMISSION',role=role,panel=panel,step=step,rows=results,
                actual_model_calls=24,offline_attempts_after=a['offline_attempts_before']+24,no_threshold_selection_from_outputs=True,
                raw_original40_and_complete_nonjaw_gates=True,teacher_errors_actual_supported_knots_only=True,
                actual_inference_sha256=transfer['inference_sha256'],source_SHA256=sha(Path(__file__)),optimizer_updates=0,physics_ticks=0,native_attempts=0))
        except BaseException as exc:
            write(out/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),model_START_unknown_not_zero_or_replayed=True,optimizer_updates=0,physics_ticks=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('role',choices=('CONTROL','F5'));p.add_argument('panel',choices=('FIXED','EXTRA'));p.add_argument('step',type=int,choices=(100,250));run(**vars(p.parse_args()))
