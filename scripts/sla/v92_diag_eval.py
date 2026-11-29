"""Fixed24 real-input target HOLD diagnostics; original full-H40/G7 gates.

Loads only the sealed raw candidate, actor packets and normalization assets.
Privileged references/phases/Teacher labels are separate evaluator-only data.
This reports evidence and does not start native simulation or extend training.
"""
import argparse,datetime,json,os,time
from pathlib import Path
from contextlib import closing
import numpy as np
from v91_runtime_audit import sha,write

PLAN='3af4c69f74f1e907bc520fc32655918d72cfdd48'
GPU='GPU-fef928e1-b12e-2f20-4b2e-a868e6e0faad'
LOCK=Path('/var/cache/users/liuyu-nfs/Projects/GR00T-WBC/runs/PI0294/20261018T182956Z-localpc-pv1/control/wm02-auto1-20261104-01/control/corelab-world-owners-v3/sla-pt-gpu0-owner.lock')

def append(path,row):
    with path.open('a')as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())

def score(action,packet,context,previous):
    from v4_long_watch import score as original_score
    from go2arx5_vla.world_model.mfree_query_diagnostics_v2 import limits
    from scripts.pi0292.eval_contract import matrix10
    from scipy.spatial.transform import Rotation
    frame=np.asarray(context['policy_from_world']);reference=np.asarray(context['accepted_reference_TCP'])
    result=original_score(action,dict(policy_from_world=frame,state_eef10=packet['state_eef10'],accepted_reference_TCP=reference),previous)
    mask=np.asarray(context['support_mask'],bool);teacher=np.asarray(context['teacher_corrected_nominal'])
    assert mask[:10].all()
    raw_world=np.linalg.inv(frame)@matrix10(action);teacher_world=np.linalg.inv(frame)@matrix10(teacher)
    actual=np.linalg.inv(frame)@matrix10(packet['state_eef10']);n=int(mask.sum())
    measured_width=limits.MECHANICAL_TRAVEL_M*float(packet['state_eef10'][9])
    command_width=lambda u:limits.WORKING_CLOSED_M+(limits.WORKING_OPEN_M-limits.WORKING_CLOSED_M)*float(u)
    delta=raw_world[mask,:3,3]-teacher_world[mask,:3,3]
    angle=Rotation.from_matrix(raw_world[mask,:3,:3]@np.swapaxes(teacher_world[mask,:3,:3],-1,-2)).magnitude()
    p=raw_world[9,:3,3]-actual[:3,3];t=teacher_world[9,:3,3]-actual[:3,3]
    result.update(supported_teacher_knots=n,teacher_supported_translation_RMS_mm=float(1000*np.sqrt(np.mean(delta**2))),
        teacher_supported_SO3_mean_deg=float(np.rad2deg(angle).mean()),
        teacher_supported_jaw_MAE_mm=float(40*np.abs(action[mask,9]-teacher[mask,9]).mean()),
        p10_teacher_direction_dot_m2=float(p@t),p10_teacher_displacement_world_mm=(1000*t).tolist(),
        p10_candidate_jaw_change_mm=float(1000*(command_width(action[9,9])-measured_width)),
        p10_teacher_jaw_change_mm=float(1000*(command_width(teacher[9,9])-measured_width)),
        jaw_delta_definition='WORKING_COMMAND_WIDTH_MINUS_REAL_MECHANICAL_MEASURED_WIDTH',
        actual_measured_width_mm=float(1000*measured_width),original_H40_G7_scoring_unchanged=True)
    return result

def run(root,step,arm=None,attempt='01',stream_arrays=False):
    from scripts.pi0292.durable import OwnerLock
    from m38_gpu_preflight_v1 import check_gpu
    from v92_provider import Provider
    import jax
    assert os.getuid()==2009 and os.environ['CUDA_VISIBLE_DEVICES']=='0'and step in(100,250,500,1000)
    assert arm in(None,'CONTROL','TREATMENT')
    assert attempt in('01','02','03')
    if arm is None:assert attempt=='01'
    if arm is not None:assert step==250
    folder=root/'F3_DIAG24_PACKETS';authority_path=root/(f'F3_DIAG_STEP{step:04d}_AUTHORITY.json'if arm is None else f'F4_{arm}_DIAG_AUTHORITY.json')
    authority=json.loads(authority_path.read_bytes());assert authority['plan']==PLAN and authority['requested_calls']==24 and authority['fixed_offline_cap']==1800
    manifest=folder/'ACTOR_MANIFEST.json';actors=json.loads(manifest.read_bytes())['packets']
    scoring=folder/'SCORING_CONTEXT.private.json';contexts=json.loads(scoring.read_bytes());assert contexts['actor_manifest_sha256']==sha(manifest)
    contract=folder/'EVALUATION_CONTRACT.json';scope=json.loads(contract.read_bytes());assert scope['actor_sha256']==sha(manifest)and scope['scoring_sha256']==sha(scoring)
    checkpoint=root/(f'F3_PROVIDER_STEP{step:04d}_STAGING'if arm is None else f'F4_{arm}_STEP{step:04d}_STAGING');transfer=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes())
    assert transfer['step']==step and transfer['files']==63
    out=root/(f'F3_DIAG_STEP{step:04d}_01'if arm is None else f'F4_{arm}_DIAG_STEP{step:04d}_{attempt}');assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resource=check_gpu(GPU,25763516416,36*1024**3)
        assert jax.default_backend()=='gpu'and len(jax.devices())==1;out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(plan=PLAN,step=step,maximum_new_calls=24,raw_primary=True,actor_manifest_sha256=sha(manifest),
            scoring_manifest_sha256=sha(scoring),original_evaluation_contract_sha256=sha(contract),authority_sha256=sha(authority_path),
            source_inference_sha256=transfer['inference_sha256'],resources=resource,provider_sha256=sha(Path(__file__).with_name('v92_provider.py')),
            no_native_or_optimizer=True,no_privileged_fields_passed_to_provider=True))
        try:
            assets=root/'F0/PACKAGE';load=time.monotonic()
            model=Provider(checkpoint,inference_sha256=transfer['inference_sha256'],statistics=assets/'STATISTICS.json',
                statistics_sha256=sha(assets/'STATISTICS.json'),tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=stream_arrays)
            write(out/'LOAD_ACTUAL.json',dict(provider=model.identity,seconds=time.monotonic()-load,PID=os.getpid()))
            results=[]
            for actor,context in zip(actors,contexts['rows'],strict=True):
                assert actor['id']==context['id'];packet_path=folder/actor['file'];assert sha(packet_path)==actor['sha256']
                with np.load(packet_path,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
                assert set(packet)=={'state_eef10','body_rgb','wrist_rgb','T_policy_from_mount'}
                append(out/'MODEL_CALLS.jsonl',dict(kind='START',id=actor['id'],noise_id=actor['noise_id'],packet_sha256=actor['sha256']))
                started=time.monotonic();value=model.predict(packet['state_eef10'],[packet['body_rgb'],packet['wrist_rgb']],actor['prompt'],packet['T_policy_from_mount'],noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
                action=value['physical_H40'];assert action.shape==(40,10)and np.isfinite(action).all()
                file=out/(actor['id']+'.npz')
                with file.open('xb')as f:np.savez(f,physical_H40=action,normalized=value['normalized'])
                append(out/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',id=actor['id'],actual_noise_sha256=value['actual_noise_sha256'],
                    output_sha256=sha(file),seconds=time.monotonic()-started))
                metrics=score(action,packet,context,actor['previous_reference'])
                row=dict(id=actor['id'],phase=context['phase'],group=context['group'],family=context['family'],episode=context['episode'],
                    packet_sha256=actor['sha256'],actual_noise_sha256=value['actual_noise_sha256'],output_sha256=sha(file),metrics=metrics)
                results.append(row);write(out/(actor['id']+'.json'),row);print('V92_FIXED_DIAG',step,actor['id'],metrics['original_envelope']['original_full_H40_pass'],not metrics['jaw']['original_execution_speed_exceeded'],flush=True)
            summary={}
            for group in('APPROACH_DESCEND','CLOSE','LIFT','HOLD'):
                rows=[r for r in results if r['group']==group];assert len(rows)==6
                summary[group]=dict(n=6,geometry_pass=sum(r['metrics']['original_envelope']['original_full_H40_pass']for r in rows),
                    G7_pass=sum(not r['metrics']['jaw']['original_execution_speed_exceeded']for r in rows),
                    p10_up_mean_mm=float(np.mean([r['metrics']['p10_highest_z_mm']for r in rows])),
                    p10_jaw_change_mean_mm=float(np.mean([r['metrics']['p10_candidate_jaw_change_mm']for r in rows])))
            write(out/'ACTUAL.json',dict(status='FIXED24_REAL_TARGET_ONLY_RAW_DIAGNOSTIC_COMPLETE_NOT_NATIVE_ADMISSION',plan=PLAN,step=step,arm=arm,
                time_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),rows=results,summary=summary,
                actual_new_model_calls=24,fixed_offline_cumulative=authority['prior_fixed_offline_actual']+24,optimizer_updates=0,physics_ticks=0,native_attempts=0,
                actual_raw_inference_sha256=transfer['inference_sha256'],R4_matched_baseline='PENDING_SEPARATE_SAME24',
                cold_repeat_qualification='INITIAL_BASE_CROSS_PROCESS_DIFFERENCE_PRESERVED; CANDIDATE_NOT_AUTOMATICALLY_QUALIFIED',
                full24_all_geometry_G7_legal=all(r['metrics']['original_envelope']['original_full_H40_pass']and not r['metrics']['jaw']['original_execution_speed_exceeded']for r in results),
                native_admission=False,no_action_repair_or_retiming=True))
        except BaseException as e:
            write(out/'FAILURE.json',dict(error_type=type(e).__name__,error=str(e),ledger=str(out/'MODEL_CALLS.jsonl'),unknown_calls_not_repeated=True,optimizer_updates=0,physics_ticks=0));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('step',type=int)
    p.add_argument('--arm',choices=('CONTROL','TREATMENT'));p.add_argument('--attempt',choices=('01','02','03'),default='01')
    p.add_argument('--stream-arrays',action='store_true')
    run(**vars(p.parse_args()))
