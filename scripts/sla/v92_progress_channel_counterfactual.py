"""Posthoc all-row CPU output-channel decomposition, never a deployed policy."""
import argparse,json,statistics
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import score
from v92_progress_compare import nonjaw_legal
from gq_reference_governor import generate


def candidate_legal(metrics,speed):
    channels=[(k,v)for path in metrics['original_envelope']['paths'].values()for k,v in path['channels'].items()]
    return all(v['peak_value']<=(speed if k=='finger_velocity'else v['threshold'])*(1+1e-10)for k,v in channels)and metrics['jaw']['maximum_speed_m_s']<=speed+1e-10


def run(root):
    out=root/'F5_CHANNEL_COUNTERFACTUAL_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    # All48rows/four fixed combinations; no selection by phase or oracle result.
    models={};count=0
    for panel,packet_name in [('FIXED','F3_DIAG24_PACKETS'),('EXTRA','F5_EXTRA24_PACKETS')]:
        packet_root=root/packet_name;actors=json.loads((packet_root/'ACTOR_MANIFEST.json').read_bytes())['packets']
        contexts=json.loads((packet_root/'SCORING_CONTEXT.private.json').read_bytes())['rows']
        folders={role:root/f'F5_{role}_{panel}_STEP0250_01'for role in ('CONTROL','F5')}
        records={role:json.loads((folder/'ACTUAL.json').read_bytes())['rows']for role,folder in folders.items()}
        results=[]
        for index,(actor,context)in enumerate(zip(actors,contexts,strict=True)):
            values={}
            for role,folder in folders.items():
                row=records[role][index];assert row['id']==actor['id']and row['packet_sha256']==actor['sha256']
                path=folder/(actor['id']+'.npz');assert sha(path)==row['output_sha256']
                with np.load(path,allow_pickle=False)as f:values[role]=f['physical_H40']
            assert records['CONTROL'][index]['actual_noise_sha256']==records['F5'][index]['actual_noise_sha256']
            p=packet_root/actor['file'];assert sha(p)==actor['sha256']
            with np.load(p,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            previous=actor['previous_reference'];qprev=float(previous['width_m']);teacher=np.asarray(context['teacher_corrected_nominal'])
            for eef,jaw in [('CONTROL','CONTROL'),('F5','F5'),('CONTROL','F5'),('F5','CONTROL')]:
                raw=values[eef].copy();raw[:,9]=values[jaw][:,9]
                assert np.array_equal(raw[:,:9],values[eef][:,:9])and np.array_equal(raw[:,9],values[jaw][:,9])
                original=score(raw,packet,context,previous)
                for transform in ('RAW','G40_GOVERNOR','G60_GOVERNOR'):
                    speed=.06 if transform=='G60_GOVERNOR'else .04
                    if transform=='RAW':action=raw
                    else:
                        proposal=generate(raw,qprev,[qprev,qprev],speed_m_s=speed);action=proposal['emitted_H40']
                        assert np.array_equal(action[:,:9],raw[:,:9])
                    metrics=original if transform=='RAW'else score(action,packet,context,previous)
                    # The original evaluator still runs all40points; only the
                    # named gripper-speed counterfactual uses its separate60.
                    for path,pv in original['original_envelope']['paths'].items():
                        for channel,m in pv['channels'].items():
                            if channel!='finger_velocity':assert m==metrics['original_envelope']['paths'][path]['channels'][channel]
                    predicted=.002+.040*float(action[9,9]);target=.002+.040*float(teacher[9,9])
                    result=dict(id=actor['id'],group=context['group'],eef_source=eef,jaw_source=jaw,transform=transform,speed_m_s=speed,
                        all_reference_checks_pass=bool(candidate_legal(metrics,speed)),nonjaw_unchanged=True,
                        nonjaw_pass=all(v['peak_value']<=v['threshold']*(1+1e-10)for path in metrics['original_envelope']['paths'].values()for k,v in path['channels'].items()if k!='finger_velocity'),
                        endpoint_error_mm=1000*abs(predicted-target),predicted_close=predicted<qprev,teacher_close=target<qprev,
                        maximum_jaw_distortion_mm=float(40*np.max(abs(action[:,9]-raw[:,9]))),
                        p10_endpoint_distortion_mm=float(40*abs(action[9,9]-raw[9,9])),
                        interval_reference_initialization='HYPOTHETICAL_INTERNAL_EQUAL_PREVIOUS_COMMAND; FIXED24_HAS_EARLIER_SOURCE_REPLAY_WITNESS; EXTRA_NOT_DIRECT_TELEMETRY',
                        original_raw_arrays_unchanged=True,not_a_single_neural_policy=(eef!=jaw),native_admitted=False)
                    results.append(result);count+=1
        summary=[]
        for eef,jaw in [('CONTROL','CONTROL'),('F5','F5'),('CONTROL','F5'),('F5','CONTROL')]:
            for transform in ('RAW','G40_GOVERNOR','G60_GOVERNOR'):
                subset=[x for x in results if(x['eef_source'],x['jaw_source'],x['transform'])==(eef,jaw,transform)];assert len(subset)==24
                close=[x for x in subset if x['group']=='CLOSE']
                summary.append(dict(eef=eef,jaw=jaw,transform=transform,legal=sum(x['all_reference_checks_pass']for x in subset),nonjaw=sum(x['nonjaw_pass']for x in subset),
                    CLOSE_MAE_mm=statistics.mean(x['endpoint_error_mm']for x in close),CLOSE_directions=sum(x['predicted_close']for x in close),
                    HOLD_legal=sum(x['all_reference_checks_pass']for x in subset if x['group']=='HOLD'),
                    maximum_distortion_mm=max(x['maximum_jaw_distortion_mm']for x in subset)))
        models[panel]=dict(summary=summary,rows=results,source_ACTUAL_SHA256={role:sha(folder/'ACTUAL.json')for role,folder in folders.items()})
    write(out/'ACTUAL.json',dict(status='ALL48_ROWS4_CHANNEL_COMBINATIONS3_REFERENCE_VARIANTS_CPU_DIAGNOSTIC_COMPLETE_NOT_POLICY_ADMISSION',
        evaluated_references=count,panels=models,posthoc_mechanism_not_preregistered_scientific_success=True,
        two_model_output_fusion_not_single_policy_or_weight_reconstruction=True,
        no_new_model_forward_optimizer_or_physics=True,phase_and_teacher_scoring_only_not_used_to_choose_composition=True,
        original_F5_raw_negative_and_Control_results_preserved=True,
        internal_reference_hypotheses_not_runtime_state_or_new_permission=True,
        task_timing_closure_HOLD_and_native_outcomes_not_tested=True,native_admitted=False,
        source_SHA256=sha(Path(__file__)),governor_source_SHA256=sha(Path(__import__('gq_reference_governor').__file__)),
        model_calls=0,optimizer_updates=0,physics_ticks=0))
    print(json.dumps(dict(evaluations=count,panels={k:v['summary']for k,v in models.items()},native_admitted=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
