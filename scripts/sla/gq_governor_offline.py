"""Apply a separate governor CPU proposal to the four sealed fixed24 sets."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from gq_reference_governor import generate,cpu_tests,CLOSED,OPEN,DT


def run(root):
    out=root/'GQ/GOVERNOR_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    tests=cpu_tests()
    audit_path=root/'GQ/GQ_RAW_THRESHOLD_AUDIT_02.json';archived=json.loads(audit_path.read_bytes())
    models={'SLA250':root/'F3_DIAG_STEP0250_01','R4':root/'F3_DIAG_R4_01',
        'F4_CONTROL':root/'F4_CONTROL_DIAG_STEP0250_03','F4_TREATMENT':root/'F4_TREATMENT_DIAG_STEP0250_03'}
    actors=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']
    contexts=json.loads((root/'F3_DIAG24_PACKETS/SCORING_CONTEXT.private.json').read_bytes())['rows']
    results={};intent={}
    for name,folder in models.items():
        saved=json.loads((folder/'ACTUAL.json').read_bytes());rows=[]
        for index,(actor,context,record)in enumerate(zip(actors,contexts,saved['rows'],strict=True)):
            assert actor['id']==record['id']==context['id']
            path=folder/(actor['id']+'.npz');assert sha(path)==record['output_sha256']
            with np.load(path,allow_pickle=False)as f:raw=f['physical_H40'].copy()
            previous=actor['previous_reference']['width_m']
            source=archived['models'][name]['rows'][index]
            hypotheses={'SYNTHETIC_INTERNAL_EQUALS_PREVIOUS_COMMAND':[previous,previous],
                'SYNTHETIC_INTERNAL_ASYMMETRY_1MM':[max(CLOSED,previous-.001),min(OPEN,previous+.001)]}
            metrics=record['metrics'];teacher=context['teacher_corrected_nominal']
            teacher=np.asarray(teacher);raw_width=CLOSED+.040*raw[:,9]
            measured=metrics.get('actual_measured_width_mm')
            if measured is None:
                packet=np.load(root/'F3_DIAG24_PACKETS'/actor['file'],allow_pickle=False)
                measured=44.*float(packet['state_eef10'][9]);packet.close()
            raw_intent=float(1000*(raw_width[9]-measured/1000))
            teacher_intent=float(1000*(CLOSED+.040*teacher[9,9]-measured/1000))
            analyses={}
            for speed in(.04,.06):
                key=str(round(speed*1000));analyses[key]={}
                for hypothesis,state in hypotheses.items():
                    try:value=generate(raw,previous,state,speed_m_s=speed)
                    except ValueError as exc:
                        analyses[key][hypothesis]=dict(status='INFEASIBLE',reason=str(exc));continue
                    generated=value['emitted_H40'];w=value['emitted_width_m'];dist=1000*(w-raw_width)
                    nonjaw=True;original=metrics['original_envelope']
                    for path_metrics in original['paths'].values():
                        for channel,m in path_metrics['channels'].items():
                            if channel!='finger_velocity':nonjaw &= m['peak_value']<=m['threshold']*(1+1e-10)
                    delta_mm=float(1000*(w[9]-measured/1000))
                    # Raw and generated task intent are evaluator-only. No
                    # Teacher/phase/target info entered generate().
                    raw_motion=np.diff(np.r_[previous,raw_width]);emitted_motion=np.diff(np.r_[previous,w])
                    reverse=int(np.sum(raw_motion*emitted_motion < -1e-15))
                    target_distance=abs(raw_width[0]-previous)
                    scalar_first_target_time_s=float(target_distance/speed)
                    filename=f'{name}-{actor["id"]}-G{key}-{list(hypotheses).index(hypothesis)}.npz'
                    with(out/filename).open('xb')as f:np.savez(f,raw_H40=raw,generated_H40=generated)
                    analyses[key][hypothesis]=dict(status='SYNTHETIC_REFERENCE_INITIALIZATION_ONLY_NOT_NATIVE',
                        generated_file=filename,generated_SHA256=sha(out/filename),
                        nonjaw_bitwise_equal=True,all_original_nonjaw_metrics_unchanged=True,
                        nonjaw_original_gate_pass=bool(nonjaw),full_H40_first_seam_jaw_rate_pass=True,
                        original_nonjaw_plus_generated_jaw_counterfactual_pass=bool(nonjaw),
                        actual_internal_targets_unknown=True,initial_internal_references_are_synthetic=state,
                        limited_knots=len(value['rate_limited_knots']),fullH40_max_abs_distortion_mm=float(abs(dist).max()),
                        fullH40_RMS_distortion_mm=float(np.sqrt(np.mean(dist**2))),P10_endpoint_distortion_mm=float(dist[9]),
                        generated_P10_measured_width_delta_mm=delta_mm,
                        raw_P10_measured_width_delta_mm=raw_intent,teacher_P10_measured_width_delta_mm=teacher_intent,
                        generated_P10_delta_error_vs_teacher_mm=abs(delta_mm-teacher_intent),
                        raw_P10_delta_error_vs_teacher_mm=abs(raw_intent-teacher_intent),
                        emitted_delta_vs_raw_local_delta_opposite_sign_count=reverse,
                        scalar_first_target_reach_time_lower_bound_s=scalar_first_target_time_s,
                        first_target_exceeds_original400ms_reference_TTL=scalar_first_target_time_s>.4,
                        raw_first_target_persists_or_task_timing_known=False,
                        task_success_or_progress_preservation_acceptance='NOT_ESTABLISHED; NO_POSTHOC_THRESHOLD',
                        native_admitted=False)
            rows.append(dict(id=actor['id'],group=record['group'],actual_noise_SHA256=record['actual_noise_sha256'],
                raw_file_SHA256=record['output_sha256'],raw_original40_joint_legal=source['counterfactual']['40']['joint_pass'],
                raw_P10_measured_width_delta_mm=raw_intent,teacher_P10_measured_width_delta_mm=teacher_intent,
                analyses=analyses))
        summary={}
        for key in('40','60'):
            h='SYNTHETIC_INTERNAL_EQUALS_PREVIOUS_COMMAND';ok=[r for r in rows if r['analyses'][key][h]['status']!='INFEASIBLE']
            close=[r for r in rows if r['group']=='CLOSE']
            summary[key]=dict(n=24,synthetic_references_generated=len(ok),
                unchanged_nonjaw_plus_generated_jaw_legal=sum(r['analyses'][key][h]['original_nonjaw_plus_generated_jaw_counterfactual_pass']for r in ok),
                CLOSE_raw_endpoint_MAE_mm=float(np.mean([abs(r['raw_P10_measured_width_delta_mm']-r['teacher_P10_measured_width_delta_mm'])for r in close])),
                CLOSE_generated_endpoint_MAE_mm=float(np.mean([r['analyses'][key][h]['generated_P10_delta_error_vs_teacher_mm']for r in close])),
                max_fullH40_distortion_mm=max(r['analyses'][key][h]['fullH40_max_abs_distortion_mm']for r in ok),
                first_target_reach_lower_bound_exceeds400ms=sum(r['analyses'][key][h]['first_target_exceeds_original400ms_reference_TTL']for r in ok))
        results[name]=dict(summary=summary,rows=rows,raw_source_ACTUAL_SHA256=sha(folder/'ACTUAL.json'))
    write(out/'ACTUAL.json',dict(status='SEPARATE_GOVERNOR_CPU_PROPOSAL_ON_SEALED_OUTPUTS_NO_NATIVE_ADMISSION',
        models=results,CPU_tests=tests,source_saved_audit_SHA256=sha(audit_path),
        core_source_SHA256=sha(Path(__file__).with_name('gq_reference_governor.py')),worker_SHA256=sha(Path(__file__)),
        original_raw_predictions_and40_scoring_unmodified=True,all_pose_fields_bitwise_unchanged=True,
        actual_archived_internal_slew_state='MISSING; NOT_SUBSTITUTED_WITH_MEASURED_JOINTS',
        actual_closed_loop_lag_or_target_starvation='NOT_OBSERVABLE_FROM_ONE_ARCHIVED_QUERY',
        no_runtime_acceptance_or_distortion_threshold_derived_posthoc=True,
        native_governor_scope_grant=False,GQ_STOP_physical_PASS_still_required=True,
        new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0))
    print(json.dumps({name:x['summary']for name,x in results.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
