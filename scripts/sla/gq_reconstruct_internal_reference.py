"""Audit source-reconstructed internal jaw references against actual controls.

This is causal replay of a hash-bound reference law, not a direct internal
state measurement, physics replay or new Teacher label. Direct telemetry stays
missing and must not be claimed recovered simply because this audit passes.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

RECORD=struct.Struct('<QQdIIQQQQQ96d')


def first_pre_state(path):
    with path.open('rb')as f:
        header=f.read(16);assert header[:8]==b'WM02IT01'
        size,cap=struct.unpack('<II',header[8:]);assert size==RECORD.size
        while blob:=f.read(size):
            assert len(blob)==size;a=RECORD.unpack(blob)
            if a[3]==11:
                assert a[9]==1 and a[4]>=79
                return np.asarray(a[10:51]),np.asarray(a[51:89])
    raise ValueError('ORIGINAL_FIRST_PRESTEP_STATE_MISSING')


def run(root):
    import mujoco
    from go2arx5_vla.world_model.multitask_state_v6 import packets
    output=root/'GQ/GQ_INTERNAL_REFERENCE_RECONSTRUCTION_ACTUAL.json';assert not output.exists()
    context=json.loads((root/'F3_DIAG24_CONTEXT_R2/CONTEXT.private.json').read_bytes())['rows']
    actors=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']
    context=[dict(row,id=actor['id'])for row,actor in zip(context,actors,strict=True)]
    cases={}
    for row in context:
        label=Path(row['label_source']['path']);assert sha(label)==row['label_source']['sha256']
        case=next(p for p in label.parents if(p/'EXECUTION_SPEC.json').exists())
        cases.setdefault(str(case),[]).append(row)
    results=[];anchors={}
    for case_name,wanted in cases.items():
        case=Path(case_name);spec_path=case/'EXECUTION_SPEC.json';spec=json.loads(spec_path.read_bytes())
        library=Path(spec['outer_library']);expected='1d40b6c8c1060df9010f20cf6fe03bad62ac6ec9e0867e993a95a871108f375e'
        assert spec['frozen_files'][str(library)]==sha(library)==expected
        model=mujoco.MjModel.from_binary_path(spec['model_path'])
        qidx=[int(model.jnt_qposadr[model.joint('task_'+s+'_slide').id])for s in('left','right')]
        vidx=[int(model.jnt_dofadr[model.joint('task_'+s+'_slide').id])for s in('left','right')]
        folder=case/'native-01';trace=folder/'init.trace';qprev,vprev=first_pre_state(trace)
        target=[float(qprev[i])for i in qidx];commands={};previous_end=None;lastseq=-1
        path=folder/'MOBILE_SAMPLES.private.jsonl'
        for line in path.read_text().splitlines():
            x=json.loads(line);start=x['native_start_step'];end=x['native_end_step'];seq=x['gripper_command']['sequence']
            assert end-start==x['ticks']==25 and seq==lastseq+1
            assert abs(x['gripper_command']['source_native_s']-.002*start)<1e-8
            if previous_end is not None:assert start==previous_end
            commands[start+1]=dict(width_m=.044*x['installed_EEF10'][9],sequence=seq,expiry=.002*start+.4)
            previous_end=end;lastseq=seq
        wanted_ticks={x['actual_native_step']:x for x in wanted};assert len(wanted_ticks)==len(wanted)
        width=None;expiry=-1.;maxerr=0.;first_bad=None;count=0;saturations=0
        for packet in packets(folder/'state.bin.journal'):
            step=packet['step'];assert step==count+1
            before_time=.002*(step-1)
            if step in commands:width=commands[step]['width_m'];expiry=commands[step]['expiry']
            for i in range(2):
                desired=width if width is not None and before_time<=expiry else target[i]
                delta=desired-target[i];limit=.04*.002
                target[i]+=max(-limit,min(limit,delta))
            expected_ctrl=np.clip(400*(np.asarray(target)-qprev[qidx])-3*vprev[vidx],-8.,8.)
            actual=np.asarray(packet['ctrl'])[18:20];error=float(np.max(abs(expected_ctrl-actual)))
            if error>1e-10 and first_bad is None:first_bad=dict(step=step,error_N=error)
            maxerr=max(maxerr,error);saturations+=int(np.any(abs(actual)>=8-1e-9))
            if step in wanted_ticks:
                row=wanted_ticks[step];previous=row['previous_confirmed_command']['width_m']
                anchors[row['id']]=dict(id=row['id'],native_step=step,source_reconstructed_internal_reference_m=list(target),
                    last_actual_consumed_external_width_m=previous,
                    reconstructed_internal_minus_previous_m=(np.asarray(target)-previous).tolist(),
                    reconstruction_ctrl_max_error_through_anchor_N=maxerr,earliest_ctrl_disagreement=first_bad,
                    provenance='SOURCE_RECONSTRUCTED_FROM_PAST_COMMANDS_AND_ORIGINAL_FIRST_PRESTEP; NOT_DIRECT_TELEMETRY',
                    no_future_command_after_anchor_used=True)
            qprev=np.asarray(packet['qpos']);vprev=np.asarray(packet['qvel']);count+=1
        result=json.loads((case/'RESULT.private.json').read_bytes());assert count==result['actual_native_integrations']
        results.append(dict(case=case.name,source_spec_SHA256=sha(spec_path),driver_SHA256=expected,
            commands_SHA256=sha(path),first_pre_state_trace_SHA256=sha(trace),journal_SHA256=sha(folder/'state.bin.journal'),
            actual_native_ticks_audited=count,maximum_expected_actual_motor_ctrl_error_N=maxerr,
            first_disagreement=first_bad,source_replay_matches_all_actual_motor_controls=maxerr<=1e-10,
            motor_saturated_samples=saturations))
    assert len(anchors)==24
    write(output,dict(status='CAUSAL_SOURCE_INTERNAL_REFERENCE_REPLAY_VALIDATED_AGAINST_RECORDED_MOTOR_CONTROLS',
        cases=results,anchors=[anchors[x['id']]for x in context],
        all_case_control_replays_match=all(x['source_replay_matches_all_actual_motor_controls']for x in results),
        actual_archived_internal_reference_directly_measured=False,
        source_reconstruction_not_new_actor_state_or_training_label=True,
        maximum_anchor_difference_from_previous_command_mm=max(abs(v)*1000 for a in anchors.values()for v in a['reconstructed_internal_minus_previous_m']),
        new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(cases=len(results),actual_archived_ticks=sum(x['actual_native_ticks_audited']for x in results),
        max_control_error_N=max(x['maximum_expected_actual_motor_ctrl_error_N']for x in results),
        all_match=all(x['source_replay_matches_all_actual_motor_controls']for x in results),
        max_anchor_delta_mm=max(abs(v)*1000 for a in anchors.values()for v in a['reconstructed_internal_minus_previous_m']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
