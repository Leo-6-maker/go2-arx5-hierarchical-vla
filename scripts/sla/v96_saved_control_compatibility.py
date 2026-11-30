"""V96 closed-card Control/zero-head consumption replay; no new forward or admission."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from go2arx5_vla.sla_adapter.codec_v1 import Quantiles, pad32
from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
from go2arx5_vla.sla_adapter.dense_g7_v6 import label_margin_report
from scripts.sla.m38_native_link_v1 import compile_link
from scripts.pi0292.eval_contract import matrix10
from scripts.pi0291_arx5_data.native_dataset import pose10
from v94_r4_experience_prepare import read, ref, sha, write
from v95_action_credit_compatibility import screen
import f7_bounded_decoder as head


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def run(root):
    stage=root/'V96/ENTRY_02';closed=read(stage/'STAGE_CLOSE_ACTUAL.json')
    assert closed['unknown_native_results']==0 and closed['worker_exit']==0
    assert all(read(p)['status']=='CLOSED'for p in stage.rglob('LEASE.json'))
    archive=read(root/'V96/RECAP_REAL_ARCHIVE_01/ACTUAL.json')
    assert archive['new_feature_archives_verified']==sum(c['model_requests']for c in closed['results'])
    roster=read(root/'V95/SE0_01/ROSTER.json')
    assert sha(Path(head.__file__))==roster['behavior']['decoder_SHA256']
    stats_path=root/'F0/PACKAGE/STATISTICS.json';stats=read(stats_path)['roles']['actions']
    quant=Quantiles(stats['q01'],stats['q99'])
    out=root/'V96/SAVED_CONTROL_COMPAT_01';assert not out.exists();out.mkdir(mode=0o700)
    audits=[];diagnostics=[];summaries=[]
    for card in closed['results']:
        case=Path(card['result']['path']).parent;result=read(case/'RESULT.private.json');spec=read(case/'EXECUTION_SPEC.json')
        assert sha(case/'RESULT.private.json')==card['result']['sha256']
        assert spec['v96_behavior']=='F7_B250_DIAGNOSTIC' and spec['mobile_condition']['mode']=='M_FREE'
        commands=lines(case/'native-01/COMMANDS.private.jsonl')
        wires={c['wire_sha256']:c for c in commands if c.get('phase')=='installed'}
        warmup_base=next(np.asarray(e['poses'][0][7:]) for c in wires.values() for e in c['evidence']
                         if e.get('kind')=='installed' and len(e['poses'][0])==14)
        samples={s['native_start_step']:s for s in lines(case/'native-01/MOBILE_SAMPLES.private.jsonl')}
        sample_ends={s['native_end_step']:s for s in samples.values()}
        accepted_by_step={c['native_step']:c for c in commands if c.get('phase')=='mobile-accepted-boundary-050'}
        queries=sorted((case/'native-01/g7-queries').iterdir(),key=lambda p:int(p.name))
        first=len(audits);diag_first=len(diagnostics)
        for query in queries:
            meta=read(query/'INPUT_META.private.json');q=read(query/'QUERY_ACTUAL.private.json')
            assert sha(query/'INPUT.npz')==meta['input']['sha256']
            assert sha(Path(q['action']['path']))==q['action']['sha256']
            with np.load(query/'INPUT.npz',allow_pickle=False)as f:i={k:f[k].copy() for k in f.files}
            with np.load(q['action']['path'],allow_pickle=False)as f:
                physical=f['physical_H40'].copy();normalized=f['normalized'].copy()
            assert normalized.shape==(1,40,32)and np.isfinite(normalized).all()
            # This is the exact original Provider.predict host decode of an already
            # saved real network result. No model, image encoder or new noise runs.
            raw=GripLogitCodec(i['T_policy_from_mount']).decode(i['state_eef10'],pad32(quant.unnormalize(normalized[0,:,:7])))
            assert np.array_equal(raw[:,:9],physical[:,:9])
            previous=float(i['previous_width_m']);assert previous==meta['previous_reference']['width_m']
            widths=.002+.040*physical[:,9]
            zero=head.numpy_decode(raw[None],np.array([previous]),np.zeros((1,40)))['physical_H40'][0]
            assert np.array_equal(zero[:,:9],physical[:,:9])
            diagnostics.append(dict(episode=card['id'],query=int(query.name),native_tick=meta['native_step'],
                                    previous_actual_width_mm=1000*previous,
                                    actual_prefix_min_width_mm=float(1000*widths[:10].min()),
                                    actual_suffix_min_width_mm=float(1000*widths[10:].min()),
                                    actual_prefix_end_delta_mm=float(1000*(widths[9]-previous)),
                                    actual_suffix_min_delta_mm=float(1000*(widths[10:].min()-previous)),
                                    zero_prefix_end_delta_mm=float(1000*(.002+.040*zero[9,9]-previous)),
                                    saved_Control_normalized_SHA256=__import__('hashlib').sha256(normalized.tobytes()).hexdigest(),
                                    exact_recovered_Control_nonjaw=True, action=q['action'],input=meta['input']))
            # Final success lacks next RGB; final STOP has a partial command.
            # Neither is silently promoted into the complete-transition cohort.
            if query==queries[-1]:continue
            assert q['full_H40_compiled'] and q['full_P10'] and q['confirmed_atoms']==10
            first_wire=wires[q['install_ACKs'][0]['wire_sha256']]
            task_dims={len(p) for ack in q['install_ACKs'] for p in wires[ack['wire_sha256']]['evidence'][0]['poses']}
            assert task_dims in [{7},{14}]
            # The actual task calls install(adapter,preview,None): EEF-only task
            # wire, with separate base commands. The constructor's unused base
            # metadata is read from a real warmup wire, never invented as zero.
            base=np.asarray(first_wire['evidence'][0]['poses'][0][7:]) if task_dims=={14} else warmup_base
            assert base.shape==(7,)
            for ack in q['install_ACKs']:
                for pose in wires[ack['wire_sha256']]['evidence'][0]['poses']:
                    if len(pose)==14:assert np.array_equal(base,np.asarray(pose[7:]))
            view=out/(card['id']+'_'+query.name);view.mkdir(mode=0o700)
            previous_two=[sample_ends[meta['native_step']-25],sample_ends[meta['native_step']]]
            with(view/'MOBILE_SAMPLES.private.jsonl').open('x')as stream:
                for sample in previous_two:stream.write(json.dumps(sample)+'\n')
            history=[]
            for sample in previous_two:
                boundary=accepted_by_step.get(sample['native_end_step'])
                if boundary is not None:
                    pose=np.eye(4);pose[:3,3]=boundary['accepted_pose7'][:3]
                    pose[:3,:3]=Rotation.from_quat(boundary['accepted_pose7'][3:7]).as_matrix()
                else:
                    # The penultimate warmup atom predates boundary export;
                    # its real endpoint command and exact solver hashes exist.
                    assert query==queries[0] and sample['native_end_step']==5678
                    assert sample['solver_exact_installed_targets']
                    pose=matrix10(sample['target_endpoint_EEF10'])
                history.append(dict(end_native_step=sample['native_end_step'],pose=pose))
            adapter=SimpleNamespace(spec=spec,base_pose_hold=base,reference_history=history,output=view)
            prepared=dict(observation=SimpleNamespace(values_for=lambda pin:i),metadata=meta,previous_reference=meta['previous_reference'])
            actual_sample=dict(tcp=np.asarray(sample_ends[meta['native_step']]['actual_TCP']))
            program,actual_evidence,_=compile_link(adapter,prepared,actual_sample,i['accepted_reference_TCP'],dict(action=q['action']))
            candidate_file=view/'ZERO_HEAD_COUNTERFACTUAL_CPU_ONLY.npz'
            with candidate_file.open('xb')as f:np.savez_compressed(f,physical_H40=zero,normalized=normalized)
            candidate,candidate_evidence,speed=compile_link(adapter,prepared,actual_sample,i['accepted_reference_TCP'],dict(action=ref(candidate_file)))
            assert not speed['original_execution_speed_exceeded'] or candidate_evidence.get('link_retiming_qualified')
            timing_keys=['link_retiming_qualified','original_knot_atoms','bridge_s','source_time_stretch']
            same_timing=all(actual_evidence.get(k)==candidate_evidence.get(k)for k in timing_keys)
            support=np.zeros((1,40),bool);support[:,:10]=True
            inverse_error=None;inverse=None
            try:
                inverse=head.inverse_supported(raw[None],np.array([previous]),widths[None],support)
                assert inverse['maximum_supported_error_m']<=1e-12
            except ValueError as error:
                # A saved normalized command can round one float unit outside
                # the analytic Teacher interval. Retain this strict rejection:
                # neither clip the real command nor invent its inverse logits.
                inverse_error=str(error)
            actual_poses=[];candidate_poses=[];ticks=[];max_replay=0.;max_jaw=0.;desired_vs_emitted=0.
            for k,confirmed in enumerate(q['confirmed_intervals']):
                tick=confirmed['native_start_step'];sample=samples[tick]
                assert sample['ticks']==25 and sample['safety_valid'] and confirmed['native_end_step']==tick+25
                assert sample['installed_reference_sha256'] in wires
                assert sample['installed_reference_sha256']==confirmed['accepted_boundary']['accepted_wire_sha256']
                max_replay=max(max_replay,float(np.max(abs(program.preview(k)[0,:9]-sample['installed_EEF10'][:9]))),
                               float(np.max(abs(program.preview(k)[1,:9]-sample['target_endpoint_EEF10'][:9]))))
                emitted=.044*program.preview(k)[0,9]
                max_jaw=max(max_jaw,abs(.044*sample['installed_EEF10'][9]-emitted),
                            abs(confirmed['emitted_gripper_width_m']-emitted))
                desired_vs_emitted=max(desired_vs_emitted,abs(emitted-widths[k]))
                accepted=confirmed['accepted_boundary'];assert accepted['exact_receiver_knot']
                a=np.eye(4);a[:3,3]=accepted['accepted_pose7'][:3];a[:3,:3]=Rotation.from_quat(accepted['accepted_pose7'][3:7]).as_matrix()
                actual_poses.append(a);candidate_poses.append(matrix10(candidate.preview(k)[1]));ticks.append(tick)
            assert max_replay<=1e-12 and max_jaw<=1e-12
            common=dict(start_ticks=np.array(ticks),candidate_start_ticks=np.array(ticks),
                mode='M_FREE',candidate_mode='M_FREE',actual_ACK=True,candidate_compiler_verified=True,
                other_channels_semantically_equal=same_timing,frame_and_units_equal=True,actual_supported=np.ones(10,bool))
            nonjaw=screen(np.array(actual_poses),np.array(candidate_poses),**common,jaw_inverse_valid=True)
            direct=not actual_evidence.get('link_retiming_qualified',False)
            inverse_known=bool(inverse_error is None and direct and desired_vs_emitted<=1e-12)
            semantic=screen(np.array(actual_poses),np.array(candidate_poses),**common,jaw_inverse_valid=inverse_known)
            audits.append(dict(episode=card['id'],query=int(query.name),native_tick=meta['native_step'],
                               complete_transition=True,action_representation_compatible=semantic['compatible'],screen=semantic,
                               nonjaw_reference_equivalence=nonjaw,strict_canonical_jaw_inverse_valid=inverse_error is None,
                               strict_canonical_jaw_inverse_rejection=inverse_error,
                               full_H40_original_compiler_replay_max_abs=max_replay,jaw_actual_command_replay_max_error_m=max_jaw,
                               jaw_prefix_inverse_error_m=None if inverse is None else inverse['maximum_supported_error_m'],
                               decoded_first10_vs_actually_emitted_jaw_max_difference_m=desired_vs_emitted,
                               jaw_full_consumer_inverse_verified=inverse_known,
                               scheduled_jaw_indices=list(range(10)),scheduled_EEF_endpoint_indices=list(range(1,11)),
                               raw_source_indices_require_actual_link_timing_mapping=not direct,
                               actual_task_wire_dimensions=sorted(task_dims),
                               warmup_base_is_unused_compiler_metadata_when_task_EEF_only=task_dims=={7},
                               actual_vs_zero_head_source_timing_equal=same_timing,
                               actual_link_timing={k:actual_evidence.get(k)for k in timing_keys},
                               zero_head_link_timing={k:candidate_evidence.get(k)for k in timing_keys},
                               prefix_and_neural_logits_saved_and_verified=True,no_new_Control_forward=True,
                               advantage_indicator=None,Actor_label_admitted=False,
                               denied_actor_reason='VALUE_SUPPORT_AND_VALUE_GATE_NOT_PASSED_NO_ADVANTAGE_LABEL',
                               actual_selected_controller_policy_identity='NOT_EXPORTED_DERIVED_ONLY',
                               input=meta['input'],action=q['action'],query_actual=ref(query/'QUERY_ACTUAL.private.json')))
        current=audits[first:];diag=diagnostics[diag_first:]
        summaries.append(dict(episode=card['id'],queries=len(diag),complete_transitions=len(current),
                              compatible_complete_transitions=sum(a['action_representation_compatible']for a in current),
                              nonjaw_equivalent_complete_transitions=sum(a['nonjaw_reference_equivalence']['compatible']for a in current),
                              strict_inverse_rejected=sum(not a['strict_canonical_jaw_inverse_valid']for a in current),
                              outcome='SUCCESS'if(result.get('detail')or{}).get('task_success')else'FAILURE',critic_role=spec['v96_critic_role'],
                              actual_prefix_closure_over_0p1mm_queries=sum(a['actual_prefix_end_delta_mm']<-.1 for a in diag),
                              suffix_only_closure_over_0p1mm_queries=sum(a['actual_prefix_end_delta_mm']>=-.1 and a['actual_suffix_min_delta_mm']<-.1 for a in diag),
                              descriptive_0p1mm_cut_not_a_safety_or_admission_gate=True,
                              minimum_prefix_width_mm=min(a['actual_prefix_min_width_mm']for a in diag),
                              minimum_suffix_width_mm=min(a['actual_suffix_min_width_mm']for a in diag)))
    assert len(audits)==archive['new_complete_real_P10_transitions'] and len(diagnostics)==archive['new_value_observations']
    for name,value in [('ACTION_COMPATIBILITY.json',audits),('PREFIX_SUFFIX_DIAGNOSTICS.json',diagnostics),('EPISODE_SUMMARY.json',summaries)]:
        write(out/name,value)
    compatible=sum(a['action_representation_compatible']for a in audits)
    value=dict(status='REAL_SAVED_NORMALIZED_CONTROL_REDECODE_AND_CONSUMED_NONJAW_COMPATIBILITY_CPU',
               episodes=summaries,compatible_transitions=compatible,complete_transitions=len(audits),queries_redecoded=len(diagnostics),
               nonjaw_equivalent_transitions=sum(a['nonjaw_reference_equivalence']['compatible']for a in audits),
               actual_jaw_Actor_labels_admitted=0,advantage_indicators_created=0,
               value_gate_passed=False,policy_support_gate_passed=False,
               compatible_TRAIN_success_episodes=sum(x['critic_role']=='TRAIN'and x['outcome']=='SUCCESS'and x['compatible_complete_transitions']>0 for x in summaries),
               compatible_TRAIN_failure_episodes=sum(x['critic_role']=='TRAIN'and x['outcome']=='FAILURE'and x['compatible_complete_transitions']>0 for x in summaries),
               compatible_HELDOUT_episodes=sum(x['critic_role']=='HELDOUT'and x['compatible_complete_transitions']>0 for x in summaries),
               source_statistics=ref(stats_path),source_decoder=ref(Path(head.__file__)),
               source_compiler=ref(Path(__import__('inspect').getfile(compile_link))),
               ACTION_COMPATIBILITY=ref(out/'ACTION_COMPATIBILITY.json'),PREFIX_SUFFIX=ref(out/'PREFIX_SUFFIX_DIAGNOSTICS.json'),
               source=ref(Path(__file__)),new_model_calls=0,optimizer_updates=0,new_physics_ticks=0,
               earlier_raw_Control_not_archived_statement_refined=True,
               normalized_Control_was_archived_and_deterministically_recovers_raw=True,
               prefix_features_and_actual_head_logits_verified_from_new_capture=True,
               no_R4_motion_or_teacher_labels_silently_transferred=True,
               exact_controller_selected_policy_still_not_exported=True,
               no_causal_head_improvement_or_A_GATE_claim=True)
    write(out/'ACTUAL.json',value)
    print(json.dumps(dict(compatible=compatible,complete=len(audits),redecoded=len(diagnostics),episodes=summaries,new_network_calls=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);run(parser.parse_args().root)
