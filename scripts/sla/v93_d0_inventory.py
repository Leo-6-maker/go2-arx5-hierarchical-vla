"""Read existing98 provenance and only missing label metadata; no RGB or inverse replay."""
import argparse,collections,hashlib,io,json,tarfile
from pathlib import Path
import numpy as np


def run(root):
    base=root.parent;out=root/'V93/D0_INVENTORY_02';assert not out.exists();out.mkdir(mode=0o700)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    package=base/'slago2-embodiment-a93-r3-hub-20261127-01';index=package/'index.json'
    assert sha(index)=='9d9396b503064b9fc94646db1e38c0c3a3ca1a1a24b254310644bd21fca43f56'
    inventory=json.loads(index.read_bytes())['episodes']
    prior=base/'sla-v9-base-multisource-20261129-01/REPLAY_CODE/PRIOR96.json'
    cases={r['episode']:Path(r['canonical_original_case'])for r in json.loads(prior.read_bytes())['episodes']}
    replay=base/'sla-v9-base-multisource-20261129-01/P2_FULL98_PHYSICAL_REPLAY/ACTUAL.json'
    verified=json.loads(replay.read_bytes());assert verified['status']=='FULL98_V9_STATS_REAL_COMMAND_REPLAY_PASS'
    by_name={r['episode']:r for r in verified['episodes']};assert len(by_name)==98
    for folder,native in [('v7-d1-early-native-cold-20261128-01','V7-D1-EARLY-NATIVE-01'),
                          ('v7-d1-early-second-red-cold-20261128-01','V7-D1-EARLY-NATIVE-03')]:
        cold=base/folder;manifest=json.loads((cold/'MANIFEST.json').read_bytes());ep,=manifest['episodes']
        label=cold/ep['labels']['file'];assert sha(label)==ep['labels']['sha256']
        inventory.append(dict(episode=ep['id'],split='EXISTING_EARLY_RECOVERY_TRAIN',skill='early_recovery',
            task=ep.get('task','EARLY_RECOVERY'),windows=ep['windows'],labels_direct=str(label),
            T_policy_from_mount=ep['T_policy_from_mount'],label_source_sha256=ep['labels']['sha256']))
        cases[ep['id']]=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01')/native/ep['id']
    assert len(inventory)==98 and len({r['episode']for r in inventory})==98
    a3=json.loads((base/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json').read_bytes())
    selected={r['episode']for r in a3['selected']};current=set()
    f0=[json.loads(x)for x in(root/'F0/PACKAGE/ROWS.jsonl').read_text().splitlines()]
    current={r['episode']for r in f0};assert current==selected and len(current)==20
    causal=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/v71-c1-context-readback.vnga1s11/CONTEXT8245.npz')
    assert sha(causal)=='f2228bc99bd6b80636029a9c38beeda8423a87ce007a95948b0c39e35b01042e'
    with np.load(causal,allow_pickle=False)as f:causal_values={k:f[k]for k in ['native_step','previous_actual_width_m','valid']}
    result=[];metadata_bytes=0;offset=0;reused=0
    for i,ep in enumerate(inventory):
        name=ep['episode'];proof=by_name[name];case=cases[name]
        assert sha(case/'RESULT.private.json')==proof['result_sha256']
        spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());condition=spec.get('mobile_condition',{})
        prior_metadata=root/'V93/D0_INVENTORY_01'/(name+'.npz')
        if prior_metadata.exists():
            with np.load(prior_metadata,allow_pickle=False)as f:values={k:f[k]for k in f.files}
            label_sha=None;archive_sha=ep.get('archive_sha256');reused+=1
        elif 'labels_direct'in ep:
            data=Path(ep['labels_direct']).read_bytes();archive_sha=None
            label_sha=hashlib.sha256(data).hexdigest();metadata_bytes+=len(data)
            with np.load(io.BytesIO(data),allow_pickle=False)as f:
                values={k:f[k]for k in ['valid','phase','native_step','state_eef10']}
        else:
            with tarfile.open(package/ep['path'],'r:')as tar:
                member=next(m for m in tar if m.name=='labels.npz')
                data=tar.extractfile(member).read()
            archive_sha=ep['archive_sha256']
            label_sha=hashlib.sha256(data).hexdigest();metadata_bytes+=len(data)
            with np.load(io.BytesIO(data),allow_pickle=False)as f:
                values={k:f[k]for k in ['valid','phase','native_step','state_eef10','prior_actual_width_m','actual_width_m']}
        n=len(values['native_step']);assert n==proof['windows']
        assert np.array_equal(values['native_step'],causal_values['native_step'][offset:offset+n])
        assert causal_values['valid'][offset:offset+n].all()
        if 'prior_actual_width_m'not in values:values['prior_actual_width_m']=causal_values['previous_actual_width_m'][offset:offset+n]
        assert np.array_equal(values['prior_actual_width_m'],causal_values['previous_actual_width_m'][offset:offset+n])
        width_available='actual_width_m'in values
        if not width_available:values['actual_width_m']=np.full((n,40),np.nan)
        offset+=n
        support=values['valid'];assert int(support.sum())==proof['valid_action_points']
        phases=values['phase'];steps=values['native_step'];assert np.all(np.diff(steps)>0)
        runs=[]
        for j in range(n):
            if j==0 or phases[j]!=phases[j-1]or steps[j]-steps[j-1]!=250:
                runs.append(dict(phase=str(phases[j]),start_row=j,end_row=j,start_step=int(steps[j]),end_step=int(steps[j])))
            else:runs[-1].update(end_row=j,end_step=int(steps[j]))
        small=out/(name+'.npz')
        with small.open('xb')as f:np.savez(f,**values)
        mode=condition.get('mode','UNSPECIFIED_IN_ORIGINAL_CASE')
        same_task=ep.get('task')=='HOLD-blue' and mode=='M_FREE'
        row=dict(episode=name,split=ep['split'],skill=ep.get('skill'),task=ep.get('task'),mode=mode,
            family=condition.get('family'),scene_lineage=condition.get('scene_lineage'),source_reference_episode=condition.get('source_reference_episode'),
            source_scene_hash=ep.get('scene_group_sha256'),windows=n,supported_points=int(support.sum()),
            same_M_FREE_blue_HOLD=same_task,in_current_Control20=name in current,
            physical_replay_previously_passed=True,new_inverse_replay=False,original_case=str(case),
            case_spec_SHA256=sha(case/'EXECUTION_SPEC.json'),case_result_SHA256=proof['result_sha256'],
            actual_native_command_SHA256=proof['native_commands_sha256'],actual_native_sample_SHA256=proof['native_samples_sha256'],
            archived_labels_SHA256=label_sha,archive_previously_verified_SHA256=archive_sha,
            prior_metadata_reused_SHA256=sha(prior_metadata)if prior_metadata.exists()else None,
            full_future_command_width_in_original_npz=width_available,
            missing_future_width_is_NaN_not_expert_label=not width_available,
            labels_metadata_file=small.name,labels_metadata_SHA256=sha(small),
            phase_counts=dict(collections.Counter(map(str,phases))),contiguous_phase_events=runs,
            native_query_step_differences=dict(collections.Counter(map(str,np.diff(steps)))),
            task_instruction_id=spec.get('task_instruction_id'),
            original_training_eligible=bool(spec.get('expert_training_eligible')),
            object_half_sizes=spec.get('multitask_geometry',{}).get('object_half_sizes'),
            condition=condition,old_model_exposure_beyond_current_Control='NOT_FRESHLY_RECHECKED',
            native_or_new_training_admission=False)
        result.append(row)
    assert sum(r['windows']for r in result)==8245 and sum(r['supported_points']for r in result)==323920
    same=[r for r in result if r['same_M_FREE_blue_HOLD']]
    summary=dict(status='V93_D0_98_EPISODES_8245_WINDOWS_METADATA_AND_PROVENANCE_AUDIT_COMPLETE_NO_NEW_TRAINING',
        episodes=98,windows=8245,supported_points=323920,
        tasks=dict(collections.Counter(str(r['task'])for r in result)),modes=dict(collections.Counter(str(r['mode'])for r in result)),
        splits=dict(collections.Counter(r['split']for r in result)),
        same_M_FREE_blue_HOLD_episodes=len(same),same_task_current_Control20=sum(r['in_current_Control20']for r in same),
        same_task_additional_existing_episodes=[r['episode']for r in same if not r['in_current_Control20']],
        unique_scene_hashes=len({r['source_scene_hash']for r in result if r['source_scene_hash']}),
        unique_source_reference_strategies=len({r['source_reference_episode']for r in result if r['source_reference_episode']}),
        phase_event_counts=dict(collections.Counter(e['phase']for r in result for e in r['contiguous_phase_events'])),
        phase_window_counts=dict(sum((collections.Counter(r['phase_counts'])for r in result),collections.Counter())),
        labels_only_bytes_read=metadata_bytes,reused_prior_completed_metadata_episodes=reused,
        existing_C1_all8245_causal_previous_commands_exact_order_match=True,
        missing_early214_future_width_requires_actual_native_ledger=True,
        no_RGB_decode_or_full_archive_hash_repetition=True,
        original_INDEX_SHA256=sha(index),prior_full98_replay_SHA256=sha(replay),
        protocol_no_DEV_TEST_reclassification=True,no_new_data_role_admission=True,
        unique_phase_event_counts_not_independent_teacher_strategy_claim=True,
        original_model_usage_history_not_implied_by_stock_membership=True,
        rows=result,new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0)
    (out/'ACTUAL.json').open('x').write(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items()if k!='rows'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
