"""Lock a small metadata-stratified Teacher replay audit; read true command/ACK intervals only."""
import argparse,hashlib,json,collections
from pathlib import Path
import numpy as np
from v93_upper_transition import transition,UpperInteraction


def run(root):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    data=root/'V93/D0_INVENTORY_02';inventory=json.loads((data/'ACTUAL.json').read_bytes())
    out=root/'V93/RL0_01';assert not out.exists();out.mkdir(mode=0o700)
    # One episode per task, plus both legacy recovery kinds. Selection uses
    # fixed identities/metadata before any transition or reward inspection.
    buckets=collections.defaultdict(list)
    for r in inventory['rows']:
        key=(r['task'],r['split'])
        buckets[key].append(r)
    selected=[min(group,key=lambda r:hashlib.sha256(r['episode'].encode()).hexdigest())for _,group in sorted(buckets.items())]
    (out/'ROSTER.json').open('x').write(json.dumps(dict(source_inventory_SHA256=sha(data/'ACTUAL.json'),
        selected=[dict(episode=r['episode'],task=r['task'],split=r['split'])for r in selected],
        selected_without_outcome_or_reward=True),indent=2)+'\n')
    summary=[];total=0;exclusions=collections.Counter()
    for ep in selected:
        case=Path(ep['original_case']);native=case/'native-01'
        assert sha(native/'MOBILE_SAMPLES.private.jsonl')==ep['actual_native_sample_SHA256']
        assert sha(native/'COMMANDS.private.jsonl')==ep['actual_native_command_SHA256']
        commands=[json.loads(x)for x in(native/'COMMANDS.private.jsonl').read_text().splitlines()]
        acknowledged={x['wire_sha256']for x in commands if x.get('phase')=='installed'and any(e.get('kind')=='installed'for e in x.get('evidence',[]))}
        samples=[json.loads(x)for x in(native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
        by_start={x['native_start_step']:x for x in samples};assert len(by_start)==len(samples)
        with np.load(data/ep['labels_metadata_file'],allow_pickle=False)as f:a={k:f[k]for k in f.files}
        assert sha(data/ep['labels_metadata_file'])==ep['labels_metadata_SHA256']
        records=[];used_ticks=set();missing=[]
        for i in range(len(a['native_step'])-1):
            start,end=map(int,a['native_step'][i:i+2])
            if end-start!=250:exclusions['NON250_QUERY_GAP']+=1;continue
            atoms=[]
            for step in range(start,end,25):
                if step not in by_start:break
                atom=dict(by_start[step]);atom['actual_installed_ACK']=atom['installed_reference_sha256']in acknowledged;atoms.append(atom)
            if len(atoms)!=10:exclusions['INCOMPLETE_NATIVE_ATOM_LEDGER']+=1;missing.append(start);continue
            assert not used_ticks.intersection(range(start,end));used_ticks.update(range(start,end))
            pre=dict(native_step=start,state_eef10=a['state_eef10'][i].tolist(),
                previous_actual_command_width_m=float(a['prior_actual_width_m'][i]),
                RGB=dict(source='EXISTING_HASH_BOUND_CAPTURE_SHARD_NOT_DECODED',episode=ep['episode'],query_row=i),task=ep['task'])
            post=dict(native_step=end,state_eef10=a['state_eef10'][i+1].tolist(),
                previous_actual_command_width_m=float(a['prior_actual_width_m'][i+1]),
                RGB=dict(source='EXISTING_HASH_BOUND_CAPTURE_SHARD_NOT_DECODED',episode=ep['episode'],query_row=i+1),task=ep['task'])
            last=atoms[-1];width=.044*last['installed_EEF10'][9]
            assert abs(width-post['previous_actual_command_width_m'])<1e-10
            value=transition(pre,post,atoms,outcome='COMPLETE',episode=ep['episode'],lease='ARCHIVED_COMPLETED_ORIGINAL_CASE')
            value['task_observed_reward_components']=dict(actual_grasp_at_end=bool(last['native_grasp']),
                actual_object_world_z=float(np.asarray(last['object_pose'])[2,3]),
                actual_mount_world_xyz=np.asarray(last['actual_mount'])[:3,3].tolist(),
                provenance='ACTUAL_NATIVE_OBJECT_AND_CONTACT_FACTS_CRITIC_REWARD_ONLY_NOT_ACTOR')
            value['source_mode']=ep['mode'];value['split']=ep['split'];value['RGB_archive_previously_verified_SHA256']=ep['archive_previously_verified_SHA256']
            value['native_command_and_sample_SHA256']=[ep['actual_native_command_SHA256'],ep['actual_native_sample_SHA256']]
            records.append(value)
        exclusions['LAST_QUERY_WITHOUT_CAPTURED_CAUSAL_NEXT_RGB']+=1
        target=out/(ep['episode']+'.jsonl')
        with target.open('x')as f:
            for value in records:f.write(json.dumps(value)+'\n')
        total+=len(records);summary.append(dict(episode=ep['episode'],task=ep['task'],split=ep['split'],
            complete_real_transitions=len(records),actual_archived_ticks=sum(x['actual_ticks']for x in records),
            current_new_physics_ticks=0,replay_SHA256=sha(target),missing_native_windows=missing,
            no_residual_action_invented=True))
    # CPU outcome contract: a rejected proposal has no fabricated next state;
    # a real STOP seals the backend against all later effects.
    pre=dict(native_step=0);post=dict(native_step=25)
    atom=dict(native_start_step=0,native_end_step=25,actual_installed_ACK=True,gripper_command=dict(sequence=0))
    assert transition(pre,None,[],outcome='REJECTED',episode='CPU',lease='CPU')['post']is None
    class Fixture:
        calls=0
        def reset(self,**kwargs):return dict(accepted_reset=True,observation=pre,CPU_ONLY=True)
        def consume(self,*args,**kwargs):self.calls+=1;return dict(outcome='STOP',post=post,atoms=[atom])
    backend=Fixture();env=UpperInteraction(backend);env.reset(episode='CPU',lease='CPU');stopped=env.step(None)
    assert stopped['terminated'] and stopped['actual_ticks']==25
    try:env.step(None)
    except PermissionError:pass
    else:raise AssertionError('STOP_PERMITTED_NEW_BACKEND_EFFECT')
    assert backend.calls==1
    value=dict(status='V93_RL0_STRATIFIED_REAL_TEACHER_TRANSITIONS_AND_UPPER_INTERFACE_CPU_QUALIFIED_NO_RL',
        selected_episodes=len(selected),complete_real_archived_P10_transitions=total,rows=summary,
        physical_step_contract_250ticks_10atoms_all_actual_ACK=True,
        chronological_nonoverlap_within_episode=True,exclusions=dict(exclusions),
        no_overlap_window_count_claim=True,Actor_fields_exclude_phase_object_truth_and_Teacher=True,
        reject_has_no_fictitious_next_state=True,CPU_mock_STOP_prevents_further_backend_calls=True,
        no_live_backend_or_reset_implemented_or_dispatched=True,
        reward_scalar_and_residual_demo_action='NOT_ASSIGNED_REQUIRES_REGISTERED_REWARD_AND_BASE_INVERSE',
        SAC_RLPD_training_replay_eligibility=False,new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0)
    (out/'ACTUAL.json').open('x').write(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items()if k!='rows'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
