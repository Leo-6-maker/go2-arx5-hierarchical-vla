"""Join real archived terminal facts and clocks; Teacher-only returns are not value qualification."""
import argparse,hashlib,json,os
from pathlib import Path
from v94_recap_reward import cost,mc_return,cpu_fixtures,TMAX,NORMALIZER


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def classify_hold(result,task):
    d=result['detail'];s=d.get('score',{})
    stop=bool(result.get('mobile_safety_stop')or result.get('physics_stops')or result.get('unsafe'))
    strict_success=bool(task in ['HOLD-blue','HOLD-red']and d.get('task_success')and s.get('task_success')
        and s.get('instruction')==task and s.get('base_directional_motion_m',0)>=.08
        and s.get('maximum_lift_m',0)>=.02 and s.get('longest_grasp_lift_hold_s',0)>=1
        and not s.get('wrong_object_grasp_ever')and not s.get('wrong_object_contact_ever')
        and s.get('missing_native_intervals')==0 and s.get('unsafe_states')==0 and not stop)
    if strict_success and d.get('terminal_reason')=='TASK_SUCCESS':return 'SUCCESS'
    if stop:return 'FAILURE'
    if d.get('terminal_reason')in ['TASK_TIMEOUT','TIMEOUT','TASK_TIME_LIMIT']:return 'FAILURE'
    return 'CENSORED'


def run(root):
    assert os.getuid()==2009
    fixture=cpu_fixtures();data=root/'V93/D0_INVENTORY_02';replay=root/'V93/RL0_01'
    inventory=json.loads((data/'ACTUAL.json').read_bytes());by={x['episode']:x for x in inventory['rows']}
    prior=json.loads((replay/'ACTUAL.json').read_bytes());episodes=[];all_labels=[];excluded=[];teacher_hold=0
    for row in prior['rows']:
        ep=by[row['episode']];case=Path(ep['original_case']);result_file=case/'RESULT.private.json'
        assert sha(result_file)==ep['case_result_SHA256']
        result=json.loads(result_file.read_bytes());d=result['detail']
        # Other tasks keep their original outcomes; HOLD's reward is not
        # applied to PLACE/REACH or to recovery tasks with inconsistent flags.
        if ep['task']not in ['HOLD-blue','HOLD-red']:
            excluded.append(dict(episode=ep['episode'],task=ep['task'],reason='OTHER_TASK_NOT_REGISTERED_NATURAL_HOLD_REWARD',
                original_detail_success=d.get('task_success'),original_score_success=d.get('score',{}).get('task_success'),
                terminal_reason=d.get('terminal_reason'),result_SHA256=sha(result_file)))
            continue
        p=replay/(ep['episode']+'.jsonl');assert sha(p)==row['replay_SHA256']
        transitions=[json.loads(x)for x in p.read_text().splitlines()];assert transitions
        outcome=classify_hold(result,ep['task']);terminal=int(d['terminal_native_step'])
        assert terminal==result['actual_native_integrations']and terminal==d['score']['native_step']
        first=transitions[0]['pre']['native_step'];last=transitions[-1]['post']['native_step']
        assert terminal>=last and terminal-first<=TMAX*250
        assert all(x['outcome']=='COMPLETE'and x['actual_ticks']==250 and x['actual_dt_s']==.5
            and x['Teacher_not_autonomous_success']for x in transitions)
        assert all(a['post']['native_step']==b['pre']['native_step']for a,b in zip(transitions,transitions[1:]))
        samples_file=case/'native-01/MOBILE_SAMPLES.private.jsonl';commands_file=case/'native-01/COMMANDS.private.jsonl'
        assert sha(samples_file)==ep['actual_native_sample_SHA256']and sha(commands_file)==ep['actual_native_command_SHA256']
        acknowledged={x['wire_sha256']for x in map(json.loads,commands_file.read_text().splitlines())
            if x.get('phase')=='installed'and any(e.get('kind')=='installed'for e in x.get('evidence',[]))}
        samples=[json.loads(x)for x in samples_file.read_text().splitlines()]
        tail=sorted([x for x in samples if last<=x['native_start_step']<terminal],key=lambda x:x['native_start_step'])
        cursor=last;last_sequence=transitions[-1]['atoms'][-1]['gripper_command']['sequence']
        for atom in tail:
            assert atom['native_start_step']==cursor and 0<atom['native_end_step']-cursor<=25
            assert atom['installed_reference_sha256']in acknowledged
            assert atom['gripper_command']['sequence']==last_sequence+1
            cursor=atom['native_end_step'];last_sequence=atom['gripper_command']['sequence']
        assert cursor==terminal,'MISSING_TAIL_CONSUMPTION_CANNOT_PROVE_FULL_RETURN'
        assisted=result['condition'].get('method')!='SLA' or any(x['Teacher_not_autonomous_success']for x in transitions)
        assert assisted # The current prelocked replay is entirely Teacher data.
        teacher_hold+=1
        for i,t in enumerate(transitions):
            start=t['pre']['native_step'];end=t['post']['native_step'];terminal_on_post=end==terminal
            reward=cost(t['actual_dt_s'],outcome if terminal_on_post and outcome!='CENSORED'else None)
            value=mc_return(start,terminal,outcome)
            all_labels.append(dict(episode=ep['episode'],task=ep['task'],transition_row=i,source_transition_SHA256=sha(p),
                native_start_step=start,native_end_step=end,actual_dt_s=t['actual_dt_s'],reward_raw=reward,
                true_terminal_on_post=terminal_on_post and outcome!='CENSORED',episode_terminal_step=terminal,
                episode_outcome=outcome,return_normalized=value,
                return_bin_201_nearest=None if value is None else int(round((value+1)*200)),
                terminal_tail_ticks_without_next_RGB=terminal-last,terminal_RGB_fabricated=False,
                prior_return_uses_verified_later_terminal_facts=value is not None,
                Teacher_assisted=True,autonomous_value_qualification_class=False,
                Actor_privileged_truth_or_phase=False,advantage_condition=None,
                advantage_missing_reason='NO_CROSS_FITTED_QUALIFIED_VALUE_PREDICTIONS_YET'))
        episodes.append(dict(episode=ep['episode'],task=ep['task'],outcome=outcome,Teacher_assisted=True,
            transition_count=len(transitions),first_observation_step=first,last_observation_step=last,terminal_step=terminal,
            consumed_tail_atoms=len(tail),consumed_tail_ticks=terminal-last,terminal_has_captured_RGB=False,
            source_scene_SHA256=ep['source_scene_hash'],source_reference_episode=ep['source_reference_episode'],
            terminal_result_SHA256=sha(result_file),cancel_after_proven_success_not_fake_FAILURE=outcome=='SUCCESS'))
    assert len(episodes)==2 and sum(x['transition_count']for x in episodes)==140
    out=root/'V93/REC0_ARCHIVE_01';assert not out.exists();out.mkdir(mode=0o700)
    labels=out/'HOLD_RETURN_LABELS.jsonl'
    with labels.open('x')as f:
        for x in all_labels:f.write(json.dumps(x)+'\n')
    value=dict(status='V94_REC0_REAL_TEACHER_HOLD_TERMINALS_AND_TAIL_COSTS_JOINED_VALUE_BLOCKED_DATA',
        plan_SHA='a816f0a36885347155cc8283438271321ba737e9',original_RL0_replay_SHA256=sha(replay/'ACTUAL.json'),
        reward_contract=dict(Tmax=TMAX,decision_seconds=.5,gamma=1,terminal_failure_cost=2*TMAX,normalizer=NORMALIZER,
            exact_actual_consumed_time=True,administrative_or_unknown_cutoff_censored=True),
        fixtures=fixture,episodes=episodes,other_task_exclusions=excluded,Teacher_HOLD_episodes=teacher_hold,
        return_rows=len(all_labels),return_labels_SHA256=sha(labels),autonomous_success_episodes=0,autonomous_failure_episodes=0,
        value_adequacy=dict(required_train_success=6,required_train_failure=6,required_holdout_success=2,required_holdout_failure=2,
            actual_all_autonomous_classes=0,pass_gate=False,Teacher_not_counted_as_autonomous=True),
        value_training_ready=False,RECAP_Head_ready=False,live_collection_requires_qualified_upper_and_real_native_safety=True,
        new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0,source_SHA256=sha(Path(__file__)))
    (out/'ACTUAL.json').open('x').write(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(status=value['status'],Teacher_episodes=teacher_hold,return_rows=len(all_labels),autonomous_value_classes=0,new_calls=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
