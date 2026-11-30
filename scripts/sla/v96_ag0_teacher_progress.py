"""Existing Teacher support for the sealed proprioceptive progress component only."""
import argparse
import ast
from collections import Counter
import inspect
import json
from pathlib import Path
import textwrap
import numpy as np
from scripts.pi0292.eval_contract import matrix10
from v94_r4_experience_prepare import read,ref,sha,write
from v96_ag0_shadow import Shadow


class ProprioceptiveProgress(Shadow):
    def step(self, f):
        c = self.c; t = f['native_time_s']; p = np.asarray(f['TCP_world_m'])
        if self.history:
            assert t > self.history[-1]['native_time_s']
        gap = f['measured_width_m']-f['previous_actual_command_width_m']
        possible_grasp = f['previous_actual_command_width_m'] <= c['grasp_command_closed_max_m'] and gap >= c['grasp_measured_minus_command_min_m']
        if possible_grasp:
            if self.grasp_start is None:
                self.grasp_start = t; self.grasp_z = p[2]
        else:
            self.grasp_start = self.grasp_z = self.hold_start = None
        persistent_grasp = possible_grasp and t-self.grasp_start >= c['grasp_persistence_s']
        lift = None if self.grasp_z is None else float(p[2]-self.grasp_z)
        if persistent_grasp and lift >= c['estimated_hold_lift_m']:
            if self.hold_start is None:
                self.hold_start = t
        else:
            self.hold_start = None
        phase = ('HOLD_CANDIDATE' if self.hold_start is not None and t-self.hold_start >= c['estimated_hold_duration_s']
                 else 'LIFT_CANDIDATE' if persistent_grasp and lift >= c['estimated_lift_m']
                 else 'GRASP_CANDIDATE' if persistent_grasp
                 else 'APPROACH_OR_CLOSE_UNRESOLVED')
        self.history.append(f)
        return dict(native_step=f['native_step'],native_time_s=t,estimated_phase=phase,
                    possible_grasp_unverified=bool(possible_grasp),persistent_grasp_unverified=bool(persistent_grasp),
                    estimated_TCP_lift_from_command_gap_anchor_m=lift,
                    command_gap_m=float(gap),no_risk_or_H40_intent_output=True)


def phase_prefix(function):
    f=ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    end=next(i for i,n in enumerate(f.body)if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name)and t.id=='phase'for t in n.targets))
    return ast.dump(ast.Module(body=f.body[:end+1],type_ignores=[]),include_attributes=False)


def causal_features(query, policy_from_world):
    """Only real current state and actual previous command; no Teacher phase/object."""
    state=np.asarray(query['state_eef10'],np.float64)
    previous=query['previous_confirmed_command']
    assert state.shape==(10,)and np.isfinite(state).all()
    assert abs(previous['query_native_s']-query['native_time_s'])<1e-7
    assert previous['source_native_s']<=previous['query_native_s']
    tcp=(np.linalg.inv(policy_from_world)@matrix10(state))[:3,3]
    return dict(native_step=int(query['native_step']),native_time_s=float(query['native_time_s']),
                previous_actual_command_width_m=float(previous['width_m']),
                measured_width_m=float(.044*state[9]),TCP_world_m=tcp.tolist())


def evaluate_queries(queries, predictions):
    """Evaluation-only truth never enters the progress estimator."""
    result=Counter();phase_truth=Counter();pairs=Counter();teacher_phases=Counter()
    z0=float(np.asarray(queries[0]['actual_state']['object_pose'])[2,3]);hold_start=None;last_tick=None
    hold_steps=[];grasp_delays=[];first_grasp=None;first_estimated=None
    for q,p in zip(queries,predictions,strict=True):
        state=q['actual_state'];truth_grasp=bool(state['native_grasp']);estimate=p['persistent_grasp_unverified']
        result['TP'if truth_grasp and estimate else'FN'if truth_grasp else'FP'if estimate else'TN']+=1
        if truth_grasp and first_grasp is None:first_grasp=q['native_step']
        if estimate and first_estimated is None:first_estimated=q['native_step']
        lift=float(np.asarray(state['object_pose'])[2,3])-z0
        lifted=truth_grasp and lift>=.020
        if last_tick is not None and q['native_step']-last_tick!=250:hold_start=None
        if lifted:
            if hold_start is None:hold_start=q['native_time_s']
        else:hold_start=None
        truth_phase=('SAMPLED_HOLD'if hold_start is not None and q['native_time_s']-hold_start>=1.
                     else'LIFT'if truth_grasp and lift>=.005 else'GRASP'if truth_grasp else'NO_GRASP')
        phase_truth[truth_phase]+=1;pairs[truth_phase+'__'+p['estimated_phase']]+=1
        teacher_phases[str(q['phase'])]+=1
        if truth_phase=='SAMPLED_HOLD':hold_steps.append(q['native_step'])
        last_tick=q['native_step']
    if first_grasp is not None and first_estimated is not None:grasp_delays.append(.002*(first_estimated-first_grasp))
    return dict(persistent_grasp_confusion=dict(result),sampled_physical_progress=dict(phase_truth),
                physical_vs_estimated_phase=dict(pairs),original_Teacher_phases_reporting_only=dict(teacher_phases),
                first_true_grasp_tick=first_grasp,first_estimated_grasp_tick=first_estimated,
                first_estimated_grasp_delay_s=grasp_delays[0]if grasp_delays else None,
                sampled_HOLD_queries=len(hold_steps),
                sampled_HOLD_is_not_2ms_native_task_score=True,no_terminal_query_or_RGB_fabricated=True)


def run(root):
    assert phase_prefix(ProprioceptiveProgress.step)==phase_prefix(Shadow.step)
    config_path=root/'V96/CODE_CPU_01/AG0_PRESEALED_CONFIG.json';config=read(config_path)
    old_config=read(root/'V96/AG0_OLD5_01/ACTUAL.json')['config'];assert sha(config_path)==old_config['sha256']
    package=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    manifest=read(package/'MANIFEST.json');selected=manifest['selected']
    assert len(selected)==20 and len({e['episode']for e in selected})==20
    output=root/'V96/AG0_TEACHER_PROGRESS_01';assert not output.exists();output.mkdir(mode=0o700)
    episodes=[];total=Counter();phase=Counter();n=0;all_rows=[]
    for ep in selected:
        case=Path(ep['case']);rp=case/'RESULT.private.json';assert sha(rp)==ep['result_sha256']
        result=read(rp);assert result['shutdown_clean']and not result['unsafe']and result['detail']['task_success']
        cap=result['detail']['capture'];cp=Path(cap['path']);assert sha(cp)==cap['sha256']
        labels=read(cp)['labels'];lp=Path(labels['path']);assert sha(lp)==labels['sha256']
        queries=read(lp);spec=read(case/'EXECUTION_SPEC.json');frame=np.asarray(spec['policy_from_world'])
        assert spec['collection_split']=='TRAIN'
        monitor=ProprioceptiveProgress(config);predictions=[];gaps=[]
        for q in queries:
            if monitor.history and q['native_step']-monitor.history[-1]['native_step']!=250:
                gaps.append([monitor.history[-1]['native_step'],q['native_step']]);monitor=ProprioceptiveProgress(config)
            f=causal_features(q,frame)
            assert np.max(abs(np.asarray(f['TCP_world_m'])-np.asarray(q['actual_state']['tcp'])[:3,3]))<1e-8
            prediction=monitor.step(f);predictions.append(prediction)
            all_rows.append(dict(episode=ep['episode'],features=f,prediction=prediction))
        evaluation=evaluate_queries(queries,predictions)
        phases=Counter(p['estimated_phase']for p in predictions);phase.update(phases);total.update(evaluation['persistent_grasp_confusion']);n+=len(queries)
        episodes.append(dict(episode=ep['episode'],family=ep['family'],source_scene_SHA256=ep['scene_group_sha256'],
                             original_TRAIN=True,original_result=ref(rp),labels=ref(lp),queries=len(queries),gaps_reset=gaps,
                             estimated_phases=dict(phases),evaluation=evaluation,
                             native_success_is_Teacher_not_autonomous_student=True))
    with(output/'CAUSAL_PROGRESS.jsonl').open('x')as stream:
        for row in all_rows:stream.write(json.dumps(row)+'\n')
    actual=dict(schema='V96_AG0_EXISTING_TEACHER_PROPRIOCEPTIVE_COMPONENT_ONLY',source=ref(Path(__file__)),
                original_shadow_source=ref(Path(inspect.getfile(Shadow))),
                config=ref(config_path),same_phase_prefix_AST_and_thresholds=True,
                original_selected20=ref(package/'MANIFEST.json'),episodes=episodes,total_queries=n,
                total_persistent_grasp_confusion=dict(total),total_estimated_phases=dict(phase),
                sampled_HOLD_queries=sum(e['evaluation']['sampled_HOLD_queries']for e in episodes),
                complete_causal_progress=ref(output/'CAUSAL_PROGRESS.jsonl'),
                no_RGB_or_H40_model_proposal_available_to_this_component=True,
                no_missing_RGB_or_H40_filled_with_fake_input=True,
                no_risk_false_positive_or_policy_success_claim_from_Teacher_data=True,
                not_independent_critic_heldout_or_A_FAST=True,no_threshold_fitting=True,
                full98_and8245_reader_not_reexecuted=True,RGB_decodes=0,
                model_calls=0,optimizer_updates=0,physics_ticks=0,command_writes=0)
    write(output/'ACTUAL.json',actual)
    print(json.dumps(dict(episodes=20,queries=n,grasp=dict(total),phases=dict(phase),sampled_HOLD=actual['sampled_HOLD_queries'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
