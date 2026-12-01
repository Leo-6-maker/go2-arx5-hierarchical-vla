"""Verify the three closed collection runs and separate actual costs from claims."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import subprocess
import sys
from v97_f9_dataset_contract import read,sha


def run(root):
    out=root/'V910/COLLECTION_SETTLEMENT_02';assert not out.exists()
    cards=[];cost=[]
    units=['wm02-V910-COLLECTION-Q-01.service','wm02-V910-COLLECTION-F2G02-01.service','wm02-V910-COLLECTION-F2G01-01.service']
    for index,unit in enumerate(units,1):
        stage=root/f'V910/COLLECTION_ENTRY_0{index}B';closed=read(stage/'STAGE_CLOSE_ACTUAL.json')
        assert closed['worker_exit']==0 and closed['unknown_native_results']==0
        row=closed['results'][0];case=stage/row['id'];native=case/'native-01';result=read(case/'RESULT.private.json')
        show=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState','-p','ControlGroup','-p','ExecMainStatus'],text=True)
        assert 'MainPID=0'in show and 'ActiveState=inactive'in show and 'ControlGroup=\n'in show and 'ExecMainStatus=0'in show
        assert all(read(p)['status']=='CLOSED'for p in stage.rglob('LEASE.json'))
        pids=[read(stage/'SUPERVISOR.private.json')['pid'],read(stage/'MODEL_READY_EVENT.json')['pid']]+[z['pid']for z in result['owned_process_exits']]
        assert all(not Path('/proc',str(pid)).exists()for pid in pids)
        roles=read(native/'V97_ROLE_PROGRESS.private.json')
        genuine=[r for r in roles if r['genuine_student_visited_correction']]
        metas=sorted(native.glob('g7-queries/*/INPUT_META.private.json'));last=read(metas[-1])
        assert last['native_step']==row['native_ticks']==last['pause_before']['step']==last['pause_after']['step']
        assert last['model_generations_requested']==last['physics_integrations_requested']==0
        assert result['actual_native_integrations']==last['native_step']
        assert row['safe_terminal']and row['data_gate']and not result['unsafe']and not result['technical_failure']
        sampled_last=max(json.loads(l).get('step',0)for l in(native/'physics.jsonl').open())
        assert sampled_last<=last['native_step']
        timing=read(native/'V910_TIMING.private.json')
        spans={k:dict(count=v['count'],inclusive_s=v['wall_ns']/1e9,self_s=v['self_wall_ns']/1e9)
            for k,v in timing['spans'].items()if k.startswith('v910.')or k in ['native.advance_to','ros.spin','native.clock_command_handoff']}
        live={};components=defaultdict(float)
        for event in map(json.loads,(stage/'COMPONENT_CALLS.jsonl').open()):
            key=(event['component'],event['request'])
            if event['kind']=='START':live[key]=event['epoch']
            else:components[event['component']]+=event['epoch']-live.pop(key)
        assert not live
        support=read(root/f'V910/COMMON_SUPPORT_0{index}_ACTUAL.json')
        assert support['passed']and support['genuine_rows']==len(genuine)
        reference=lambda p:dict(path=str(p.relative_to(root)),sha256=sha(p))
        cards.append(dict(card=case.name,head_split=row['source_head_split'],native_ticks=row['native_ticks'],
            student_combos=row['model_requests'],component_counts=closed['component_counts'],
            selected_genuine=len(genuine),selected_continuation=0,common_supported_genuine=support['common_supported_genuine_rows'],
            safe_terminal=True,technical_failure=False,original_native_data_pass=True,
            real_S_T_S_T=row['bidirectional_handoff'],terminal_reason=result['detail']['terminal_reason'],
            terminal_capture_tick=last['native_step'],final_integrator_count=result['actual_native_integrations'],
            last_decimated_physics_sample_tick=sampled_last,decimated_samples_not_integrator_census=True,
            post_capture_model_or_physics_requests=0,all_owned_processes_absent=True,leases_CLOSED=3,
            service_inactive=True,autonomous_success=False,auxiliary_task_success=False,
            Teacher_phases=dict(Counter(r['Teacher_stage']for r in genuine)),
            coverage=dict(at_or_inside40mm=sum(r['wrist_Oracle_gap_m']<=.04 for r in genuine),
                between40and80mm=sum(.04<r['wrist_Oracle_gap_m']<=.08 for r in genuine),beyond80mm=sum(r['wrist_Oracle_gap_m']>.08 for r in genuine)),
            receipts=dict(close=reference(stage/'STAGE_CLOSE_ACTUAL.json'),result=reference(case/'RESULT.private.json'),terminal_meta=reference(metas[-1]))))
        cost.append(dict(card=case.name,native_wall_s=result['wall_s'],native_CPU_s=result['CPU_s'],
            GPU_model_process_resident_s=closed['model_process_seconds'],noise_GPU_s=closed['noise_GPU_seconds'],
            model_load_to_READY_s=read(stage/'MODEL_READY_EVENT.json')['epoch']-read(stage/'worker/SUPERVISOR.private.json')['epoch'],
            observed_component_elapsed_s=dict(components),instrumented_spans=spans,GPU_busy_s='UNKNOWN_NOT_SAMPLED',
            spans_nested_do_not_sum_inclusive=True,process_exit_outside_native_trace=True))
    assert sum(c['selected_genuine']for c in cards)==54
    dataset=read(root/'V910/F9_DATA_01/ACTUAL.json');assert dataset['passed']
    old=read(root/'V99/A2_SETTLEMENT_01/PUBLIC_ACTUAL.json')['resources']
    ticks=sum(c['native_ticks']for c in cards);combos=sum(c['student_combos']for c in cards)
    gpu=sum(c['GPU_model_process_resident_s']+c['noise_GPU_s']for c in cost)
    summary=dict(schema='V910_COLLECTION_TERMINATION_NATIVE_ACTUAL',cards=cards,total_starts=3,total_ticks=ticks,
        genuine=54,TRAIN_genuine=42,correction_heldout_genuine=12,selected_continuation=0,
        all_safe_clean_and_original_data_admitted=True,not_autonomous_task_evaluation=True,
        no_WBC_MPC_RL_PD_L1_G40_or_physical_guard_change=True,
        cumulative_experience=dict(starts=old['cumulative_starts']+3,ticks=old['cumulative_native_ticks']+ticks,
            combos=old['cumulative_combos']+combos,components=old['cumulative_components']+3*combos,
            GPU_seconds_native_workers_and_noise=old['cumulative_experience_GPU_seconds']+gpu),
        formal_before_F9=2500,formal_cap=7500,fixed_START_after_new_cache=2364+108,fixed_COMPLETE_after_new_cache=2362+108,
        new_cache_START=108,new_cache_COMPLETE=108,old_unknown_calls_not_reclaimed=True)
    totalwall=sum(c['native_wall_s']for c in cost);resident=sum(c['GPU_model_process_resident_s']for c in cost)
    costs=dict(schema='V910_COLLECTION_COST_ACTUAL',cards=cost,total_native_wall_s=totalwall,
        total_native_model_process_resident_s=resident,total_noise_GPU_s=sum(c['noise_GPU_s']for c in cost),
        admitted_genuine=54,admitted_genuine_per_native_wall_hour=54*3600/totalwall,
        admitted_genuine_per_native_worker_resident_hour=54*3600/resident,safe_episode_fraction=[3,3],
        scope='THREE_EARLY_PREGRASP_COLLECTION_EPISODES_NOT_FULL_TASK_PRODUCTION_RATE',
        offline_cache_cost_separate_from_native_denominator=True,GPU_busy_s='UNKNOWN',
        complete_task_success_rate='NOT_MEASURED_BY_COLLECTION_CARDS',original_unsafe_A2_admitted=0)
    out.mkdir(mode=0o700)
    for name,value in [('COLLECTION_TERMINATION_NATIVE_ACTUAL.json',summary),('COLLECTION_COST_ACTUAL.json',costs),('DATA_ADMISSION_ACTUAL.json',dataset)]:
        with(out/name).open('x')as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(starts=3,ticks=ticks,genuine=54,TRAIN=42,heldout=12,resident_s=resident,wall_s=totalwall)),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
