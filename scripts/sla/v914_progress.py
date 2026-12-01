"""Versioned actual reporting; never rewrite original native results or scores."""
import argparse
from collections import Counter
from pathlib import Path
import tarfile
import time
from v94_r4_experience_prepare import read,ref,write


def run(root):
    old=root/'V914/PUBLIC_PROGRESS_01';out=root/'V914/PUBLIC_PROGRESS_03';out.mkdir(mode=0o700)
    stage=read(root/'V914/D0_03/STAGE_CLOSE_ACTUAL.json');cards=read(old/'TASK_PAIRED_ACTUAL.json')
    for c in cards['cards']:
        if c['id']=='V914_D0_00_B0':
            score=read(root/'V914/D0_03'/c['id']/'native-01/MULTITASK_SCORE_PROGRESS.private.json')
            assert score['native_step']==20703 and score['base_directional_motion_m']>=.080 and not score['ever_target_grasp']
            c.update(first_unmet_phase='GRASP',score=score,score_is_complete_terminal=False,last_safe_score_tick=20703,
                final_complete_score_missing=True,correction='Earlier missing final detail was incorrectly defaulted to BASE80; raw result unchanged')
        elif c.get('condition_role')=='TEACHER'and c.get('task_success'):
            c['score_is_complete_terminal']=True
    cards.update(snapshot_epoch=time.time(),reporting_version=2,original_native_results_unchanged=True,
        B0_score_is_last_safe_progress_not_final_STOP_score=True)
    write(out/'TASK_PAIRED_ACTUAL.json',cards)
    contact=read(root/'V914/CONTACT_AUDIT_01/ACTUAL.private.json')
    keep=['terminal_tick','recorded_integrations_after_STOP','unconfirmed_physics_ticks_after_last_full_atom',
        'contact_geoms','contact_distance_mm','contact_normal_force_N','last_confirmed_atom',
        'geometry_is_static_not_real_counterfactual_or_proof_of_unique_dynamic_cause',
        'exact_controller_selected_policy_identity_still_not_exported']
    write(out/'CONTACT_AND_PHASE_ACTUAL.json',dict(**{k:contact[k]for k in keep},original_audit=ref(root/'V914/CONTACT_AUDIT_01/ACTUAL.private.json')))
    response=read(old/'RESPONSE_MODEL_AND_PORT_ACTUAL.json');selector=read(root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json')
    response.update(port_status='ORIGINAL136_FIXED_SELECTOR_CPU_PASS_BOTH_ARMS; NATIVE_NUMPY_PORT_AND_D1_PENDING',
        selector_checks=selector['checks'],same_38_F2_nonzero_boundaries_each_is_not_task_improvement=True,
        selector_CPU_receipt=ref(root/'V914/SELECTOR_CPU_02/SELECTOR_ACTUAL.private.json'))
    write(out/'RESPONSE_MODEL_AND_PORT_ACTUAL.json',response)
    for name in ['TASK_FIRST_BINDING_ACTUAL.json','RESPONSE_PROBE_ACTUAL.json','FIRST4_TERMINAL_ACTUAL.json',
        'D0_NATIVE_AND_SITE_QUALIFICATION_ACTUAL.json','D0_ZERO_WORLD_TECHNICAL_ACTUAL.json']:
        candidates=[old/name,root/'V914'/name,root/'V913'/name]
        source=next((p for p in candidates if p.exists()),None)
        if source is not None:write(out/name,read(source))
    s=read(root/'V913/EVAL/M5/STEP0100/SCORE_V02_ACTUAL.json');z=read(root/'V913/EVAL/M5/STEP0000/SCORE_V02_ACTUAL.json')
    ledger=[__import__('json').loads(x)for x in(root/'V913/COMPONENT_CALLS.jsonl').read_text().splitlines()]
    counts=dict(Counter(x['kind']for x in ledger));assert counts==dict(START=287,COMPLETE=287)
    raw=s['original48_stage'];summary=dict(role='M5',formal100_complete=True,formal101_to250='NOT_STARTED_CLOSED_BY_ORIGINAL_RETENTION',
        independent_Core_restore=True,zero_identity=z['all_retention_pass'],necessary_retention=s['necessary_retention'],
        all_retention_pass=s['all_retention_pass'],populations=s['populations'],raw48_pass=sum(x['selected_raw_pass']for x in raw),
        new_raw_refusals=[x for x in raw if x['new_rejection']],fixed_components=counts,
        original_scorer_SHA256=s['original_scorer_SHA256'],score=ref(root/'V913/EVAL/M5/STEP0100/SCORE_V02_ACTUAL.json'),
        gate=ref(root/'V913/GATES/M5_CORE100_ACTUAL.json'),no_native_M5=True,no_automatic_other_head_continuation=True,
        full_regeneration_float_differences_disclosed=True,full_checks=[read(root/f'V913/EVAL/M5/STEP{k:04d}/FULL_COMPOSITE_ACTUAL.json')for k in [0,100]])
    write(out/'M5_CORE100_ACTUAL.json',summary)
    write(out/'TASK_FIRST_SETTLEMENT_ACTUAL.json',dict(status='ONGOING_NOT_GOAL_COMPLETE',plan='0d3bc20e6db191fcd80bad64043fe3ad87a4275c',
        native_starts=2,Teacher_success=1,Teacher_denominator=1,autonomous_success=0,autonomous_denominator=1,
        actual_ticks=stage['known_ticks'],D0_native_components=stage['component_counts'],
        D0_model_process_seconds=stage['model_process_seconds'],D0_other_six_not_started=True,
        M5_fixed_components=counts,formal_cumulative=3500,formal_cap=9250,
        new_first4_formal=400,new_first4_engineering=8,Hopper_PBS='744326.hopper-m-02',Hopper_state='F_Exit0',
        actual_Hopper_wall_s=216,reserved_night_Hopper_seconds=900,night_pool_seconds=21600,
        D1_starts=0,D2_starts=0,D3_starts=0,FAST_starts=0,GATE_starts=0,total_native_cap60_not_added=True,
        model_training_and_physics_controls_frozen=True,no_second_scheduler=True,
        next_priority='D1_FIXED_FAR_NONCONTACT_RESPONSE; COMPLETE_TASKS_PAUSED_FOR_SHARED_RISK',
        original_deadline_epoch=1796445712,reporting_source=ref(Path(__file__))))
    report='''# V9.14：首个完整任务配对与下一决定

同一F1-G03场景、冻结WBC和原保护下，Teacher完成移动107.64mm、抬升24.96mm及连续保持1.098s（1/1）；B0自主策略0/1，在20,803 tick触发腕部x5_link6与蓝块非法接触STOP。STOP后积分为0，ACK与记录检查通过。其余六张D0卡未启动。

B0最后完整安全评分在20,703 tick：移动111.35mm、尚未抓持、未抬升；首次未完成阶段是GRASP。原汇总因终态detail缺失错误写成BASE80，已用独立版本纠正，原始结果及旧报告完整保留。最后安全评分不是20,803 tick的完整终态评分。Teacher成功说明本场景存在可行策略，不证明Student同状态下可恢复，也不唯一归责WBC。

接触审计记录法向力11.57N；最后确认消费时TCP相对接受参考偏差为(+11.86,-12.90,-2.92)mm。静态FK分解不是动态因果干预；实际selected MPC policy ID仍未知。先暂停共享近场风险，不通过换模型绕开该风险。

M5已通过真实GPU两步资格并完成100正式步、Core完整恢复及固定0/100评价。TRAIN参考RMS从1.269635降至1.121302mm（11.68%），G01从1.133154降至1.125471mm（0.68%）；raw48保留46，新增F1/F2各1项接近阶段拒绝，F1原保持门失败。因此不启动101–250或M5原生任务。完整组合重算与原缓存存在有限数值差异，已逐格记录；jaw隔离和零恒等仍通过，主指标未被重算反事实替换。

固定P0/P6响应模型使用既有20回合14场景，500ms留场景误差降低8.00%，两族均改善；固定选择器在原136输入上，两臂保留128个已知L1、8个UNKNOWN及原raw48，均在38个真实F2边界选择非零。此处尚无实际干预或任务收益证据。唯一优先后继为原计划D1四张远场0/+2.5mm新鲜探针，先验证真实消费、预测支持及响应方向；不根据探针重调模型或幅值。若不可识别或方向不符，不启动D2。

当前自主完整任务尚未成功，FAST/GATE均未启动。长期目标继续推进，预算与数据身份不重置，不以本次训练或报告作为终点。
'''
    with(out/'TASK_FAILURE_AND_NEXT_DECISION.md').open('x')as f:f.write(report)
    archive=root/'V914/PUBLIC_PROGRESS_03.tar.gz'
    with tarfile.open(archive,'w:gz')as tar:
        for p in sorted(out.iterdir()):tar.add(p,arcname=p.name)
    print('V914_CORRECTED_PROGRESS_WRITTEN',ref(archive),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
