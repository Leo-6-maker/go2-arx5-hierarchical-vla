"""Register four fixed D1 probes and original native CPU membership; zero physics."""
import argparse
import hashlib
import time
from pathlib import Path
from v94_r4_experience_prepare import read,ref,write
from v94_r4_experience_native import ORIGINAL
from v94_r4_experience_entry_repair import historical_ref
from v914_probe_entry import entry,fields,validate


def run(root):
    out=root/'V914/D1_D3_01';m=entry();_,base,template=historical_ref();m.bind_native(template)
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    dirs(out);g=root/'V914/TASK_FIRST_BINDING_ACTUAL.json'
    predecessor=read(root/'V914/D0_03/STAGE_CLOSE_ACTUAL.json')
    assert predecessor['known_ticks']==44256 and predecessor['unknown_results']==0
    assert all(read(root/'V914/D0_03'/p)['status']=='CLOSED'for p in ['control/LEASE.json','worker/control/LEASE.json'])
    contact=read(root/'V914/CONTACT_AUDIT_01/ACTUAL.private.json')
    assert contact['recorded_integrations_after_STOP']==0 and contact['contact_geoms'][0]['body']=='x5_link6'
    failed=read(root/'V914/D1_04/STAGE_CLOSE_ACTUAL.json')
    assert len(failed['started'])==1 and failed['known_ticks']==5753 and failed['unknown_results']==0
    first=read(root/'V914/D1_04/V914_D1_F1_ZERO/RESULT.private.json')
    assert first['technical_failure']and not first['unsafe']and first['shutdown_clean']
    assert 'FileExistsError'in first['failure']and first['model_generations']==0
    assert read(root/'V914/D1_04/control/LEASE.json')['status']=='CLOSED'
    assert not read(root/'V913/GATES/M5_CORE100_ACTUAL.json')['actual_gate_passed']
    risk=dict(D1_far_field_scope_admitted=True,prior_STOP=ref(root/'V914/D0_03/STAGE_CLOSE_ACTUAL.json'),
        contact=ref(root/'V914/CONTACT_AUDIT_01/ACTUAL.private.json'),known_risk='WRIST_BLUE_TARGET_NEAR_FIELD_CONTACT',
        other_complete_tasks_paused=True,scope='Fresh independent far ungrasped hold; no target approach, jaw, base motion or neural calls',
        new_upper_noncontact_admission_m=.080,no_lower_safety_change=True,no_old_World_resumed=True,
        admission_basis='Predeclared V914 section4.2 D1; noncontact probes do not repeat the near-field path',epoch=time.time())
    write(out/'RISK_REVIEW_BEFORE_NEW_WORLD.json',risk)
    old=read(root/'V914/D0_ROSTER.json');models=read(root/'V914/RESPONSE_01/RESPONSE_MODEL_ACTUAL.json')['models'];cards=[]
    for family,scene_index in [('F1',0),('F2',1)]:
        source=next(c for c in old['cards']if c['scene_index']==scene_index and c['condition_role']=='TEACHER')
        for d in [0.,.0025]:
            science='D3'if family=='F1'and d==0 else'D1'
            cards.append(dict(id=f'V914_{science}_SUCCESSOR_{family}_'+('ZERO'if d==0 else'UP25'),family=family,d_m=d,scientific_role=science,
                source_teacher_spec=source['source_teacher_spec'],source_scene=source['source_scene'],reset=source['reset'],
                scene_name=source['scene_name'],upper_tick_cap=6203,task_atoms=20))
    roster=out/'ROSTER.json';write(roster,dict(plan_SHA=old['plan_SHA'],actual_grant=ref(g),risk_review=ref(out/'RISK_REVIEW_BEFORE_NEW_WORLD.json'),
        models=models,cards=cards,caps=dict(starts=4,ticks=24812,requests=0,components=0),
        prior_native_starts=2,new_pool60_not_added=True,paired_same_scene_reset_initial_reference_required=True,
        accounting=dict(D1_prior_technical_starts=1,D1_prior_ticks=5753,D1_total_starts_max=4,D3_starts_max=1,
            no_D0_slot_reopened=True,total_new_task_first_starts_max_after_stage=7),
        D3_single_purpose='Far-field vertical-response control for the observed wrist descent failure; M5 not qualified; no training or collection admission',
        D3_basis='V914 section5 permits prelocked TRAIN short noncontact diagnosis after M5 fails; uses1 of original4 D3 slots, not fifth D1',
        prior_technical_result=ref(root/'V914/D1_04/V914_D1_F1_ZERO/RESULT.private.json'),
        preregistered_decision=dict(initial_TCP_position_match_m=.0005,initial_TCP_angle_match_rad=.005,
            initial_reference_match_m=2e-7,initial_jaw_match_m=1e-6,minimum_identifiable_pair_z_effect_m=.0005,
            reject_opposite_z_effect=True,maximum_paired_tracking_RMS_worsening_m=.002,
            require_predictor_support=True,require_predicted_effect_sign_match=True,
            if_unmatched_or_unidentified='NO_D2_NO_MODEL_OR_GAIN_RETUNING'),
        no_training_admission=True))
    prior=read(root/'V914/D0_03/COMPARISON.json')
    reg=dict(prior,v914_role='D1_D3_FIXED_NONCONTACT_SUCCESSOR',v914_roster=ref(roster),
        schedule=[dict(id=c['id'],task='HOLD_BLUE',link='L1',checkpoint='D1_NO_NEURAL_MODEL',max_ticks=35703,
            policy_queries=120,wall_limit_s=1800)for c in cards],
        place_scope_sha256=hashlib.sha256(m.place_scope_source((Path(template['source_root'])/m.MULTITASK_SCOPE).read_bytes()).encode()).hexdigest())
    write(out/'COMPARISON.json',reg);deadline=min(time.time()+7800,1796445712-300)
    authority=dict(read(ORIGINAL/'ORIGINAL_CONTRACT.private.json'),deadline_epoch=deadline,
        actual_V914_user_allocation=ref(g),V914_roster=ref(roster),native_request_cap=4,native_tick_cap=24812,
        generation_cap=0,case_ids=[c['id']for c in cards],split='RESPONSE_DIAGNOSTIC_NO_FIT',
        compatibility_only_original_native_ABI=True)
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    # The original STUDENT physical ABI pins a server descriptor even when no
    # request is made. Preserve its package identity with this cold descriptor;
    # no ACTIVE service lease, READY event, inference or service is fabricated.
    server=dict(read(Path(template['resident_server_spec']['path'])),campaign_root=str(out),
        D1_no_service_started_or_needed=True)
    write(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json',server)
    change=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'),
        resident_server_spec=ref(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json'))
    cases=[]
    for row in reg['schedule']:
        folder=out/row['id'];dirs(folder);f,item=fields(template,reg,row);write(folder/'PANEL.json',[item])
        env=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        spec=dict(template,**change,**f,registered_root=str(folder),comparison_model=reg['comparison_model'],comparison_original_case=historical_ref()[0],
            registered_panel=ref(folder/'PANEL.json'),native_environment=env,
            terminal_fence_path='/dev/shm/V914-D1-PREFLIGHT-NOT-ACTIVE/terminal')
        spec.pop('comparison_policy_seed',None)
        for k in ['tmp','logs','cache','data']:spec[k]=str(folder/k)
        validate(spec,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,spec)
        assert m.case_main(p,None,preflight=True)==0;cases.append(dict(id=row['id'],spec=ref(p)))
    parent=dict(read(ORIGINAL/'EXECUTION_SPEC.json'),**change,registered_root=str(out),role='V914_D1_NONCONTACT_RESPONSE',
        registry_scope='V914_D1_NONCONTACT_RESPONSE',cases=[x['spec']['path']for x in cases],
        new_physical_requests_budget=4,new_native_tick_budget=24812,new_model_generations_budget=0)
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_PREPARED.json',parent)
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),cases=cases,
        actual_native_interpreter=__import__('sys').executable,CPU_membership_passed=True,
        upper_6203_guard_is_additional_to_original_hard_tick_cap=True,no_neural_service_required=True,
        no_new_owner_or_scheduler=True,physics_ticks=0,model_calls=0))
    print('V914_D1_FOUR_NATIVE_MEMBERSHIP_CPU_PASS_ZERO_PHYSICS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
