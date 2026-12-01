"""Prelock one fixed F2 replication pair in original D3; no retuning or selection."""
import argparse
import time
from pathlib import Path
from v94_r4_experience_prepare import read,ref,write
from v94_r4_experience_entry_repair import historical_ref
from v914_probe_entry import entry,fields,validate


def run(root):
    old=root/'V914/D1_D3_01';out=root/'V914/D3_F2_REPLICATION_01';oldresult=read(old/'RESPONSE_PROBE_ACTUAL.json')
    assert oldresult['D1_cumulative_starts']==4 and oldresult['D3_cumulative_starts']==1
    assert all(r.get('passed',False)for r in oldresult['rows'])and read(old/'control/LEASE.json')['status']=='CLOSED'
    pair=next(p for p in oldresult['pairs']if p['family']=='F2');assert not pair['initial_match']
    assert all(all(v for k,v in arm['checks'].items()if k!='initial_match')for arm in pair['arm_gates'].values())
    from go2arx5_vla.world_model.mfree_unattended_runtime_v1 import dirs
    m=entry();_,base,template=historical_ref();m.bind_native(template);dirs(out)
    prior=read(old/'ROSTER.json');cards=[dict(c,id='V914_D3_F2_REPL_'+('ZERO'if c['d_m']==0 else'UP25'),scientific_role='D3')for c in prior['cards']if c['family']=='F2']
    roster=dict(prior,cards=cards,caps=dict(starts=2,ticks=12406,requests=0,components=0),
        actual_D1_starts_before_stage=4,actual_D3_starts_before_stage=1,D3_starts_max_after_stage=3,
        actual_task_first_starts_before_stage=oldresult['all_task_first_starts'],
        actual_task_first_ticks_before_stage=oldresult['all_task_first_ticks'],actual_probe_ticks_before_stage=oldresult['all_probe_ticks'],
        old_unmatched_pair_kept=ref(old/'RESPONSE_PROBE_ACTUAL.json'),
        replication='Exactly one prelocked F2 ZERO/UP25 pair; original scene/reset/reference algorithm/tolerances/amplitude/predictors unchanged; no repeat-until-pass',
        new_optimizer_or_model_budget=0,prior_D3_condition_still_met='M5 failed; observed wrist descent motivates single-purpose far-field vertical response diagnosis')
    write(out/'ROSTER.json',roster)
    reg=read(old/'COMPARISON.json');reg.update(v914_role='D3_F2_FIXED_RESPONSE_REPLICATION',v914_roster=ref(out/'ROSTER.json'),
        schedule=[dict(reg['schedule'][0],id=c['id'])for c in cards])
    write(out/'COMPARISON.json',reg);deadline=min(time.time()+7800,1796445712-300)
    authority=dict(read(old/'AUTHORITY_ABI_COMPAT.json'),deadline_epoch=deadline,V914_roster=ref(out/'ROSTER.json'),
        native_request_cap=2,native_tick_cap=12406,case_ids=[c['id']for c in cards])
    write(out/'AUTHORITY_ABI_COMPAT.json',authority)
    server=dict(read(old/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json'),campaign_root=str(out));write(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json',server)
    changes=dict(campaign_root=str(out),mobile_group=str(out),deadline_epoch=deadline,allocation_deadline_epoch=deadline+120,
        comparison_registration=ref(out/'COMPARISON.json'),sim_only_project_authorization=ref(out/'AUTHORITY_ABI_COMPAT.json'),
        resident_server_spec=ref(out/'NO_NEURAL_SERVICE_ABI_DESCRIPTOR.json'))
    rows=[]
    for row in reg['schedule']:
        folder=out/row['id'];dirs(folder);f,item=fields(template,reg,row);write(folder/'PANEL.json',[item])
        env=dict(template['native_environment'],TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),ROS_LOG_DIR=str(folder/'logs/ros'))
        spec=dict(template,**changes,**f,registered_root=str(folder),comparison_model=reg['comparison_model'],comparison_original_case=historical_ref()[0],
            registered_panel=ref(folder/'PANEL.json'),native_environment=env,terminal_fence_path='/dev/shm/V914-D3-F2-PREFLIGHT-NOT-ACTIVE/terminal')
        spec.pop('comparison_policy_seed',None)
        for k in ['tmp','logs','cache','data']:spec[k]=str(folder/k)
        validate(spec,reg,row,base);p=folder/'PREPARED_SPEC.json';write(p,spec)
        assert m.case_main(p,None,preflight=True)==0;rows.append(dict(id=row['id'],spec=ref(p)))
    parent=dict(read(old/'PARENT_PREPARED.json'),**changes,registered_root=str(out),role='V914_D3_F2_FIXED_REPLICATION',
        registry_scope='V914_D3_F2_FIXED_REPLICATION',cases=[c['spec']['path']for c in rows],new_physical_requests_budget=2,new_native_tick_budget=12406)
    for k in ['tmp','logs','cache','data']:parent[k]=str(out/k)
    write(out/'PARENT_PREPARED.json',parent)
    write(out/'PREPARED_ENTRY.json',dict(parent=ref(out/'PARENT_PREPARED.json'),cases=rows,CPU_membership_passed=True,
        actual_native_interpreter=__import__('sys').executable,physics_ticks=0,model_calls=0,no_new_owner_or_scheduler=True))
    port=read(old/'PORT_CPU_ACTUAL.json');port['reused_without_new_model_or_physics']=ref(old/'PORT_CPU_ACTUAL.json');write(out/'PORT_CPU_ACTUAL.json',port)
    print('V914_D3_FIXED_F2_PAIR_NATIVE_CPU_PASS_NO_NEW_PHYSICS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
