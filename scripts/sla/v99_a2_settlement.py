"""Settle the stopped A2 card; preserve usable-prefix evidence without admitting it."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def run(root):
    s=root/'V99/A2_NATIVE_ENTRY_01';case=s/'V99_D9_F1_A2_QUAL_01';n=case/'native-01'
    out=root/'V99/A2_SETTLEMENT_01';assert not out.exists()
    def read(p):return json.loads(p.read_bytes())
    def ref(p):return dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    closed=read(s/'STAGE_CLOSE_ACTUAL.json');result=read(case/'RESULT.private.json');spec=read(case/'EXECUTION_SPEC.json')
    assert closed['started_cards']==[case.name]and closed['unknown_native_results']==0
    assert result['unsafe']and not result['technical_failure']and result['shutdown_clean']
    assert result['physics_stops']==[dict(kind='stop',reason='ILLEGAL_CONTACT',steps=22077)]
    assert result['trace_audit']['STOP_observed']and result['trace_audit']['integrations_after_first_STOP']==0
    assert result['trace_audit']['status']=='RECORDED_TRACE_CHECKS_PASS'
    assert all(v['exit_code']==0 for v in result['owned_process_exits'])
    assert all(read(p)['status']=='CLOSED'for p in s.rglob('LEASE.json'))
    show=subprocess.run(['systemctl','--user','show','wm02-V99-A2-D9-01.service','-p','MainPID','-p','ActiveState','-p','ControlGroup','-p','ExecMainStatus'],capture_output=True,text=True,check=True).stdout
    assert'MainPID=0'in show and'ActiveState=inactive'in show and'ControlGroup=\n'in show and'ExecMainStatus=0'in show
    assert all(not Path('/proc',str(p)).exists()for p in [3050175,3050230]+[x['pid']for x in result['owned_process_exits']])
    for cid in ['V97_D9_F2_FIT_01','V97_D9_F2_HEAD_HELD_01']:
        assert not(s/cid/'NATIVE_REQUEST.json').exists()and not(s/cid/'native-01').exists()
    from v97_d9_native_entry import entry
    entry().bind_native(spec)
    import numpy as np
    import mujoco
    from go2arx5_vla.world_model.native_replay import forbid_integration
    from v99_genuine_only_selection import select
    import v97_f9_dataset_contract as contract
    with forbid_integration(mujoco)as effects:
        roles=read(n/'V97_ROLE_PROGRESS.private.json');genuine=[v for v in roles if v['genuine_student_visited_correction']]
        assert len(roles)==65 and len(genuine)==23
        assert [v['role']for v in roles[:4]]==['STUDENT','TEACHER','STUDENT','TEACHER']
        syncs=sorted(n.glob('g7-queries/*/V97_EXTERNAL_CONSUMPTION_SYNC.private.json'))
        assert [int(p.parent.name)for p in syncs]==list(range(3,46,2))
        assert all(read(p)['method']=='T1'and read(p)['phase_and_jaw_clock_preserved']for p in syncs)
        selected=select(case);assert selected['selected_genuine']==23 and selected['selected_continuation']==0
        queries=[read(p)for p in sorted(n.glob('g7-queries/*/QUERY_ACTUAL.private.json'))]
        assert len(queries)==66
        assert all(q['full_P10']and q['confirmed_atoms']==10 for q in queries[:-1])
        partial=queries[-1];assert partial['confirmed_atoms']==4 and not partial['full_P10']
        assert sum(q['confirmed_atoms']for q in queries)==654
        commands=[json.loads(line)for line in(n/'COMMANDS.private.jsonl').open()]
        decisions=[c for c in commands if c.get('phase')=='V97_APPROVED_UPPER_SOURCE']
        assert not any(v.get('A2_candidate')for v in decisions)
        neural=[json.loads(line)for line in(s/'COMPONENT_CALLS.jsonl').open()]
        assert collections.Counter((v['component'],v['request'])for v in neural if v['kind']=='START')==collections.Counter((v['component'],v['request'])for v in neural if v['kind']=='COMPLETE')
        assert closed['component_counts']==dict(START=69,COMPLETE=69)
        model=mujoco.MjModel.from_binary_path(spec['model_path']);stop_state=None
        for line in(n/'physics.jsonl').open():
            v=json.loads(line)
            if v.get('kind')=='sample'and v.get('illegal_contact'):stop_state=v
        assert stop_state and stop_state['step']==22077
        contacts=[]
        for c in stop_state['contacts']:
            bodies=[model.body(int(model.geom_bodyid[c[k]])).name for k in ['geom1','geom2']]
            if any(b.startswith('x5_')for b in bodies):contacts.append(dict(bodies=bodies,geoms=[c['geom1'],c['geom2']],distance_m=c['dist'],normal_force_N=c['force'][0]))
        assert len(contacts)==1 and contacts[0]['bodies']==['x5_link6','task_blue_cube']
        actual=[json.loads(line)for line in(n/'MOBILE_SAMPLES.private.jsonl').open()if 'MOBILE_TASK'in line]
        accepted={a['native_end_step']:a['accepted_boundary']['accepted_pose7']for q in queries for a in q['confirmed_intervals']}
        last=actual[-1];windows=[]
        for tick_span in [250,500]:
            first=next(a for a in actual if a['native_end_step']==last['native_end_step']-tick_span)
            p0,p1=np.asarray(first['actual_TCP']),np.asarray(last['actual_TCP'])
            b0,b1=np.asarray(first['measured_MPC_mount']),np.asarray(last['measured_MPC_mount'])
            z0,z1=accepted[first['native_end_step']][2],accepted[last['native_end_step']][2]
            windows.append(dict(first_end_step=first['native_end_step'],last_end_step=last['native_end_step'],duration_s=tick_span*.002,
                actual_TCP_z_delta_mm=1000*(p1[2,3]-p0[2,3]),measured_mount_height_delta_mm=1000*(b1[2,3]-b0[2,3]),
                accepted_reference_z_delta_mm=1000*(z1-z0),
                final_actual_TCP_minus_accepted_z_mm=1000*(p1[2,3]-z1),not_a_causal_contribution_decomposition=True))
        admission=contract.audit_native([case,s/'V97_D9_F2_FIT_01',s/'V97_D9_F2_HEAD_HELD_01'])
        assert not admission['passed']and not any(x in sys.modules for x in ['jax','optax','flax','openpi'])
        assert not effects
    old=read(root/'V99/T1_NATIVE_SETTLEMENT_01/PUBLIC_ACTUAL.json');gpu=closed['model_process_seconds']+closed['noise_GPU_seconds']
    last_s=next(x for x in reversed(roles)if x['role']=='STUDENT');last_g=genuine[-1]
    first10=genuine[:10];q10=read(n/'g7-queries'/f"{first10[-1]['query']:04d}"/'QUERY_ACTUAL.private.json')
    v=dict(schema='V99_A2_SINGLE_F1_STOPPED_SETTLEMENT_ACTUAL',card=case.name,
        execution_code_SHA='6646987f1241336d34ec48d025d9aadad933ce26',approved_scope_SHA='b1705aa452662f331a28ccfd8487cca32cc77c3c',
        native_starts=1,native_ticks=22077,student_combos=23,component_START=69,component_COMPLETE=69,
        technical_failure=False,unsafe=True,stop_reason='ILLEGAL_CONTACT',contact=contacts[0],
        STOP_integrations_after=0,all_original_guards_unchanged=True,trace_integrity_pass=True,
        true_bidirectional_handoff=True,completed_T1_returns=22,complete_role_counts=dict(collections.Counter(x['role']for x in roles)),
        A2_actual_activations=0,no_actual_Student_proposal_refusal=True,
        not_a_native_A2_acceleration_rescue=True,changed_seed_not_matched_A_B=True,
        raw_genuine_prefixes=23,independently_joined_genuine_prefixes=selected['selected_genuine'],
        continuation_completed=selected['excluded_Teacher_continuation'],selected_continuation_for_fit=0,
        eligible_for_F9_fit=0,whole_episode_native_admission_pass=False,
        coverage=dict(at_or_inside40mm=sum(x['wrist_Oracle_gap_m']<=.04 for x in genuine),
            between40and80mm=sum(.04<x['wrist_Oracle_gap_m']<=.08 for x in genuine),
            beyond80mm=sum(x['wrist_Oracle_gap_m']>.08 for x in genuine),
            Teacher_phases=dict(collections.Counter(x['Teacher_stage']for x in genuine))),
        last_Student_query=last_s['query'],last_Student_complete_end_step=last_s['native_step']+250,
        physical_STOP_after_last_Student_s=(22077-last_s['native_step']-250)*.002,
        unsafe_final_query=dict(query=65,role='TEACHER',prestate_origin='TEACHER',Teacher_stage='DESCEND',native_start_step=21953,
            complete_atoms=4,ACK_terminal_step=partial['terminal_native_step'],ACK_unconfirmed_ticks=partial['unconfirmed_native_ticks'],
            physical_partial_ticks=22077-21953-4*25,last_physical_tick_without_complete_ACK=22077-partial['terminal_native_step']),
        accepted_reference_and_achieved_diagnostics=windows,controller_selected_policy_ID='UNKNOWN_NOT_EXPORTED',
        actual_task_success=False,Teacher_auxiliary_success=False,autonomous_success=False,
        F2_G02_started=False,F2_G01_started=False,F9_started=False,no_automatic_replacement=True,
        retrospectively_observed_complete_boundaries=dict(
            first10_genuine_complete_end_step=q10['terminal_native_step'],
            first_sticky_near40_Teacher_query=last_g['query'],
            first_sticky_Teacher_complete_end_step=last_g['native_step']+250,
            post_RGB_present=True,only_actual_historical_prefix_not_a_new_safe_episode=True,
            alternative_earlier_collection_termination_is_new_unapproved_factor=True),
        resources=dict(new_GPU_seconds=gpu,noise_GPU_seconds=closed['noise_GPU_seconds'],model_resident_seconds=closed['model_process_seconds'],
            cumulative_D9_GPU_seconds=old['resources']['D9_GPU_seconds']+gpu,
            cumulative_experience_GPU_seconds=old['resources']['cumulative_experience']['experience_GPU_seconds']+gpu,
            cumulative_starts=12,cumulative_native_ticks=227374+22077,cumulative_combos=588+23,cumulative_components=1374+69,
            formal_updates_unchanged=2500,fixed_START_unchanged=2364,fixed_COMPLETE_unchanged=2362),
        close=dict(service='wm02-V99-A2-D9-01.service',inactive=True,MainPID=0,empty_cgroup=True,ExecMainStatus=0,
            leases_CLOSED=3,all_owned_processes_absent=True,worker_exit=closed['worker_exit']),
        receipt_refs={p.name:ref(p)for p in [s/'STAGE_CLOSE_ACTUAL.json',s/'COMPONENT_CALLS.jsonl',case/'RESULT.private.json',case/'EXECUTION_SPEC.json',n/'V97_ROLE_PROGRESS.private.json',n/'physics.jsonl',n/'MOBILE_SAMPLES.private.jsonl']})
    out.mkdir(mode=0o700)
    (out/'PUBLIC_ACTUAL.json').write_text(json.dumps(v,indent=2)+'\n')
    (out/'ORIGINAL_F9_ADMISSION_ACTUAL.json').write_text(json.dumps(admission,indent=2)+'\n')
    print(json.dumps(v))


if __name__=='__main__':run(Path(sys.argv[1]))
