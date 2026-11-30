"""Independent archive review of both closed allocated bad-packet STOP cards."""
import argparse,json,struct,os,subprocess
from pathlib import Path
import numpy as np
from gq_step_trace import pairs
from v91_runtime_audit import sha,write


def read(p):return json.loads(Path(p).read_bytes())


def run(root):
    native=root/'GQ_STOP_NATIVE_04';panel=read(native/'ACTUAL.json')
    assert panel['status']=='TWO_STOP_CARDS_CLOSED'and len(panel['records'])==2
    assert panel['actual_native_starts']==2 and panel['actual_integrations']==12406
    assert read(native/'control/LEASE.json')['status']=='CLOSED'
    status=subprocess.check_output(['systemctl','--user','show','wm02-V92-GQ-STOP-NATIVE-04.service',
        '-p','MainPID','-p','ActiveState','-p','Result','-p','ExecMainStatus'],text=True)
    assert 'MainPID=0'in status and 'Result=success'in status and 'ExecMainStatus=0'in status
    reports=[];all_pids=[]
    for card in panel['records']:
        case=native/'cases'/card['card'];spec=read(case/'EXECUTION_SPEC.json');out=case/'native-01'
        assert card['passed']and card['actual_native_integrations']==6203
        lease=read(case/'control/LEASE.json');assert lease['status']=='CLOSED'and lease['spec_sha256']==sha(case/'EXECUTION_SPEC.json')
        assert all(x['exit_code']==0 for x in card['owned_process_exits'])
        all_pids.extend(x['pid']for x in card['owned_process_exits'])
        commands=read(out/'PROCESS_COMMANDS.private.json')
        all_pids.extend(x['pid']for x in commands)
        identity=read(out/'GQ_LOADED_BEFORE_MOTION.private.json')
        assert identity['controller_SHA256']=='9e8ce46837d09bc39ae04d4b49f1ce4dd8c8c2d31bea39eac56c5806d108c1f3'
        assert identity['loaded_library_SHA256'][spec['outer_library']]==spec['frozen_files'][spec['outer_library']]
        intent=read(out/'GQ_FAULT_INTENT.json');assert sha(out/'gripper.bin')==intent['invalid_packet_SHA256']
        magic,seq,source,value,expiry=struct.unpack('<8sQddd',(out/'gripper.bin').read_bytes())
        assert magic==b'GRTGRIP1'and seq==148 and value==.043/.044 and abs(expiry-source-.4)<1e-12
        assert abs(source-.002*6203)<1e-8
        assert(out/'task_errors.txt').read_text().splitlines()==['INVALID_GRIPPER_PACKET']
        events=list(pairs(out/'GQ_STEPS.private.bin'));fault=[(b,a)for b,a in events if b['actual_steps']==6203]
        assert len(fault)==1 and len(events)==6204
        before,after=fault[0];assert after['actual_steps']==before['actual_steps']==6203
        assert before['time']==after['time']
        assert all(np.array_equal(before[k],after[k])for k in('q','v','ctrl'))
        fault_seconds=before['monotonic_ns']/1e9
        planner=[json.loads(x)for x in(out/'planner.jsonl').read_text().splitlines()]
        new_installs=[x for x in planner if x['kind']in('accept','installed')and x['monotonic_s']>=fault_seconds]
        assert new_installs==[]
        clock=[json.loads(x)for x in(out/'CLOCK_RESUME_REQUESTS.jsonl').read_text().splitlines()]
        grants=[x for x in clock if x['requested_step']==6204]
        assert len(grants)==1 and grants[0]['publication_count']==1
        assert grants[0]['monotonic_s']<fault_seconds
        no_requests_after=[x for x in clock if x['monotonic_s']>after['monotonic_ns']/1e9]
        assert no_requests_after==[]
        actual_steps=[a['actual_steps']for b,a in events if a['time']>b['time']]
        assert actual_steps==list(range(1,6204))
        signals=[x.split('\t')for x in(out/'GQ_SIGNAL.private.tsv').read_text().splitlines()]
        assert any(float(x[2])>=11.406-1e-8 and x[5]==spec['native_binary']and x[6]=='_Z13signalHandleri'for x in signals)
        reports.append(dict(card=card['card'],variant=card['variant'],result_SHA256=sha(case/'RESULT.private.json'),
            allocated_scope=spec['scope'],actual_steps=6203,confirmed_bad_packet_sequence=seq,
            confirmed_invalid_working_width_m=.043,actual_fault_step_call=6204,
            actual_integrations_after_fault=0,changed_q_v_ctrl_fields_after_fault=0,
            new_planner_accept_or_install_events_after_fault=0,actual_clock_grants_for_fault=1,
            extra_clock_grants_after_fault=0,final_driver_packet_has_same_invalid_SHA=True,
            all_inner_and_outer_and_driver_step_counts_agree=card['detail']['original_inner_pre_and_post_step_tokens_match_all_actual_integrations'],
            real_post_initialization_SIGINT_disposition_observed=True,all_owned_processes_exit0=True,case_lease_closed=True,
            driver_SHA256=spec['frozen_files'][spec['outer_library']],controller_SHA256=identity['controller_SHA256'],
            step_trace_SHA256=sha(out/'GQ_STEPS.private.bin'),planner_events_SHA256=sha(out/'planner.jsonl'),
            actual_loaded_map_SHA256=sha(out/'GQ_LOADED_BEFORE_MOTION.private.json')))
    # Do not infer process death from an old PID alone; inspect actual owned
    # native executable identities under this UID, without touching others.
    templates=[read(p)for p in read(native/'EXECUTION_SPEC.json')['gq_templates']]
    executables={s[k]for s in templates for k in ('native_binary','controller_binary','solver_binary')}
    live=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid==2009 and os.readlink(p/'exe')in executables:live.append(p.name)
        except(OSError,ProcessLookupError):pass
    assert not live
    output=root/'GQ/GQ_STOP_NATIVE04_INDEPENDENT_TERMINAL_ACTUAL.json';assert not output.exists()
    write(output,dict(status='G40_R2_AND_G60_R2_BAD_PACKET_NATIVE_STOP_QUALIFIED_ONLY',
        panel_SHA256=sha(native/'ACTUAL.json'),cards=reports,systemd_terminal=status,
        actual_panel_starts=2,actual_panel_ticks=12406,allocated_panel_tick_cap=12408,
        prior_technical_starts_retained=2,prior_technical_ticks_retained=8706,
        cumulative_GQ_actual_starts=4,cumulative_GQ_actual_ticks=21112,
        actual_driver_fault_entries=2,actual_integrations_after_fault_total=0,
        no_project_native_process_remaining=True,parent_and_case_leases_closed=True,
        broader_stale_reordered_and_whole_reference_TTL='NOT_PHYSICALLY_QUALIFIED; SEPARATE_SCOPE',
        repeated_calls_after_stop='CLOSED_OWNER_REQUEST_REFUSAL_ONLY; NO_REPEATED_NATIVE_STEP_CALLS',
        full_G40_G60_physical_speed_contact_arm_base_qualification=False,
        original_G40_default_and_old_F4_results_unchanged=True,model_calls=0,optimizer_updates=0,new_TRAIN=0,
        new_physics_added_by_review=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='BOTH_BAD_PACKET_NATIVE_STOP_PASS',actual_starts=2,actual_ticks=12406,
        post_fault_ticks=0,cumulative_GQ_ticks=21112,broader_qualification=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
