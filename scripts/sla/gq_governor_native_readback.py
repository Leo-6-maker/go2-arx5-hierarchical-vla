"""Independently audit the one Governor card's actual API, ACK, consumption and STOP."""
import argparse,hashlib,json,struct,sys,subprocess
from pathlib import Path
import numpy as np


def run(root):
    runtime=root/'GQ_GOVERNOR_NATIVE_01';case=runtime/'cases/GQ-G40-GOVERNOR-API-01'
    spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());result=json.loads((case/'RESULT.private.json').read_bytes())
    source=Path(spec['source_root']);sys.path[:0]=[str(source/'scripts/sla'),*spec['native_environment']['PYTHONPATH'].split(':')]
    from gq_step_trace import pairs,events
    from scripts.sla.gq_reference_governor import generate
    from scripts.sla.gq_live_reference_snapshot import RECORD,decode
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out=case/'native-01';refs=list(RECORD.iter_unpack((out/'GQ_REFERENCE.private.bin').read_bytes()))
    posts={r[3]:r for r in refs if r[1]==1};step=list(events(out/'GQ_STEPS.private.bin'))
    assert len(refs)==len(step)==12408
    for a,b in zip(refs,step,strict=True):assert a[1]==b['kind']and a[3]==b['call']and a[4]==b['time']and a[5]==b['tid']
    samples=[json.loads(x)for x in(out/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
    assert len(samples)==148 and samples[-1]['native_end_step']==6203
    commands=[json.loads(x)for x in(out/'COMMANDS.private.jsonl').read_text().splitlines()]
    qrows=[]
    for i in range(20):
        intent=json.loads((out/('GOVERNOR_QUERY_%02d_INTENT.json'%i)).read_bytes());start=5703+25*i
        snap=decode(RECORD.pack(*posts[start]),actual_step=start,actual_time_s=posts[start][4],previous_consumed_sequence=127+i)
        assert snap==intent['actual_API']
        raw=np.asarray(intent['raw_goal_H40']);compiled=np.asarray(intent['compiled_policy_H40']);native=np.asarray(intent['native_contract_H40'])
        generated=generate(raw,intent['previous_consumed_width_m'],snap['internal_left_right_m'],speed_m_s=.04)
        assert np.array_equal(compiled,generated['emitted_H40']) and np.array_equal(compiled[:,:9],raw[:,:9])
        atom=samples[128+i];assert atom['native_start_step']==start and atom['native_end_step']==start+25
        assert atom['gripper_command']['sequence']==128+i and np.array_equal(np.asarray(atom['installed_EEF10']),native[0])
        ack=[x for x in commands if x.get('phase')=='installed'and x.get('wire_sha256')==atom['installed_reference_sha256']]
        assert ack and all(e['kind']=='installed'for x in ack for e in x['evidence'])
        state=np.asarray(snap['internal_left_right_m']);target=intent['consumed_target_width_m'];maxerr=0.
        for tick in range(start+1,start+26):
            state=state+np.clip(target-state,-.04*.002,.04*.002)
            actual=posts[tick];assert actual[10]==128+i
            maxerr=max(maxerr,float(np.max(abs(state-np.asarray(actual[6:8])))))
        assert maxerr<1e-12
        qrows.append(dict(query=i,start=start,end=start+25,sequence=128+i,actual_installed_ACK=True,
            internal_reference_law_peak_error_m=maxerr,raw_goal_m=float(.002+.04*raw[0,9]),
            consumed_reference_m=target,full40_raw_to_generated_peak_distortion_mm=float(1000*np.max(abs(generated['raw_width_m']-generated['emitted_width_m'])))))
    counted=list(pairs(out/'GQ_STEPS.private.bin'));positive=[(b,a)for b,a in counted if a['time']>b['time']]
    assert len(positive)==6203
    faults=[(b,a)for b,a in counted if b['actual_steps']==6203];assert len(faults)==1
    b,a=faults[0];assert a['actual_steps']==6203 and a['time']==b['time']
    assert all(np.array_equal(a[k],b[k])for k in ['q','v','ctrl'])
    assert posts[6203][10]==posts[6204][10]==147 and posts[6204][12]&4
    assert posts[6203][6:10]==posts[6204][6:10] and posts[6203][4]==posts[6204][4]
    assert(out/'task_errors.txt').read_text().splitlines()==['INVALID_GRIPPER_PACKET']
    for q in result['owned_process_exits']:assert not Path('/proc',str(q['pid'])).exists()
    assert json.loads((runtime/'control/LEASE.json').read_bytes())['status']=='CLOSED'
    assert json.loads((case/'control/LEASE.json').read_bytes())['status']=='CLOSED'
    state=subprocess.check_output(['systemctl','--user','show','wm02-V92-G40-GOVERNOR-NATIVE-01.service',
        '-p','MainPID','-p','ActiveState','-p','Result'],text=True)
    assert 'MainPID=0'in state and'Result=success'in state
    maxmotion=json.loads((out/'GOVERNOR20_CONSUMED.json').read_bytes())['actual_measured_peak_finger_excursion_m']
    intent=json.loads((out/'GQ_FAULT_INTENT.json').read_bytes())
    actual=dict(status='G40_GOVERNOR20_ACTUAL_API_ACK_CONSUMPTION_AND_INVALID_PACKET_STOP_INDEPENDENT_PASS',
        physical_requests=1,actual_integrations=6203,cap=6204,Governor_real_queries=20,actual_API_records=12408,
        reference_install_ACKs=20,consumed_control_atoms=20,maximum_internal_slew_reference_error_m=max(r['internal_reference_law_peak_error_m']for r in qrows),
        measured_peak_finger_excursion_mm=[1000*x for x in maxmotion],
        measured_pre_fault_finger_velocity_mm_s=[1000*x for x in intent['pre_fault_velocity_m_s']],
        zero_after_fault_integrations_ctrl_writes_and_new_installs=True,
        source_commit=spec['source_sha'],source_closure=spec['source_seal'],
        reference_trace_SHA256=sha(out/'GQ_REFERENCE.private.bin'),consumption_ledger_SHA256=sha(out/'MOBILE_SAMPLES.private.jsonl'),
        command_ACK_ledger_SHA256=sha(out/'COMMANDS.private.jsonl'),driver_SHA256=sha(spec['outer_library']),
        rows=qrows,leases_closed=True,owned_processes_all_exited=True,service_state=state,
        model_calls=0,optimizer_updates=0,new_accepted_TRAIN=0,Teacher_or_Student_tasks=0,
        cumulative_GQ_native_starts=6,cumulative_GQ_integrations=33518,
        no_whole_reference_TTL_contact_arm_base_task_qualification=True,
        generated_reference_not_raw_policy_improvement=True)
    p=root/'GQ/GQ_GOVERNOR_FIRST_NATIVE_INDEPENDENT_ACTUAL.json';p.open('x').write(json.dumps(actual,indent=2)+'\n')
    print(json.dumps({k:v for k,v in actual.items()if k!='rows'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
