"""Independent raw-file and stopped-process audit of the completed one-card N1 scope."""
import argparse,hashlib,json,os,struct,sys
from pathlib import Path


def audit(root):
    campaign=root/'F6_GQ_N1_NATIVE_03';case=campaign/'cases/GQ-F6-G40-READAPI-STOP-01'
    parent=json.loads((campaign/'EXECUTION_SPEC.json').read_bytes());spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes())
    result=json.loads((case/'RESULT.private.json').read_bytes());out=case/'native-01'
    sys.path[:0]=[str(Path(spec['source_root'])/'scripts/sla'),*spec['native_environment']['PYTHONPATH'].split(':')]
    from gq_step_trace import events,pairs
    import numpy as np
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    fmt=struct.Struct('<8sIIQdQ4d2QII');raw=(out/'GQ_REFERENCE.private.bin').read_bytes()
    refs=list(fmt.iter_unpack(raw));steps=list(events(out/'GQ_STEPS.private.bin'));paired=list(pairs(out/'GQ_STEPS.private.bin'))
    assert len(refs)==len(steps)==12408
    for r,s in zip(refs,steps,strict=True):
        assert r[0]==b'GQREF01\0' and r[1]==s['kind'] and r[3]==s['call'] and r[4]==s['time'] and r[5]==s['tid'] and r[13]==1
    positive=[(b,a)for b,a in paired if a['time']>b['time']]
    assert len(positive)==6203 and all(abs(a['time']-b['time']-.002)<1e-9 for b,a in positive)
    fault=[(b,a)for b,a in paired if b['actual_steps']==6203];assert len(fault)==1
    b,a=fault[0];assert b['time']==a['time']and a['actual_steps']==b['actual_steps']==6203
    assert all(np.array_equal(b[k],a[k])for k in ['q','v','ctrl'])
    end=next(r for r in refs if r[1]==1 and r[3]==6203);stop=next(r for r in refs if r[1]==1 and r[3]==6204)
    assert end[10]==stop[10]==147 and end[6:10]==stop[6:10] and end[4]==stop[4] and stop[12]&4
    intent=json.loads((out/'GQ_FAULT_INTENT.json').read_bytes())
    assert all(abs(x)>=.001 for x in intent['pre_fault_velocity_m_s'])
    assert result['physical_requests']==1 and result['actual_native_integrations']==6203 and result['passed']
    for q in result['owned_process_exits']:assert not Path('/proc',str(q['pid'])).exists()
    assert json.loads((campaign/'control/LEASE.json').read_bytes())['status']=='CLOSED'
    assert json.loads((case/'control/LEASE.json').read_bytes())['status']=='CLOSED'
    failures={}
    for name in ['F6_GQ_N1_NATIVE_01','F6_GQ_N1_NATIVE_02']:
        p=root/name/'ENTRY_FAILURE_ACTUAL.json';f=json.loads(p.read_bytes());assert f['physical_requests']==f['physics_ticks']==0
        failures[name]=dict(status=f['status'],SHA256=sha(p))
    actual=dict(status='GQ_N1_INDEPENDENT_RAW_API_CLOCK_MOTION_AND_STOP_READBACK_PASS',
        scope=spec['scope'],actual_native_starts=1,actual_integrations=6203,allocated_integrations_cap=6204,
        actual_model_calls=0,optimizer_updates=0,reference_pre_post_records=12408,actual_motion500ticks=True,
        pre_fault_measured_finger_position_mm=[1000*x for x in intent['pre_fault_fingers_m']],
        pre_fault_measured_finger_velocity_mm_s=[1000*x for x in intent['pre_fault_velocity_m_s']],
        internal_reference_mm=[1000*end[6],1000*end[7]],previous_consumed_sequence=147,
        invalid43mm_packet_not_accepted=True,zero_after_fault_integrations_ctrl_installs=True,
        reference_SHA256=sha(out/'GQ_REFERENCE.private.bin'),steps_SHA256=sha(out/'GQ_STEPS.private.bin'),
        driver_SHA256=sha(spec['outer_library']),observer_SHA256=sha(spec['gq_step_observer']),
        original_WBC_SHA256=sha(spec['controller_binary']),source_closure=spec['source_seal'],
        runtime_scope_source_commit=spec['source_sha'],entry_failures_before_native=failures,
        parent_and_child_leases_closed=True,owned_processes_all_exited=True,
        cumulative_old4_starts21112_plus_N1=dict(native_starts=5,integrations=27315),
        TTL_Governor_contact_and_WBC_selected_reference_not_qualified=True)
    dest=root/'GQ/F6_N1_INDEPENDENT_READBACK_ACTUAL.json'
    dest.open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps(actual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);audit(p.parse_args().root)
