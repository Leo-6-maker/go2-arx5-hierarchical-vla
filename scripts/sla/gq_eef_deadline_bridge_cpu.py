"""Bind the deadline publisher to saved real Governor ACKs, no new reference installation."""
import argparse,hashlib,json,copy
from pathlib import Path
from gq_eef_deadline_bridge import publish,PACKET


def run(root):
    out=root/'GQ/EEF_DEADLINE_ACK_BRIDGE_CPU_02';assert not out.exists();out.mkdir(mode=0o700)
    case=root/'GQ_GOVERNOR_NATIVE_01/cases/GQ-G40-GOVERNOR-API-01/native-01'
    commands=[json.loads(x)for x in(case/'COMMANDS.private.jsonl').read_text().splitlines()]
    actors=[x for x in commands if x.get('phase')=='installed'][-20:];assert len(actors)==20
    rows=[]
    for i,r in enumerate(actors):
        events=r['evidence'];source=events[0]['bound_start']
        active=dict(source_mpc_s=source,receiver_events=events,wire_sha256=r['wire_sha256'])
        value=publish(active,generation=i+1,native_time_s=source,token=123,
            packet_path=out/'deadline.bin',armed_path=out/'armed')
        assert PACKET.unpack((out/'deadline.bin').read_bytes())[2:]==(i+1,source,source+.4)
        rows.append(value)
    rejected=[];template=copy.deepcopy(active)
    for kind in ['no_ACK','wrong_ACK','wrong_source','same_generation','wrong_token']:
        active=copy.deepcopy(template);generation=21;token=123;now=source
        if kind=='no_ACK':active['receiver_events']=[]
        if kind=='wrong_ACK':active['receiver_events'][0]['ref_id']='0'*64
        if kind=='wrong_source':now=source+.002
        if kind=='same_generation':generation=20
        if kind=='wrong_token':token=124
        before=(out/'deadline.bin').read_bytes()
        try:publish(active,generation=generation,native_time_s=now,token=token,packet_path=out/'deadline.bin',armed_path=out/'armed')
        except ValueError:rejected.append(kind)
        else:raise AssertionError('INVALID_DEADLINE_REFRESH_ACCEPTED')
        assert(out/'deadline.bin').read_bytes()==before
    assert len(rejected)==5
    value=dict(status='DEADLINE_PUBLISHER20_SAVED_REAL_ACKS_AND5_INVALID_REFRESH_CPU_CASES_PASS_NOT_NATIVE',
        archived_real_installed_ACKs=20,invalid_refresh_cases=rejected,rows=rows,
        publisher_SHA256=hashlib.sha256(Path(__import__('gq_eef_deadline_bridge').__file__).read_bytes()).hexdigest(),
        EEG_deadline_only_refreshed_by_real_installed_plan_source_not_gripper_commands=True,
        new_actual_reference_installs=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0)
    (out/'ACTUAL.json').open('x').write(json.dumps(value,indent=2)+'\n');print(json.dumps({k:v for k,v in value.items()if k!='rows'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
