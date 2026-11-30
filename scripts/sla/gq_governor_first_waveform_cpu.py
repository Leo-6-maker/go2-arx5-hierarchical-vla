"""Preflight the first actual-API G40 Governor no-contact proposal, never launch it."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
from gq_live_reference_snapshot import RECORD,decode
from gq_reference_governor import generate


def run(root):
    from scripts.pi0294.task_gripper_contract import WORKING_OPEN,WORKING_CLOSED,MECHANICAL_TRAVEL,require_working_target
    o=root/'F6_GQ_N1_NATIVE_03/cases/GQ-F6-G40-READAPI-STOP-01/native-01'
    records=list(RECORD.iter_unpack((o/'GQ_REFERENCE.private.bin').read_bytes()))
    posts={r[3]:r for r in records if r[1]==1};checks=0
    for step in range(5703,6204):
        r=posts[step];value=decode(RECORD.pack(*r),actual_step=step,actual_time_s=r[4],previous_consumed_sequence=r[10])
        assert value['internal_left_right_m']==list(r[6:8]);checks+=1
    r=posts[5703];bad=[]
    for key,value in [(0,b'INVALID\0'),(1,0),(2,2),(3,5702),(4,r[4]-.002),(5,0),(6,float('nan')),
        (7,.043),(9,r[4]),(10,126),(11,5704),(12,7),(13,0)]:
        v=list(r);v[key]=value;bad.append(RECORD.pack(*v))
    bad += [RECORD.pack(*r)[:-1],RECORD.pack(*posts[6204])]
    for raw in bad:
        try:decode(raw,actual_step=5703,actual_time_s=r[4],previous_consumed_sequence=127)
        except ValueError:pass
        else:raise AssertionError('STALE_OR_FAULT_API_SNAPSHOT_ACCEPTED')
    state=np.array(r[6:8]);previous=WORKING_OPEN;rows=[]
    for i in range(20):
        goal=WORKING_CLOSED if i<10 else WORKING_OPEN
        raw=np.zeros((40,10),np.float64);raw[:,9]=(goal-.002)/.04
        got=generate(raw,previous,state,speed_m_s=.04)
        width=got['emitted_width_m'];require_working_target(width/MECHANICAL_TRAVEL)
        peak=float(np.max(abs(np.diff(np.r_[previous,width])))/.05)
        assert peak<=.04+1e-12
        # Actual native card would consume only one 25-tick atom, query anew,
        # and use the actual API there. CPU prediction never substitutes it.
        for _ in range(25):state+=np.clip(width[0]-state,-.04*.002,.04*.002)
        assert np.max(abs(state-width[0]))<1e-12
        previous=float(width[0])
        rows.append(dict(query=i,goal_m=goal,first_emitted_m=previous,fullH40_and_first_seam_peak_m_s=peak,
            maximum_raw_to_emitted_distortion_mm=float(1000*np.max(abs(width-goal))),
            full40_working_range_checked=True,next_boundary_API_required_in_native=True))
    assert abs(rows[9]['first_emitted_m']-.022)<1e-12 and abs(rows[-1]['first_emitted_m']-WORKING_OPEN)<1e-12
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    value=dict(status='G40_FIRST_GOVERNOR_API_READER_AND20_QUERY_WAVEFORM_CPU_PASS_NOT_ALLOCATED',
        real_API_valid_snapshots_checked=checks,rejected_stale_partial_fault_fixtures=len(bad),
        governor_queries=20,normal_motion_ticks_if_allocated=500,full_H40_checked=True,rows=rows,
        snapshot_source_SHA256=sha(Path(__import__('gq_live_reference_snapshot').__file__)),
        Governor_source_SHA256=sha(Path(__import__('gq_reference_governor').__file__)),
        baseline_driver_observer_not_changed=True,model_calls=0,optimizer_updates=0,new_physics_ticks=0,
        no_TTL_contact_or_task_qualification=True)
    p=root/'GQ/F6_GOVERNOR_FIRST_WAVEFORM_CPU_ACTUAL.json';p.open('x').write(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items()if k!='rows'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
