"""Check every normal STOP-card jaw input against the actual original codec."""
import argparse,json
from pathlib import Path
import numpy as np
from gq_stop_native import jaw_fraction_grid
from v91_runtime_audit import sha,write


def run(root):
    from scripts.pi0294.task_gripper_contract import WORKING_OPEN,WORKING_CLOSED,MECHANICAL_TRAVEL,require_working_target
    from scripts.pi0291_arx5_data.native_dataset import pose10
    from go2arx5_vla.world_model.init_trace_reader import read_trace
    from go2arx5_vla.world_model.multitask_state_v6 import packets
    from gq_step_trace import pairs
    out=root/'GQ/STOP_WAVEFORM_CPU_R2';assert not out.exists();out.mkdir(mode=0o700)
    literal_failed=False
    try:require_working_target(np.array([.042/.044]))
    except ValueError as exc:literal_failed=str(exc)=='OUTSIDE_DECLARED_GRIPPER_WORKING_TARGET_RANGE_NO_CLIP'
    assert literal_failed
    hold=np.repeat(pose10(np.eye(4),WORKING_OPEN/MECHANICAL_TRAVEL)[None],40,axis=0)
    require_working_target(hold[:,9])
    previous=WORKING_OPEN;consumed=[];rows=[]
    for i in range(20):
        fraction=jaw_fraction_grid(i);require_working_target(fraction)
        width=fraction*MECHANICAL_TRAVEL
        # The normal card chooses20mm/s with the original40mm/s cap.
        speed=abs(np.diff(np.r_[previous,width]))/.05
        assert np.max(speed)<=.04+1e-12
        assert width.min()>=WORKING_CLOSED and width.max()<=WORKING_OPEN
        row=dict(index=i,first_width_m=float(width[0]),max_H40_and_first_seam_speed_m_s=float(speed.max()))
        rows.append(row);consumed.append(width[0]);previous=width[0]
    assert abs(consumed[0]-WORKING_OPEN)<1e-16 and abs(consumed[-1]-(WORKING_OPEN-.019))<1e-16
    # Existing native attempt's instrumentation agreement is real evidence;
    # this audit adds no native tick and cannot turn it into a STOP pass.
    case=root/'GQ_STOP_NATIVE_02/cases/GQ-STOP-G40_STOP_LATCH-01/native-01'
    outer=list(pairs(case/'GQ_STEPS.private.bin'));assert len(outer)==2503
    inner=read_trace(case/'init.trace')
    for kind,offset in ((11,1),(12,0)):
        rr=[x for x in inner if x['kind']==kind];assert len(rr)==2503
        assert[x['token']for x in rr]==list(range(1,2504))
        assert all(abs(x['sim_time_s']-.002*(x['token']-offset))<1e-8 for x in rr)
    assert sum(1 for _ in packets(case/'state.bin.journal'))==2503
    write(out/'ACTUAL.json',dict(status='ORIGINAL_CANONICAL_ENDPOINT_AND_ALL_NORMAL_WAVEFORMS_CPU_PASS_NO_GATE_CHANGE',
        old_literal_fraction=repr(.042/.044),canonical_fraction=repr(WORKING_OPEN/MECHANICAL_TRAVEL),
        old_literal_hex=(.042/.044).hex(),canonical_hex=(WORKING_OPEN/MECHANICAL_TRAVEL).hex(),
        actual_original_gate_reproduces_old_rejection=True,normal_hold_and_all20_H40_grids_admitted=True,
        all_first_seams_checked=True,rows=rows,original_working_range_m=[WORKING_CLOSED,WORKING_OPEN],
        original_contract_source_SHA256=sha(Path(__import__('scripts.pi0294.task_gripper_contract',fromlist=['x']).__file__)),
        old2503_outer_inner_driver_counters_agree=True,old_fault_injection_NOT_REACHED=True,
        native_STOP_not_qualified=True,new_native_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        worker_SHA256=sha(Path(__file__)),native_entry_SHA256=sha(Path(__file__).with_name('gq_stop_native.py'))))
    print(json.dumps(dict(status='CANONICAL_WAVEFORM_ALL20_H40_CPU_PASS',literal_rejection_retained=True,old_actual_ticks=2503,new_ticks=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
