"""Replay actual S/T/S failure; test explicit external-consumption Teacher state candidate."""
import argparse
import copy
from pathlib import Path
import numpy as np
import mujoco
from v94_r4_experience_prepare import read,ref,sha,write
from v97_d9_cpu import load_teacher,packets_for
from v98_teacher_external_prefix import synchronize
from go2arx5_vla.world_model.multitask_state_v6 import TwoObjectState
from go2arx5_vla.world_model.native_replay import forbid_integration


def run(root):
    case=root/'V98/D9_ENTRY_01/V97_D9_F1_CLOCK_SUCCESSOR_01';native=case/'native-01';out=root/'V98/FUTURE_NATIVE_CPU_02'
    assert not out.exists()and read(case/'control/LEASE.json')['status']=='CLOSED'
    s=read(case/'EXECUTION_SPEC.json');queries={i:native/'g7-queries'/f'{i:04d}'for i in [0,1,3]}
    metas={i:read(p/'INPUT_META.private.json')for i,p in queries.items()}
    packets=packets_for(native/'state.bin.journal',{m['native_state_sha256']for m in metas.values()})
    module=load_teacher();old_rejection=None;repaired=False;repair_rejection=None;evidence=None
    with forbid_integration(mujoco)as effects:
        model=mujoco.MjModel.from_binary_path(s['model_path']);reader=TwoObjectState(model,'blue')
        samples={i:reader.update(packets[m['native_state_sha256']])for i,m in metas.items()}
        span_diagnostic=None
        teacher=module.EarlyTeacher(samples[0],samples[0],s['mobile_condition'],s['multitask_geometry'],'HOLD-blue',metas[0]['previous_reference']['width_m'])
        with np.load(queries[1]/'INPUT.npz')as f:reference=f['accepted_reference_TCP'].copy()
        commands=[__import__('json').loads(x)for x in(native/'COMMANDS.private.jsonl').read_text().splitlines()]
        base=next(np.asarray(e['poses'][0][7:])for x in commands if x.get('phase')=='installed'for e in x['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
        teacher,program,_,_=module.checked_plan(teacher,samples[1],reference,metas[1]['previous_reference'],base)
        with np.load(queries[1]/'V97_TEACHER_CANDIDATE.npz')as f:
            original_program=f['world_reference_H40'].copy()
        replay_error=float(np.max(np.abs(program.decoded_H40-original_program)))
        print('TEACHER_REPLAY_MAX_ABS',replay_error,flush=True)
        assert np.allclose(program.decoded_H40,original_program,rtol=0,atol=1e-10)
        teacher.commit(program,6203)
        consumed=read(native/'g7-queries/0002/QUERY_ACTUAL.private.json')
        with np.load(queries[3]/'INPUT.npz')as f:reference=f['accepted_reference_TCP'].copy()
        try:module.checked_plan(copy.deepcopy(teacher),samples[3],reference,metas[3]['previous_reference'],base)
        except ValueError as error:old_rejection=str(error)
        assert old_rejection=='CONTINUOUS_TEACHER_REQUIRES_EXACT_CONSUMED_P10_CLOCK'
        proposal=copy.deepcopy(teacher);evidence=synchronize(proposal,metas[3],consumed)
        try:
            proposal,program,_,margin=module.checked_plan(proposal,samples[3],reference,metas[3]['previous_reference'],base)
            repaired=True
        except ValueError as error:
            repair_rejection=str(error);margin=None
            tb=error.__traceback__
            while tb:
                values=tb.tb_frame.f_locals
                if 'raw'in values and isinstance(values['raw'],np.ndarray)and values['raw'].shape==(40,10):
                    raw=values['raw']
                    span_diagnostic=dict(actual_span_m=float(np.linalg.norm(raw[-1,:3]-raw[0,:3])),threshold_m=.015+1e-12,
                        initial_velocity_m_s=evidence['estimated_velocity_m_s'],
                        original_Teacher_translation_speed_limit_m_s=.0075,
                        no_reference_installed=True,no_guard_override=True)
                tb=tb.tb_next
    assert not effects
    out.mkdir(mode=0o700)
    write(out/'PUBLIC_ACTUAL.json',dict(schema='V97_D9_TEACHER_EXTERNAL_CLOCK_CPU_REPLAY_ACTUAL',client_date_sgt='2026-12-01',
        replayed_executed_Teacher_program_max_abs_error=replay_error,replay_tolerance=1e-10,
        original_rejection_reproduced=old_rejection,
        candidate_original_full_H40_pass=repaired,candidate_rejection=repair_rejection,
        state_synchronization=evidence,original_margin=margin,span_diagnostic=span_diagnostic,
        native_requalification=False,new_model_calls=0,physics_ticks=0,optimizer_updates=0,
        first_D9_scientific_failure_not_rewritten=True,remaining_D9_and_F9_stay_paused=True,actual_native_interpreter_used=__import__("sys").executable,new_successor_science_not_allocated=True,
        source_SHA256=sha(Path(__file__)),synchronizer_SHA256=sha(Path(__file__).parent/'v98_teacher_external_prefix.py')))
    print('D9_CLOCK_REPLAY',old_rejection,'REPAIR_FULL_H40',repaired,'REJECTION',repair_rejection)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
