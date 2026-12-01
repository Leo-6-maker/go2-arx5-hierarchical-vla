"""Fixed far-field D1: one declared H40, twenty real atoms, unchanged executor."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from v94_r4_experience_prepare import read,write,ref,sha
from v914_probe_math import bump,base6,features,forecast


def episode(adapter):
    from scripts.wm02.mobile_boundary_runner_v1 import install,consume
    from scripts.pi0291_arx5_data.native_dataset import pose10
    from scripts.pi0292.eval_contract import matrix10
    from scripts.sla.m38_native_link_v1 import compile_link
    from go2arx5_vla.world_model.multitask_teacher_episode_v6 import initialize,boundary,confirmed_context
    from go2arx5_vla.world_model import fusion_trajectory_adapter as geometry
    advance=adapter.advance_to
    def bounded_advance(target):
        if target>6203:raise ValueError('D1_ADDITIONAL_6203_TICK_ALLOCATION_BOUND')
        return advance(target)
    adapter.advance_to=bounded_advance
    initial,mount,reference,witness,unused=initialize(adapter)
    tick=initial['native_step'];assert tick==5703
    card=adapter.spec['v914_probe'];d=card['d_m'];assert d in(0.,.0025)
    # Evaluator-only noncontact admission. No object feature reaches predictor.
    distance=float(np.linalg.norm(np.asarray(initial['object_pose'])[:3,3]-initial['tcp'][:3,3]))
    if distance<.080 or initial['native_grasp']:raise ValueError('D1_FAR_UNGRASPED_80MM_REQUIRED')
    previous=confirmed_context(adapter,tick,initial['time_s'])
    state=pose10(np.asarray(adapter.spec['policy_from_world'])@initial['tcp'],float(np.mean(initial['finger_q']))/.044)
    B=np.repeat(state[None],40,axis=0);B[:,9]=(previous['width_m']-.002)/.040
    raw=B.copy();raw[:,:3]+=np.c_[np.zeros(40),np.zeros(40),d*bump()]@np.asarray(adapter.spec['policy_from_world'])[:3,:3].T
    assert np.array_equal(raw[:,3:],B[:,3:])
    n=np.zeros((1,40,32),np.float32);packet=adapter.output/'PROBE_ACTION.private.npz'
    with packet.open('xb')as f:np.savez(f,physical_H40=raw,normalized=n)
    prepared=dict(observation=SimpleNamespace(values_for=lambda _:dict(state_eef10=state)),
                  metadata=dict(native_step=tick,input={}),previous_reference=previous)
    program,evidence,speed=compile_link(adapter,prepared,initial,reference,dict(action=ref(packet)))
    # ref() has path/sha256, the actual original compile_link API uses these.
    program.validate_envelope()
    declared=matrix10(np.stack([program.preview(k)[0]for k in range(21)]))
    raw_report=geometry._geometry(raw,matrix10(state))
    limits=dict(maximum_translation_speed_m_s=.05,maximum_angular_speed_rad_s=.25,
        maximum_finger_speed_m_s=.04,maximum_discrete_translation_acceleration_m_s2=.25,
        maximum_discrete_angular_acceleration_rad_s2=1.)
    if any(raw_report[k]>v*(1+1e-10)for k,v in limits.items())or speed['original_execution_speed_exceeded']:
        raise ValueError('D1_ORIGINAL_RAW_OR_G7_REJECTED')
    widths=np.array([program.preview(k)[0][9]*.044 for k in range(21)])
    assert np.max(np.abs(widths-previous['width_m']))<=1e-12
    model_pin=card['models'];assert sha(Path(model_pin['path']))==model_pin['sha256']
    with np.load(model_pin['path'])as f:models={k:f[k].copy()for k in f.files}
    current=json.loads((adapter.output/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()[-1]);six=base6(current,tick)
    predictions={}
    for arm in ['P0','P6']:
        predictions[arm]={str(h):forecast(models,arm,h,features(initial['tcp'],float(np.mean(initial['finger_q'])),
            previous['width_m'],declared[h//50],np.zeros(6)if arm=='P0'else six))for h in [150,500]}
    write(adapter.output/'D1_PREINSTALL.private.json',dict(card=card,start_tick=tick,actual_TCP=initial['tcp'].tolist(),
        first_accepted_world_reference=reference.tolist(),reference_witness=witness,raw=ref(packet),
        raw_report=raw_report,speed=speed,compile=evidence,compiled_world=declared.tolist(),jaw_m=widths.tolist(),
        base6=six.tolist(),predictions=predictions,evaluator_only_target_distance_m=distance,
        no_model_call=True,no_Teacher_command=True,models_not_refit=True))
    adapter.mobile_contact_stage='approach';adapter.mobile_program=program;adapter.mobile_program_start_step=tick
    atoms=[];states={}
    for atom in range(20):
        action=program.preview(atom)
        if atom in(0,7,14):install(adapter,action,None)
        sample,_=consume(adapter,action,sequence=128+atom)
        reference,witness=boundary(adapter);adapter.reference_history[-1]['pose']=reference.copy()
        assert sample['native_step']==tick+25*(atom+1)
        atoms.append(dict(atom=atom,end_tick=sample['native_step'],boundary=witness))
        states[str(50*(atom+1))]=dict(native_step=sample['native_step'],TCP=sample['tcp'].tolist(),
            delta_TCP_world_m=(sample['tcp'][:3,3]-initial['tcp'][:3,3]).tolist())
        write(adapter.output/f'D1_CONSUMED_ATOM_{atom:02d}.private.json',dict(atoms=atoms,states=states))
    return dict(schema='V914_D1_REAL_NONCONTACT_RESPONSE',task_success=False,not_a_task_attempt=True,
        terminal_reason='FIXED_TWENTY_ATOM_PROBE_COMPLETE',terminal_native_step=adapter.observe()['step'],
        actual_SLA_queries=0,expert_queries=0,consumed_task_atoms=20,score={},
        probe=card,states=states,initial_TCP=initial['tcp'].tolist(),predictions=predictions,
        controller_selected_reference='UNKNOWN',cancel=adapter.cancel_reference())
