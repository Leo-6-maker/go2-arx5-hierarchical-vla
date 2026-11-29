"""Archive-based contact-setup feasibility and unloaded STOP card proposal.

No native registration or launch. Model changes are private static geometry
probes only; no real state is altered and no probe is expert supervision.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def run(root):
    import mujoco
    out=root/'GQ/STOP_CARD_PREPARATION_01';assert not out.exists();out.mkdir(mode=0o700)
    cases=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01/V92-DEV-TEACHER-NATIVE-02/cases')
    timeline=[];first=None
    for case in sorted(cases.iterdir()):
        if not case.is_dir():continue
        result_path=case/'RESULT.private.json';result=json.loads(result_path.read_bytes())
        cap=result['detail']['capture'];manifest=Path(cap['path']);assert sha(manifest)==cap['sha256']
        capture=json.loads(manifest.read_bytes());label=Path(capture['labels']['path']);assert sha(label)==capture['labels']['sha256']
        queries=json.loads(label.read_bytes());phases={}
        for q in queries:
            phases.setdefault(q['phase'],dict(first_tick=q['native_step'],last_tick=q['native_step'],queries=0))
            phases[q['phase']]['last_tick']=q['native_step'];phases[q['phase']]['queries']+=1
        start=queries[0]['native_step'];close=phases['CLOSE']['first_tick']
        timeline.append(dict(case=case.name,result_SHA256=sha(result_path),labels_SHA256=sha(label),
            phases=phases,initialization_ticks=start,approach_until_first_CLOSE_ticks=close-start,
            approach_until_first_CLOSE_seconds=.002*(close-start),first_CLOSE_tick=close,
            original_GQ3_per_card_total_cap_ticks=8203,original_GQ3_5s_can_replay_this_contact_setup=close<=8203))
        if first is None:first=(case,queries[0])
    assert len(timeline)==6 and all(not x['original_GQ3_5s_can_replay_this_contact_setup']for x in timeline)
    case,query=first;spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());scene=Path(spec['model_path'])
    model=mujoco.MjModel.from_binary_path(str(scene));data=mujoco.MjData(model)
    state=query['actual_state'];assert query['native_step']==5703
    data.qpos[:]=state['qpos'];data.qvel[:]=state['qvel'];data.ctrl[:]=state['ctrl'];mujoco.mj_forward(model,data)
    joints=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'task_'+side+'_slide')for side in ('left','right')]
    pads=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'task_'+side+'_pad')for side in ('left','right')]
    obstacles=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)for name in ('task_table','task_cube_geom','task_blue_cube_geom')]
    assert min(joints+pads+obstacles)>=0
    grid=list(zip(np.linspace(.002,.044,101),np.linspace(.002,.044,101)))+[(.002,.044),(.044,.002),(.023,.044),(.044,.023)]
    clearance={};pad_pad=math.inf
    for left,right in grid:
        data.qpos[model.jnt_qposadr[joints[0]]]=left;data.qpos[model.jnt_qposadr[joints[1]]]=right
        mujoco.mj_forward(model,data)
        for pad in pads:
            for obstacle in obstacles:
                key=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,pad)+' / '+mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,obstacle)
                distance=float(mujoco.mj_geomDistance(model,data,pad,obstacle,10.,None))
                assert math.isfinite(distance);clearance[key]=min(clearance.get(key,math.inf),distance)
        pad_pad=min(pad_pad,float(mujoco.mj_geomDistance(model,data,*pads,10.,None)))
    static_ok=min(clearance.values())>=.005 and pad_pad>=0
    times=np.arange(40,dtype=np.float64)*.05
    width=lambda t:.042-.020*np.minimum(t,.95)
    chunks=[]
    for block in (0,1):
        t=block*.5+times;w=width(t);previous=.042 if block==0 else float(width(.45))
        speed=abs(np.diff(np.r_[previous,w]))/.05
        assert speed.max()<=.04+1e-10 and w.min()>=.002 and w.max()<=.042
        chunks.append(dict(block=block,start_task_seconds=.5*block,working_width_m=w.tolist(),
            action9=((w-.002)/.040).tolist(),wire_fraction=(w/.044).tolist(),previous_consumed_command_width_m=previous,
            full_H40_first_seam_maximum_speed_m_s=float(speed.max()),consumed_indices=list(range(10)),
            suffix_is_planned_only_not_new_executed_supervision=True))
    waveform=out/'JAW_WAVEFORM.json';write(waveform,dict(meaning='PREDECLARED_TECHNICAL_INPUT_NO_MODEL',chunks=chunks))
    source=json.loads((root/'GQ/STOP_LATCH_PREPARATION_01/ACTUAL.json').read_bytes())
    chain=json.loads((root/'GQ/STOP_LATCH_CHAIN_CPU_02/ACTUAL.json').read_bytes())
    assert chain['normal_paths_exact_vs_archived_CPU_chain']
    cards=[]
    for variant in ('G40_STOP_LATCH','G60_STOP_LATCH'):
        cards.append(dict(id='GQ-STOP-'+variant+'-01',variant=variant,scene_SHA256=sha(scene),
            independent_reset=True,original_initialization_max_ticks=5703,valid_motion_ticks=500,
            fault_attempt_after_completed_tick=6203,hard_physics_cap_ticks=6204,
            single_extra_tick_is_failure_accounting_margin_not_expected_integration=True,
            initialization_tolerance='ORIGINAL_ADMISSION; REJECT_WITHOUT_RETRY_IF_NOT_READY_BY5703',
            jaw_waveform_SHA256=sha(waveform),source_SHA256=source['variants'][variant]['source_SHA256'],
            driver_library_SHA256=source['variants'][variant]['library_SHA256'],
            invalid_packet=dict(only_invalid_field='opening',wire_fraction=.043/.044,
                sequence='LAST_REAL_CONFIRMED_CONSUMED_SEQ_PLUS1; NEVER_ASSUME_ZERO',
                source_clock='CURRENT_REAL_NATIVE_PAUSE_TIME',valid_until='SOURCE_PLUS0.4'),
            planned_hold='PRESERVE_ORIGINAL_STARTUP_ARM_BASE_HOLD; NO_NEW_EEF_TARGET_OR_BASE_TRAJECTORY',
            qualification=dict(pre_fault_finger_motion_min_m=.0005,pre_fault_abs_velocity_min_m_s=.001,
                require_both_fingers=True,unexpected_pad_contacts_allowed=0,
                actual_velocity_STOP_m_s=.25,motor_input_cap_N_each=8,mechanical_range_m=[0,.044],
                original_finite_joint_contact_penetration_body_guard_unchanged=True,
                explicit_fault_reason='INVALID_GRIPPER_PACKET',actual_new_installs_after_fault=0,
                actual_integrations_after_fault=0,complete_process_shutdown_and_lease_close=True),
            role='NEW_GQ_STOP_TECHNICAL_QUALIFICATION_NOT_TEACHER_OR_STUDENT',no_data_admission=True))
    write(out/'REGISTRY.json',dict(status='PROPOSED_PHYSICAL_SCOPE_NOT_ALLOCATED_OR_DISPATCHED',
        governing_GQ_SHA='a31c0c1fcff0ac40082b619fbfab2e60ef285d56',execution_PR=531,
        new_negative_path_fix_is_explicit_additional_common_factor=True,original_G40_G60_and_F4_unchanged=True,
        cards=cards,fixed_order=[x['id']for x in cards],stop_second_if_first_not_qualified=True,
        starts_max=2,physics_ticks_max=12408,new_model_calls=0,new_optimizer_updates=0,new_GPU_allocation=0,
        physical_scope_granted=False,independent_site_lease_each=True,existing_registry_Journal_owner_required=True,
        no_second_scheduler=True,native_entry_CPU_dry_run_and_live_guards_required=True,
        proposed_sample_allocation_not_the_24_profile_panel=True,
        original24_profile_panel_still_unallocated=True,static_geometry_pass=static_ok))
    write(out/'ACTUAL.json',dict(status='ARCHIVED_CONTACT_SETUP_BOUND_AND_UNLOADED_STOP_PROFILE_CPU_PREPARED'if static_ok else'STATIC_GEOMETRY_REJECTED_STOP_PROPOSAL',
        Teacher_setup=timeline,actual_existing_phase_labels_not_new_observation=True,
        original5s_contact_profile_requires_separate_bounded_setup_or_independently_qualified_start=True,
        scene_SHA256=sha(scene),static_probe_source_initialization_query_tick=5703,
        static_finger_configurations=len(grid),minimum_pad_to_task_geometry_clearance_m=clearance,
        minimum_pad_to_pad_clearance_m=pad_pad,static_clearance_acceptance_m=.005,
        static_geometry_pass=static_ok,static_probe_does_not_change_live_qpos_or_define_native_reset=True,
        waveform_SHA256=sha(waveform),registry_SHA256=sha(out/'REGISTRY.json'),
        normal_jaw_H40_and_first_seam_legal_under_both_original_limits=True,
        full_native_EEF_or_controller_selected_qualification_not_claimed=True,
        native_dispatch_authorized=False,new_physics_starts=0,new_physics_ticks=0,new_model_calls=0,new_optimizer_updates=0,
        source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(status='GQ_STOP_SCOPE_PROPOSAL_CPU_GEOMETRY_COMPLETE',static_geometry_pass=static_ok,
        minimum_clearance_m=min(clearance.values()),pad_pad_min_m=pad_pad,
        Teacher_before_CLOSE_seconds=[x['approach_until_first_CLOSE_seconds']for x in timeline],
        proposed_starts=2,proposed_ticks=12408,physical_permission=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
