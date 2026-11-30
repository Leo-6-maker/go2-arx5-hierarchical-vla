"""Independent archived-contact/FK audit; no controller, model or physics updates."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from go2arx5_vla.world_model.native_replay import forbid_integration
from v94_r4_experience_prepare import read, ref, sha, write


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def audit(case, expected):
    rp = case/'RESULT.private.json'; assert sha(rp) == expected
    result = read(rp); spec = read(case/'EXECUTION_SPEC.json'); native = case/'native-01'
    assert result['unsafe'] and result['shutdown_clean'] and not result['technical_failure']
    assert read(case/'control/LEASE.json')['status'] == 'CLOSED'
    assert result['trace_audit']['integrations_after_first_STOP'] == 0
    assert result['trace_audit']['writer']['dropped'] == 0
    terminal = result['actual_native_integrations']; path = native/'physics.jsonl'
    samples = []; stops = []; recorded_after_stop = []
    for row in rows(path):
        if row['kind'] == 'sample':
            if row['step'] >= terminal-1100: samples.append(row)
            if row['step'] > terminal: recorded_after_stop.append(row['step'])
        elif row['kind'] == 'stop': stops.append(row)
    assert stops == [dict(kind='stop', reason='ILLEGAL_CONTACT', steps=terminal)]
    assert not recorded_after_stop and samples[-1]['step'] == terminal
    hit = samples[-1]; assert hit['illegal_contact'] and not samples[-2]['illegal_contact']
    contact, = [c for c in hit['contacts'] if {c['geom1'],c['geom2']} == {73,79}]
    model_path = Path(spec['model_path']); assert sha(model_path) == spec['frozen_files'][spec['model_path']]
    model = mujoco.MjModel.from_binary_path(str(model_path)); data = mujoco.MjData(model)
    geom_names = [dict(id=i, geom=model.geom(i).name, body=model.body(int(model.geom_bodyid[i])).name) for i in [73,79]]
    assert geom_names[0]['body'] == 'x5_link6'
    tcp = model.site('x5_ee').id
    base_joint = model.joint(int(model.body('base_link').jntadr[0]))
    assert int(base_joint.type[0]) == mujoco.mjtJoint.mjJNT_FREE
    start = int(base_joint.qposadr[0]); base = slice(start,start+7)
    arm = [int(model.jnt_qposadr[model.joint('x5_joint%d'%i).id]) for i in range(1,7)]
    q1 = np.asarray(hit['qpos']); before = max((s for s in samples if s['step'] <= terminal-500),key=lambda s:s['step'])
    q0 = np.asarray(before['qpos'])

    def fk(q):
        data.qpos[:] = q; mujoco.mj_fwdPosition(model,data)
        return dict(TCP=data.site_xpos[tcp].copy(),
                    link6_geom_center=data.geom_xpos[73].copy(),
                    link6_blue_clearance_m=float(mujoco.mj_geomDistance(model,data,73,79,.25,None)))

    with forbid_integration(mujoco) as attempts:
        actual, earlier = fk(q1), fk(q0)
        assert np.max(abs(actual['TCP']-hit['tcp_xyz'])) < 1e-8
        assert np.max(abs(earlier['TCP']-before['tcp_xyz'])) < 1e-8
        # Factor attribution is static FK, not a dynamically feasible intervention.
        only_base=q0.copy(); only_base[base]=q1[base]
        only_arm=q0.copy(); only_arm[arm]=q1[arm]
        both=only_base.copy(); both[arm]=q1[arm]
        fb,fa,fba=[fk(q) for q in [only_base,only_arm,both]]
        base_delta=.5*((fb['TCP']-earlier['TCP'])+(fba['TCP']-fa['TCP']))
        arm_delta=.5*((fa['TCP']-earlier['TCP'])+(fba['TCP']-fb['TCP']))
        assert np.max(abs(actual['TCP']-fba['TCP']))<1e-8
        assert np.max(abs(base_delta+arm_delta-(actual['TCP']-earlier['TCP'])))<1e-8
        restored={}
        for label,indices in [('restore_earlier_base_only',base),('restore_earlier_arm_only',arm)]:
            q=q1.copy();q[indices]=q0[indices];restored[label]=fk(q)['link6_blue_clearance_m']*1000
    assert not attempts
    actual_atoms={s['native_end_step']:s for s in rows(native/'MOBILE_SAMPLES.private.jsonl')}
    tracking=[]
    for query in sorted((native/'g7-queries').iterdir(),key=lambda p:int(p.name)):
        q=read(query/'QUERY_ACTUAL.private.json')
        for c in q['confirmed_intervals']:
            step=c['native_end_step']
            if step<terminal-1000:continue
            atom=actual_atoms[step];accepted=c['accepted_boundary']
            assert accepted['native_step']==step and accepted['exact_receiver_knot']
            assert accepted['accepted_wire_sha256']==atom['installed_reference_sha256']
            p=np.asarray(accepted['accepted_pose7'][:3]);t=np.asarray(atom['actual_TCP'])[:3,3]
            tracking.append(dict(tick=step,accepted_reference_xyz_m=p.tolist(),actual_TCP_xyz_m=t.tolist(),
                                 TCP_minus_accepted_mm=((t-p)*1000).tolist(),
                                 base_world_z_m=atom['qpos'][2],actual_previous_command_width_m=c['emitted_gripper_width_m'],
                                 exact_solver_target_identity=accepted['solver_target_identity'],
                                 controller_selected_reference=accepted['controller_selected_reference']))
    assert tracking and tracking[-1]['tick']<terminal
    first,last=tracking[0],tracking[-1]
    return dict(case=case.name,result=ref(rp),scene=ref(model_path),physics=ref(path),
                terminal_tick=terminal,recorded_integrations_after_STOP=0,unconfirmed_physics_ticks_after_last_full_atom=terminal-last['tick'],
                contact_geoms=geom_names,contact_distance_mm=1000*contact['dist'],contact_normal_force_N=contact['force'][0],
                contact_evaluation_time_s=hit['contact_time_s'],logged_post_step_time_s=hit['sim_time_s'],
                contact_and_logged_post_state_one_tick_offset_not_hidden=True,
                geometry_anchor_tick=before['step'],geometry_interval_s=.002*(terminal-before['step']),
                actual_TCP_delta_mm=((actual['TCP']-earlier['TCP'])*1000).tolist(),
                floating_base_static_FK_contribution_mm=(base_delta*1000).tolist(),
                six_arm_joints_static_FK_contribution_mm=(arm_delta*1000).tolist(),
                other_joints_FK_residual_mm=((actual['TCP']-fba['TCP'])*1000).tolist(),
                actual_base_z_delta_mm=1000*(q1[2]-q0[2]),
                geometric_link6_blue_clearance_mm=dict(earlier=1000*earlier['link6_blue_clearance_m'],
                    actual_post_contact=1000*actual['link6_blue_clearance_m'],**restored),
                last_confirmed_atom=last,
                accepted_reference_delta_over_saved_last_window_mm=(1000*(np.array(last['accepted_reference_xyz_m'])-first['accepted_reference_xyz_m'])).tolist(),
                achieved_TCP_delta_over_saved_last_window_mm=(1000*(np.array(last['actual_TCP_xyz_m'])-first['actual_TCP_xyz_m'])).tolist(),
                last_window_start_tick=first['tick'],last_window_end_tick=last['tick'],tracking=tracking,
                geometry_is_static_not_real_counterfactual_or_proof_of_unique_dynamic_cause=True,
                exact_controller_selected_policy_identity_still_not_exported=True)


def run(root):
    stage=root/'V95/SE_QUALIFICATION_01';closed=read(stage/'STAGE_CLOSE_ACTUAL.json')
    r4=read(root/'V95/R4_R1_SETTLEMENT_ACTUAL.json')
    se=closed['results'][1]; old=r4['cards'][2]
    assert se['unsafe'] and old['outcome']=='FAILURE_PHYSICAL_ILLEGAL_CONTACT'
    records=[audit(Path(x['result']['path']).parent,x['result']['sha256'])for x in [se,old]]
    assert records[0]['scene']['sha256']==records[1]['scene']['sha256']
    out=root/'V95/SE_CONTACT_ATTRIBUTION_01';assert not out.exists();out.mkdir(mode=0o700)
    value=dict(status='TWO_EXISTING_F2_CONTACT_STOPS_INDEPENDENTLY_REPLAYED_ZERO_NEW_PHYSICS',cases=records,
               same_scene_different_behavior_and_noise_not_a_matched_policy_comparison=True,
               first_two_SE_qualification_not_passed_remaining10_still_blocked=True,
               no_guard_or_reference_repair_or_new_physical_successor_authorized=True,
               new_model_calls=0,new_optimizer_updates=0,new_native_integrations=0,source=ref(Path(__file__)))
    write(out/'ACTUAL.json',value)
    print(json.dumps([dict(case=x['case'],tick=x['terminal_tick'],contact_mm=x['contact_distance_mm'],
                          last_reference_error_mm=x['last_confirmed_atom']['TCP_minus_accepted_mm'],
                          tcp_z_delta_mm=x['actual_TCP_delta_mm'][2],base_FK_z_mm=x['floating_base_static_FK_contribution_mm'][2],
                          arm_FK_z_mm=x['six_arm_joints_static_FK_contribution_mm'][2],clearance_mm=x['geometric_link6_blue_clearance_mm'])for x in records]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
