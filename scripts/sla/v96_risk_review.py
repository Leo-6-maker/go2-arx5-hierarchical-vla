"""Review pinned Teacher feasibility and whole-arm geometry without a new World."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from go2arx5_vla.world_model.native_replay import forbid_integration
from v94_r4_experience_prepare import read,ref,sha,write
from v94_r4_experience_entry_repair import historical_ref


def run(root):
    roster=read(root/'V96/ROSTER.json');_,_,template=historical_ref()
    inventory=read(root/'V93/D0_INVENTORY_02/ACTUAL.json')
    by_case={r['original_case']:r for r in inventory['rows']}
    rows=[];seen=set()
    for card in roster['cards']:
        sp=Path(card['source_teacher_spec']['path']);case=sp.parent
        if str(case)in seen:continue
        seen.add(str(case));cached=by_case[str(case)]
        assert sha(sp)==card['source_teacher_spec']['sha256']==cached['case_spec_SHA256']
        rp=case/'RESULT.private.json';assert sha(rp)==cached['case_result_SHA256']
        spec=read(sp);result=read(rp);detail=result.get('detail')or{}
        assert spec['collection_split']=='TRAIN'and spec['mobile_condition']['mode']=='M_FREE'
        assert not result['unsafe']and not result['technical_failure']and result['shutdown_clean']and detail['task_success']
        assert not result['physics_stops']and not result['mobile_safety_stop']
        assert spec['physics_dt_s']==template['physics_dt_s']==.002
        custody={}
        for key in ['controller_binary','native_binary']:
            p=Path(spec[key]);expected=template['frozen_files'][template[key]]
            assert sha(p)==expected
            custody[key]=dict(Teacher_path=str(p),current_path=template[key],same_bytes_SHA256=expected)
        model_path=Path(spec['model_path']);assert sha(model_path)==card['source_scene']['sha256']
        model=mujoco.MjModel.from_binary_path(str(model_path));data=mujoco.MjData(model)
        assert model.body(int(model.geom_bodyid[73])).name=='x5_link6'
        physics=case/'native-01/physics.jsonl';count=0;minimum=float('inf');minimum_tick=None;forbidden=0
        with forbid_integration(mujoco)as effects:
            with physics.open()as stream:
                for line in stream:
                    sample=json.loads(line)
                    if sample.get('kind')!='sample':continue
                    assert not sample['illegal_contact']and not sample['contact_stop']
                    data.qpos[:]=np.asarray(sample['qpos']);mujoco.mj_fwdPosition(model,data)
                    distance=float(mujoco.mj_geomDistance(model,data,73,79,.25,None))
                    if distance<minimum:minimum=distance;minimum_tick=sample['step']
                    count+=1
                    forbidden+=sum(set((c['geom1'],c['geom2']))=={73,79}and c['dist']<0 for c in sample['contacts'])
        assert not effects and count>0 and forbidden==0
        rows.append(dict(scene=card['scene_name'],scene_SHA256=card['source_scene']['sha256'],Teacher_spec=ref(sp),Teacher_result=ref(rp),
            native_ticks=result['actual_native_integrations'],task_and_required_motion_success=result['metrics']['task_and_required_motion_success'],
            actual_unsafe=False,whole_arm_contact_guard_stops=0,actual_recorded_link6_blue_penetrations=forbidden,
            recorded_geometry_samples=count,static_post_state_min_link6_blue_clearance_mm=minimum*1000,minimum_tick=minimum_tick,
            physics=ref(physics),custody=custody,static_sampled_geometry_not_continuous_collision_proof=True,
            source_same_contract=True,new_policy_future_safety_not_claimed=True))
    assert len(rows)==5 and all(x['task_and_required_motion_success']for x in rows)
    assert {x['scene']for x in rows}>={'CHV1-TRAIN-F1-G02','CHV1-TRAIN-F1-G03','CHV1-TRAIN-F2-G02'}
    # This supports fixed-interface admission and staged native qualification;
    # it neither predicts the new policy trajectory nor clears G00 quarantine.
    value=dict(status='V96_PINNED_TEACHER_AND_FROZEN_NATIVE_RISK_REVIEW_PASS_LIMITED_EVIDENCE',
        original_Teacher_feasibility_and_frozen_entry_review_pass=True,G00_quarantine_not_cleared=True,
        scenes=rows,prior_two_G00_STOPs_preserved=True,selected_controller_policy_ID_still_not_exported=True,
        all_original_current_contact_guards_still_required=True,
        first_three_new_native_safe_nonzero_qualifications_still_required=True,
        all_new_forbidden_contact_STOP_unknown_pauses_all_remaining=True,
        network_calls=0,optimizer_updates=0,physics_ticks=0,source=ref(Path(__file__)))
    write(root/'V96/ENTRY_01/RISK_REVIEW_ACTUAL.json',value)
    print(json.dumps(dict(scenes=5,rows=[dict(scene=x['scene'],Teacher_success=x['task_and_required_motion_success'],
                    sampled_min_clearance_mm=x['static_post_state_min_link6_blue_clearance_mm'])for x in rows],new_physics=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
