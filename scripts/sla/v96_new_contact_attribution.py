"""Audit the new G02 contact only, reusing the qualified old static FK helper."""
import argparse
import importlib.util
from pathlib import Path
import json
import numpy as np
from v94_r4_experience_prepare import read,ref,sha,write


def run(root):
    closed=read(root/'V96/ENTRY_02/STAGE_CLOSE_ACTUAL.json')
    assert closed['unknown_native_results']==0 and len(closed['results'])==3
    card=closed['results'][-1];assert card['id']=='V95X_F7B_DATA_11'and card['unsafe']
    prior=read(root/'V95/SE_CONTACT_ATTRIBUTION_01/ACTUAL.json')
    helper=Path(prior['source']['path']);assert sha(helper)==prior['source']['sha256']
    spec=importlib.util.spec_from_file_location('qualified_static_contact_reader',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    case=Path(card['result']['path']).parent
    record=module.audit(case,card['result']['sha256'])
    assert record['terminal_tick']==20759 and record['contact_geoms'][0]['body']=='x5_link6'
    native=case/'native-01';queries=sorted((native/'g7-queries').iterdir(),key=lambda p:int(p.name))
    last=queries[-1];meta=read(last/'INPUT_META.private.json');query=read(last/'QUERY_ACTUAL.private.json')
    with np.load(last/'INPUT.npz',allow_pickle=False)as f:
        measured_width=float(.044*f['state_eef10'][9]);previous=float(f['previous_width_m'])
    with np.load(last/'model-response/ACTION.npz',allow_pickle=False)as f:
        raw_width=.002+.040*f['physical_H40'][:,9]
    samples=[json.loads(x)for x in(native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines()]
    task=[x for x in samples if x['native_start_step']>=5703]
    last_atoms=[x for x in task if x['native_start_step']>=meta['native_step']]
    assert len(last_atoms)==query['confirmed_atoms']==2
    jaw=dict(last_real_query_tick=meta['native_step'],measured_aperture_at_query_mm=1000*measured_width,
             previous_actual_command_at_query_mm=1000*previous,
             last_raw_predicted_P10_width_mm=(1000*raw_width[:10]).tolist(),
             last_raw_predicted_suffix_min_width_mm=float(1000*raw_width[10:].min()),
             raw_predicted_suffix_not_consumed=True,
             last_actual_consumed_atoms=[dict(start=x['native_start_step'],end=x['native_end_step'],
                  installed_width_mm=float(44*x['installed_EEF10'][9]))for x in last_atoms],
             minimum_recorded_actual_task_command_width_mm=min(float(44*x['installed_EEF10'][9])for x in task),
             any_native_grasp_at_recorded_atoms=any(x['native_grasp']for x in task),
             unsupported_tail_ticks=record['unconfirmed_physics_ticks_after_last_full_atom'],
             no_illegal_or_partial_atom_as_Actor_label=True)
    out=root/'V96/NEW_G02_CONTACT_ATTRIBUTION_01';assert not out.exists();out.mkdir(mode=0o700)
    d=dict(schema='V96_NEW_G02_CONTACT_STATIC_AND_CAUSAL_CONSUMPTION_AUDIT',source=ref(Path(__file__)),
           reused_old_helper=ref(helper),case=record,jaw=jaw,
           old_G00_not_repeated_or_released=True,different_scene_same_contact_pair_not_matched_policy_causality=True,
           original_Teacher_feasibility_not_new_policy_safety_certificate=True,
           static_FK_not_dynamic_counterfactual_or_WBC_fault_proof=True,
           no_guard_or_world_restart_or_bottom_controller_change=True,
           new_model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(out/'ACTUAL.json',d)
    print(json.dumps(dict(contact_mm=record['contact_distance_mm'],normal_force_N=record['contact_normal_force_N'],
          actual_TCP_delta_mm=record['actual_TCP_delta_mm'],base_static_FK_mm=record['floating_base_static_FK_contribution_mm'],
          arm_static_FK_mm=record['six_arm_joints_static_FK_contribution_mm'],
          accepted_reference_delta_mm=record['accepted_reference_delta_over_saved_last_window_mm'],
          achieved_delta_mm=record['achieved_TCP_delta_over_saved_last_window_mm'],jaw=jaw)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
