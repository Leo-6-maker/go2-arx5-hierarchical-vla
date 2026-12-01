"""Read-only jaw-stage support audit on sealed caches and closed native cards."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from v94_r4_experience_prepare import read,ref,write
from v97_f9_dataset_contract import pinned


def tracking(case):
    native=case/'native-01';boundaries={};samples=[]
    for line in (native/'COMMANDS.private.jsonl').open():
        a=json.loads(line)
        if a.get('phase')=='mobile-accepted-boundary-050':boundaries[a['native_step']]=a
    missing=Counter();rows=[];initial=None
    for line in(native/'MOBILE_SAMPLES.private.jsonl').open():
        a=json.loads(line);t=a['native_end_step']
        if t==5703:initial=a['actual_TCP']
        if t<=5703:continue
        if a['ticks']!=25 or not a['safety_valid']:missing['ORIGINAL_INCOMPLETE_OR_UNSAFE_ATOM']+=1;continue
        if t not in boundaries:missing['NO_ACCEPTED_REFERENCE_AT_SAME_TICK']+=1;continue
        b=boundaries[t];assert b['exact_receiver_knot']and abs(b['native_time_s']-t*.002)<1e-7
        T=np.asarray(a['actual_TCP']);O=np.asarray(a['object_pose']);P=np.asarray(b['accepted_pose7'])
        rows.append(dict(tick=t,error_m=(T[:3,3]-P[:3]).tolist(),
            TCP_object_origin_distance_m=float(np.linalg.norm(T[:3,3]-O[:3,3])),
            accepted_reference_object_origin_distance_m=float(np.linalg.norm(P[:3]-O[:3,3]))))
    e=np.array([x['error_m']for x in rows])
    return dict(points=len(rows),missing=dict(missing),initial_actual_TCP=initial,
        accepted_reference_position_RMS_mm=float(1000*np.sqrt(np.mean(np.sum(e*e,axis=1)))),
        accepted_reference_position_mean_error_mm=(1000*e.mean(axis=0)).tolist(),
        minimum_TCP_object_origin_distance_m=min(x['TCP_object_origin_distance_m']for x in rows),
        minimum_accepted_reference_object_origin_distance_m=min(x['accepted_reference_object_origin_distance_m']for x in rows),
        reference_is_ACK_receiver_not_observed_MRT_selected_policy=True,
        minimum_distance_is_not_a_new_grasp_or_safety_gate=True),rows


def native(case):
    result=read(case/'RESULT.private.json')
    assert read(case/'control/LEASE.json')['status']=='CLOSED'
    rows=[];emitted=[];measured=[];selections=[]
    folders=sorted((case/'native-01/g7-queries').iterdir())
    for folder in folders:
        q=read(folder/'QUERY_ACTUAL.private.json')
        p=folder/'model-response/ACTION.npz'
        with np.load(p)as f:jaw=.002+.040*f['physical_H40'][:,9]
        atoms=q['confirmed_intervals']
        emitted.extend(a['emitted_gripper_width_m']for a in atoms)
        measured.extend(a['measured_gripper_width_m']for a in atoms)
        rows.append(dict(query=int(folder.name),full_P10=q['full_P10'],confirmed_atoms=q['confirmed_atoms'],
            raw_P10_min_jaw_m=float(jaw[:10].min()),raw_H40_min_jaw_m=float(jaw.min()),
            raw_suffix_only_below38mm=bool(jaw[:10].min()>=.038 and jaw[10:].min()<.038)))
        s=folder/'V914_REFERENCE_SELECTION/SELECTION.private.json'
        if s.exists():
            a=read(s);chosen=a['selected']
            selections.append(dict(query=int(folder.name),arm=a['arm'],active=a['active'],d_m=a['selected_d_m'],
                original_pass=chosen['original_pass'],raw_pass=chosen['raw_pass'],
                jaw11=chosen['jaw11'],source_progress_preserved=chosen['source_progress_preserved'],
                gain_mm=a['candidates'][0]['score_mm']-chosen['score_mm']))
    first=case/'native-01/g7-queries/0000/INPUT.npz'
    with np.load(first)as f:initial=dict(state_eef10=f['state_eef10'].tolist(),
        accepted_reference_TCP=f['accepted_reference_TCP'].tolist())
    return dict(case=ref(case/'RESULT.private.json'),actual_ticks=result['actual_native_integrations'],
        query_denominator=len(rows),queries=rows,full_P10=sum(x['full_P10']for x in rows),
        confirmed_atoms=len(emitted),raw_P10_min_jaw_m=min(x['raw_P10_min_jaw_m']for x in rows),
        raw_H40_min_jaw_m=min(x['raw_H40_min_jaw_m']for x in rows),
        suffix_only_below38mm_queries=sum(x['raw_suffix_only_below38mm']for x in rows),
        emitted_min_jaw_m=min(emitted),measured_min_jaw_m=min(measured),
        emitted_measured_max_difference_m=float(np.max(np.abs(np.array(emitted)-np.array(measured)))),
        selectors=len(selections),selection_d_counts=dict(Counter(str(x['d_m'])for x in selections)),
        selected_original_compilation_pass=all(x['original_pass']for x in selections),
        selected_raw_stage_refusal_count=sum(not x['raw_pass']for x in selections),
        nonzero_additional_checks_all_pass=all(x['raw_pass']and x['jaw11']and x['source_progress_preserved']for x in selections if x['d_m']!=0),
        selections=selections,initial=initial,solver_selected_policy_ID_still_not_observed=True)


def run(root):
    out=root/'V914/TASK_JAW_STAGE_AUDIT_03';out.mkdir(mode=0o700)
    binding=read(root/'V912/PREPARED_01/CORE_BINDING.json')
    cases=[root/'V914/D0_03/V914_D0_00_B0']+[root/'V914/F1_ONLY_TECH02_RESOURCE_SHARED50_01'/n
        for n in ['V914_F1_TECH02_C6','V914_F1_TECH02_C0']]
    assert all((c/'RESULT.private.json').exists()and read(c/'control/LEASE.json')['status']=='CLOSED'for c in cases)
    write(out/'PRESPEC.json',dict(source=ref(Path(__file__)),binding=ref(root/'V912/PREPARED_01/CORE_BINDING.json'),
        cases=[ref(c/'RESULT.private.json')for c in cases],old_population='ALL_ORIGINAL136_CACHE_ROWS; G02_HAS_NO_EXECUTED_TEACHER_LABEL',
        label_mask='UNCHANGED_COMMON_FIT_MASK_INTERSECT_FIRST10',jaw_below38mm_is_descriptive_not_new_gate=True,
        no_fit_no_neural_calls_no_optimizer_no_World_no_physics=True,
        data_roles_unchanged=True,posthoc_diagnostic_not_prespecified_task_primary=True))
    roster=read(pinned(binding['evaluation_roster']))['rows'];metadata=read(pinned(binding['rows']))
    with np.load(pinned(binding['dataset']))as f:data={k:f[k].copy()for k in f.files}
    with np.load(pinned(binding['evaluation_cache']))as f:cache={k:f[k].copy()for k in f.files}
    inventory=Counter((row['origin'],row['phase'],bool(data['original_head_train'][i]))for i,row in enumerate(metadata))
    groups=defaultdict(list);missing=[];label_meta_difference=0.;unmasked_padding_difference=0.
    for i,row in enumerate(roster):
        index=row['dataset_row']
        if index is None:missing.append(dict(id=row['id'],reason='NO_EXECUTED_TEACHER_LABEL'));continue
        # dataset_row is the sealed array offset. local_row/original_row retain
        # their original source namespace and need not equal that offset.
        assert metadata[index]['phase']==row['phase']and metadata[index]['family']==row['family']
        target=data['target_width'][index,:10];mask=data['common_fit_mask'][index,:10]
        if 'teacher_width_m'in metadata[index]:
            difference=np.abs(data['target_width'][index]-metadata[index]['teacher_width_m'])
            full_mask=data['common_fit_mask'][index]
            if full_mask.any():label_meta_difference=max(label_meta_difference,float(difference[full_mask].max()))
            if (~full_mask).any():unmasked_padding_difference=max(unmasked_padding_difference,float(difference[~full_mask].max()))
        predicted=.002+.040*cache['base'][i,:10,9]
        if not mask.any():missing.append(dict(id=row['id'],reason='NO_COMMON_MASK_PREFIX'));continue
        groups[row['scope'],row['phase']].append(dict(id=row['id'],points=int(mask.sum()),
            error=(predicted[mask]-target[mask]).tolist(),target_min=float(target[mask].min()),
            predicted_min=float(predicted[mask].min()),context_status=row.get('context_status')))
    assert label_meta_difference<1e-8
    summaries=[]
    for(scope,phase),rows in groups.items():
        error=np.concatenate([r['error']for r in rows])
        summaries.append(dict(scope=scope,phase=phase,rows=len(rows),masked_prefix_points=len(error),
            baseline_jaw_MAE_mm=float(1000*np.abs(error).mean()),
            target_below38mm_rows=sum(x['target_min']<.038 for x in rows),
            baseline_below38mm_rows=sum(x['predicted_min']<.038 for x in rows),
            UNKNOWN_context_rows=sum(x['context_status']=='UNKNOWN'for x in rows)))
    actual=[native(c)for c in cases];track_rows=[]
    for case,result in zip(cases,actual):
        summary,records=tracking(case);result['tracking']=summary;track_rows.append(records)
    teacher=root/'V914/D0_03/V914_D0_00_TEACHER'
    teacher_summary,teacher_rows=tracking(teacher)
    teacher_summary.update(result=ref(teacher/'RESULT.private.json'),role='TEACHER_NOT_AUTONOMOUS')
    common=set.intersection(*[set(x['tick']for x in rows)for rows in track_rows])
    common_tracking=[]
    for case,rows in zip(cases,track_rows):
        e=np.array([x['error_m']for x in rows if x['tick']in common])
        common_tracking.append(dict(case=case.name,points=len(e),
            accepted_reference_position_RMS_mm=float(1000*np.sqrt(np.mean(np.sum(e*e,axis=1)))),
            mean_error_mm=(1000*e.mean(axis=0)).tolist()))
    write(out/'TRACKING_ROWS.private.json',dict(cases=track_rows,Teacher=teacher_rows))
    from scipy.spatial.transform import Rotation
    initial=[]
    for arm in [1,2]:
        a=actual[0]['initial'];b=actual[arm]['initial'];A=np.array(a['accepted_reference_TCP']);B=np.array(b['accepted_reference_TCP'])
        initial.append(dict(comparator=['HISTORICAL_B0',cases[arm].name],
            observed_policy_state_xyz_difference_m=float(np.linalg.norm(np.array(a['state_eef10'][:3])-b['state_eef10'][:3])),
            accepted_reference_xyz_difference_m=float(np.linalg.norm(A[:3,3]-B[:3,3])),
            accepted_reference_rotation_difference_deg=float(np.rad2deg(Rotation.from_matrix(A[:3,:3]@B[:3,:3].T).magnitude()))))
    write(out/'ACTUAL.json',dict(source=ref(Path(__file__)),prespec=ref(out/'PRESPEC.json'),
        inventory=[dict(origin=k[0],phase=k[1],head_train=k[2],rows=v)for k,v in sorted(inventory.items())],
        cached_summaries=summaries,missing=missing,label_metadata_max_difference_m=label_meta_difference,
        inactive_padding_not_scored_max_difference_m=unmasked_padding_difference,
        original_masks_labels_and_arrays_unchanged=True,
        raw_working_action_jaw_codec='2mm+40mm*fraction',
        compiled_wire_jaw_codec='44mm*mechanical_fraction',absolute_Teacher_labels_in_m=True,
        native=actual,Teacher_tracking=teacher_summary,common_clock_prefix_tracking=common_tracking,
        common_clock_prefix_does_not_match_diverging_states_or_prove_causal_effect=True,
        initial_comparisons=initial,no_exact_initial_match_claim=True,
        native_episodes_not_independent_release_population=True,
        cached_stage_support_not_actual_native_stage_reach=True,
        new_neural_calls=0,new_optimizer_updates=0,new_Worlds=0,new_physics_ticks=0))
    print('CLOSED_TASK_JAW_STAGE_AUDIT_COMPLETE',summaries,[(x['query_denominator'],x['suffix_only_below38mm_queries'],x['emitted_min_jaw_m'])for x in actual],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
