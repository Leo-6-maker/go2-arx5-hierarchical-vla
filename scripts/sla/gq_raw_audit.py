"""Reanalyze sealed outputs only; keep original G40 results unchanged."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

SPEEDS=(.04,.05,.06,.08,.12,.17)


def run(root,output):
    assert not output.exists()
    actors=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']
    context=json.loads((root/'F3_DIAG24_CONTEXT_R2/CONTEXT.private.json').read_bytes())['rows']
    models=[('SLA250',root/'F3_DIAG_STEP0250_01'),('R4',root/'F3_DIAG_R4_01')]
    for arm in('CONTROL','TREATMENT'):
        matches=[p for p in root.glob(f'F4_{arm}_DIAG_STEP0250_*')if(p/'ACTUAL.json').exists()]
        assert len(matches)<=1
        if matches:models.append(('F4_'+arm,matches[0]))
    reports={};label_cache={}
    for name,folder in models:
        source=folder/'ACTUAL.json';saved=json.loads(source.read_bytes());rows=[]
        assert len(saved['rows'])==24
        for a,c,row in zip(actors,context,saved['rows'],strict=True):
            assert a['id']==row['id']and a['sha256']==row['packet_sha256']
            p=folder/(a['id']+'.npz');assert sha(p)==row['output_sha256']
            with np.load(p,allow_pickle=False)as f:action=f['physical_H40']
            width=.002+.040*action[:,9];previous=a['previous_reference']['width_m']
            speed=abs(np.diff(np.r_[previous,width]))/.05
            assert abs(float(speed.max())-row['metrics']['jaw']['maximum_speed_m_s'])<1e-12
            label=Path(c['label_source']['path'])
            if str(label)not in label_cache:
                assert sha(label)==c['label_source']['sha256'];label_cache[str(label)]=json.loads(label.read_bytes())
            q=label_cache[str(label)][c['anchor']]
            consumed=np.asarray(q['consumed_mask'],bool)
            indices=np.flatnonzero(consumed)
            assert len(indices)>0 and np.array_equal(indices,np.arange(len(indices)))
            assert q['actual_elapsed_prefix_ticks']==sum(x['confirmed_ticks']for x in q['intervals'])
            assert all(x['confirmed_ticks']==25 for x in q['intervals'])
            assert len(indices)==len(q['intervals'])
            count=len(indices);assert count<=10
            # speed[k] joins width[k-1] -> width[k]; index0 is the
            # preceding real command -> first request. The 9->10 edge is
            # NOT inside the10 consumed gripper requests.
            ranges=dict(first_seam=[0],consumed_internal=list(range(1,count)),
                next_unconsumed_join=[count]if count<40 else[],suffix_internal=list(range(count+1,40)))
            regions={k:dict(speed_indices=v,maximum_m_s=float(speed[v].max())if v else None,
                G40_exceedances=[i for i in v if speed[i]>.04+1e-10])for k,v in ranges.items()}
            assert sorted(sum(ranges.values(),[]))==list(range(40))
            envelope=row['metrics']['original_envelope'];counter={}
            for threshold in SPEEDS:
                nonjaw=True;finger=True
                for path in envelope['paths'].values():
                    for channel,m in path['channels'].items():
                        limit=threshold if channel=='finger_velocity'else m['threshold']
                        passed=m['peak_value']<=limit*(1+1e-10)
                        if channel=='finger_velocity':finger &= passed
                        else:nonjaw &= passed
                grip=not bool((speed>threshold+1e-10).any())
                counter[str(int(round(1000*threshold)))]=dict(nonjaw_unchanged_pass=bool(nonjaw),
                    full_envelope_pass=bool(nonjaw and finger),G7_pass=grip,joint_pass=bool(nonjaw and finger and grip))
            old=counter['40']
            assert old['full_envelope_pass']==envelope['original_full_H40_pass']
            assert old['G7_pass']==(not row['metrics']['jaw']['original_execution_speed_exceeded'])
            with np.load(root/'F3_DIAG24_PACKETS'/a['file'],allow_pickle=False)as f:measured=float(f['state_eef10'][9]*.044)
            rows.append(dict(id=a['id'],group=row['group'],actual_noise_SHA256=row['actual_noise_sha256'],
                regions=regions,consumed_indices_from_original_label=indices.tolist(),
                original_query_ticks=q['native_step'],actual_confirmed_prefix_ticks=q['actual_elapsed_prefix_ticks'],
                model_output_was_not_physically_executed=True,
                previous_consumed_external_width_m=previous,actual_measured_mean_slide_m=measured,
                actual_per_finger_slide_m=q['actual_state'].get('finger_q'),internal_slewed_reference_m=None,
                external_first_gap_m=float(width[0]-previous),measured_first_gap_m=float(width[0]-measured),
                first_P10_last_H40_width_m=width[[0,9,39]].tolist(),
                original_P10_TCP_displacement_mm=row['metrics']['p10_displacement_world_mm'],
                counterfactual=counter))
        counts={str(int(round(s*1000))):dict(all=sum(x['counterfactual'][str(int(round(s*1000)))]['joint_pass']for x in rows),
            close=sum(x['counterfactual'][str(int(round(s*1000)))]['joint_pass']for x in rows if x['group']=='CLOSE'))for s in SPEEDS}
        reports[name]=dict(source_ACTUAL_SHA256=sha(source),source_outputs_all_SHA_verified=True,
            original40_per_row_geometry_and_G7_exact=True,threshold_counts=counts,rows=rows)
    original=reports['SLA250']['threshold_counts']
    assert[original[str(int(s*1000))]['all']for s in SPEEDS]==[18,19,21,21,23,24]
    write(output,dict(status='GQ_SEALED_OUTPUT_THRESHOLD_AND_REAL_CONSUMPTION_INDEX_AUDIT_NO_NEW_CALLS',
        models=reports,models_not_yet_available=[k for k in('F4_CONTROL','F4_TREATMENT')if k not in reports],
        original_G40_not_overwritten=True,raw_arrays_not_modified=True,
        counterfactual_compliance_not_physics_safety_or_task_success=True,
        gripper_consumption_evidence='ORIGINAL_LABEL_CONSUMED_MASK_PLUS25_TICK_CONFIRMED_INTERVALS',
        full_EEF_preview_is_separate_from_gripper_consumption=True,
        controller_direct_selected_preview_NOT_observed=True,
        missing_slewed_and_per_finger_fields_not_replaced_by_measured_mean=True,
        model_calls=0,optimizer_updates=0,physics_ticks=0,source_SHA256=sha(Path(__file__))))
    print(json.dumps({name:d['threshold_counts']for name,d in reports.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);run(**vars(p.parse_args()))
