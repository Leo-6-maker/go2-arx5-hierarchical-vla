"""Re-score every saved governor CPU output with the actual original evaluator."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import score


def run(root):
    folder=root/'GQ/GOVERNOR_CPU_01';prior=json.loads((folder/'ACTUAL.json').read_bytes())
    output=folder/'ORIGINAL_EVALUATOR_ACTUAL.json';assert not output.exists()
    actors=json.loads((root/'F3_DIAG24_PACKETS/ACTOR_MANIFEST.json').read_bytes())['packets']
    contexts=json.loads((root/'F3_DIAG24_PACKETS/SCORING_CONTEXT.private.json').read_bytes())['rows']
    results={};total=0
    for name,model in prior['models'].items():
        records=[]
        for actor,context,row in zip(actors,contexts,model['rows'],strict=True):
            assert actor['id']==row['id']==context['id']
            packet_path=root/'F3_DIAG24_PACKETS'/actor['file'];assert sha(packet_path)==actor['sha256']
            with np.load(packet_path,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            for speed,hypotheses in row['analyses'].items():
                for hypothesis,analysis in hypotheses.items():
                    if analysis['status']=='INFEASIBLE':continue
                    path=folder/analysis['generated_file'];assert sha(path)==analysis['generated_SHA256']
                    with np.load(path,allow_pickle=False)as f:raw=f['raw_H40'];generated=f['generated_H40']
                    original=score(raw,packet,context,actor['previous_reference'])
                    revised=score(generated,packet,context,actor['previous_reference'])
                    for key,path_metrics in original['original_envelope']['paths'].items():
                        for channel,m in path_metrics['channels'].items():
                            if channel!='finger_velocity':assert m==revised['original_envelope']['paths'][key]['channels'][channel]
                    assert original['p10_displacement_world_mm']==revised['p10_displacement_world_mm']
                    threshold=int(speed)/1000
                    nonjaw=True;finger=True
                    for path_metrics in revised['original_envelope']['paths'].values():
                        for channel,m in path_metrics['channels'].items():
                            if channel=='finger_velocity':finger &= m['peak_value']<=threshold*(1+1e-10)
                            else:nonjaw &= m['peak_value']<=m['threshold']*(1+1e-10)
                    jaw=revised['jaw']['maximum_speed_m_s']<=threshold+1e-10
                    assert finger and jaw
                    assert nonjaw==analysis['nonjaw_original_gate_pass']
                    records.append(dict(id=row['id'],group=row['group'],speed_m_s=threshold,hypothesis=hypothesis,
                        original_nonjaw_evaluator_fields_all_exact=True,emitted_fullH40_and_first_seam_pass=bool(finger and jaw),
                        full_joint_counterfactual_pass=bool(nonjaw and finger and jaw),
                        original40_joint_pass=bool(revised['original_envelope']['original_full_H40_pass']and not revised['jaw']['original_execution_speed_exceeded']),
                        maximum_emitted_jaw_speed_m_s=revised['jaw']['maximum_speed_m_s']))
                    total+=1
        summary={}
        for speed in(.04,.06):
            rr=[x for x in records if x['speed_m_s']==speed and x['hypothesis']=='SYNTHETIC_INTERNAL_EQUALS_PREVIOUS_COMMAND']
            assert len(rr)==24
            summary[str(round(1000*speed))]=dict(n=24,all=sum(x['full_joint_counterfactual_pass']for x in rr),
                CLOSE=sum(x['full_joint_counterfactual_pass']for x in rr if x['group']=='CLOSE'))
        results[name]=dict(summary=summary,rows=records)
    write(output,dict(status='ALL_GENERATED_CPU_REFERENCES_CHECKED_USING_ORIGINAL_FULL_EVALUATOR_NOT_RUNTIME_ADMISSION',
        governor_ACTUAL_SHA256=sha(folder/'ACTUAL.json'),generated_evaluations=total,models=results,
        no_nonjaw_or_fullH40_preview_dropped=True,original_fixed40_results_not_overwritten=True,
        internal_slew_initial_conditions_synthetic=True,physics_or_neural_calls=0,
        actual_task_timing_or_intent_acceptance_not_established=True,native_admitted=False,
        scoring_source_SHA256=sha(Path(__import__('v92_diag_eval').__file__)),source_SHA256=sha(Path(__file__))))
    print(json.dumps(dict(generated_evaluations=total,models={k:v['summary']for k,v in results.items()},native_admitted=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
