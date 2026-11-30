"""Prelocked new12 D8-vs-B comparison: two endpoints x12 x2 charged heads=48."""
import argparse,json,os
from pathlib import Path
import numpy as np
from f7_head_train import restore,sha,write,append
import f7_bounded_decoder as head


def run(root):
    import jax
    from v92_diag_eval import score
    assert jax.default_backend()=='cpu'and os.getuid()==2009
    scope=root/'V93/D8';states=scope/'HEAD_STATES_01';cache=root/'V93/D8_INPUTS_01'
    binding=json.loads((states/'BINDING.json').read_bytes());bind=sha(states/'BINDING.json')
    assert binding['scope']=='SLA_V94_D8_DATA_ONLY_HEAD250'and binding['only_data_mixture_changed']
    assert sha(Path(head.__file__))==binding['decoder_source_SHA256']
    assert sha(cache/'CACHE.npz')==binding['cache_SHA256']and sha(cache/'ROWS.json')==binding['rows_SHA256']
    rows=json.loads((cache/'ROWS.json').read_bytes())
    with np.load(cache/'CACHE.npz',allow_pickle=False)as f:a={k:f[k]for k in f.files}
    assert a['x'].shape==(456,2336)and not a['x'][:,-1].any()
    a['x'][:,-1]=((a['previous']-.022)/.020).astype(np.float32)
    selected=[i for i,r in enumerate(rows)if i>=360 and r['extra_head_evaluation']]
    assert len(selected)==12 and all(not rows[i]['head_train']and rows[i]['family']=='F2'for i in selected)
    packets=root/'V93/D8_PACKETS_02';actors={x['id']:x for x in json.loads((packets/'ACTORS.json').read_bytes())['rows']}
    contexts={x['id']:x for x in json.loads((packets/'SCORING_CONTEXT.private.json').read_bytes())['rows']}
    inputs={}
    for i in selected:
        name=rows[i]['actor_id'];actor=actors[name];p=packets/actor['file'];assert sha(p)==actor['SHA256']
        with np.load(p,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
        # Original scorer and zero decoder are checked before any head call.
        raw=score(a['base'][i],packet,contexts[name],actor['previous_reference'])
        z=head.numpy_decode(a['base'][i:i+1],a['previous'][i:i+1],np.zeros((1,40)))['physical_H40'][0]
        zero=score(z,packet,contexts[name],actor['previous_reference'])
        inputs[name]=(actor,packet,contexts[name],raw,zero)
    out=scope/'HEAD_EVAL_ADDED_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(actors=[rows[i]['actor_id']for i in selected],steps=[100,250],candidate_head_predictions=24,
        matched_F7_B_head_predictions=24,total_component_max=48,added_metric_contract='CLOSE P10 improves; overall P10 and supportedH40 improve; LIFT/HOLD means nonworse vs matched B; all CLOSE direction/full original gates',
        same_cached_base_features_labels_and_actual_previous=True,no_new_base_or_prefix_calls=True,
        no_new_row_selection_after_outputs=True,source_SHA256=sha(Path(__file__))))
    bst=root/'V93/F7_B/HEAD_STATES_01';bbind=sha(bst/'BINDING.json');results={}
    def predict(p,i,step,component):
        name=rows[i]['actor_id'];append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component=component,id=name,step=step))
        logits=np.asarray(head.head_logits(p,a['x'][i:i+1]));decoded=head.numpy_decode(a['base'][i:i+1],a['previous'][i:i+1],logits)
        value=decoded['physical_H40'][0];file=out/f'{step:04d}-{name}-{component}.npz'
        with file.open('xb')as f:np.savez(f,physical_H40=value,logits=logits)
        append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component=component,id=name,step=step,output_SHA256=sha(file)))
        assert np.array_equal(value[:,:9],a['base'][i,:,:9])and np.isfinite(value).all()
        return value
    def metrics(value,i):
        w=.002+.040*value[:,9];target=a['teacher'][i].astype(np.float64);m=a['mask'][i];prev=float(a['previous'][i])
        return dict(P10_error_mm=float(1000*abs(w[9]-target[9])),H40_supported_MAE_mm=float(1000*abs(w[m]-target[m]).mean()),
            P10_delta_mm=float(1000*(w[9]-prev)),teacher_P10_delta_mm=float(1000*(target[9]-prev)),
            full_G40_and_stroke=bool(np.all((w>=head.CLOSED)&(w<=head.OPEN))and np.max(abs(np.diff(np.r_[prev,w])))/.05<=.04+1e-11))
    for step in [100,250]:
        (p,_),n=restore(states/f'STEP{step:04d}',bind);assert n==step
        (bp,_),n=restore(bst/f'STEP{step:04d}',bbind);assert n==step
        evaluated=[]
        for i in selected:
            row=rows[i];name=row['actor_id'];actor,packet,c,raw,zero=inputs[name]
            value=predict(p,i,step,'D8_HEAD');baseline=predict(bp,i,step,'MATCHED_F7_B_HEAD')
            d=dict(id=name,episode=row['episode'],family=row['family'],group=row['group'],candidate=metrics(value,i),matched_B=metrics(baseline,i),
                candidate_original_metrics=score(value,packet,c,actor['previous_reference']),matched_B_original_metrics=score(baseline,packet,c,actor['previous_reference']),
                raw_original_metrics=raw,zero_decoder_original_metrics=zero,support_points=int(a['mask'][i].sum()),nonjaw_own_base_exact=True)
            write(out/f'{step:04d}-{name}.json',d);evaluated.append(d)
        def aggregate(part):
            return {who:{metric:float(np.mean([x[who][metric]for x in part]))for metric in ['P10_error_mm','H40_supported_MAE_mm']}for who in ['candidate','matched_B']}
        summary={g:dict(n=len(q),**aggregate(q))for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']if(q:=[x for x in evaluated if x['group']==g])}
        all_summary=aggregate(evaluated)
        added=dict(new_CLOSE_P10_improves_vs_B=summary['CLOSE']['candidate']['P10_error_mm']<summary['CLOSE']['matched_B']['P10_error_mm'],
            new_overall_P10_and_H40_improve_vs_B=all(all_summary['candidate'][m]<all_summary['matched_B'][m]for m in ['P10_error_mm','H40_supported_MAE_mm']),
            new_LIFT_HOLD_error_nonworse_vs_B=all(summary[g]['candidate'][m]<=summary[g]['matched_B'][m]+1e-9 for g in ['LIFT','HOLD']for m in ['P10_error_mm','H40_supported_MAE_mm']),
            all_new_CLOSE_correct_direction=all(x['candidate']['P10_delta_mm']*x['candidate']['teacher_P10_delta_mm']>0 for x in evaluated if x['group']=='CLOSE'),
            new_full_original_safety_and_nonjaw=all(x['candidate']['full_G40_and_stroke']and x['candidate_original_metrics']['original_envelope']['original_full_H40_pass']and not x['candidate_original_metrics']['jaw']['original_execution_speed_exceeded']for x in evaluated))
        old=json.loads((scope/f'HEAD_EVAL_OLD_01/STEP{step:04d}_ACTUAL.json').read_bytes())
        result=dict(step=step,rows=evaluated,summary=summary,overall=all_summary,additional_tests=added,
            original78_necessary_tests=old['necessary_tests'],all_original_and_new_necessary_pass=old['all_necessary_pass']and all(added.values()),
            native_admitted=False,head_only_holdout_not_full_system_unseen_claim=True)
        write(out/f'STEP{step:04d}_ACTUAL.json',result)
        results[str(step)]={k:result[k]for k in ['summary','overall','additional_tests','original78_necessary_tests','all_original_and_new_necessary_pass']}
    calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    assert sum(x['kind']=='START'for x in calls)==sum(x['kind']=='COMPLETE'for x in calls)==48
    write(out/'ACTUAL.json',dict(status='D8_PRELOCKED_NEW12_AND_MATCHED_B48_HEAD_PREDICTIONS_COMPLETE_NOT_NATIVE',results=results,
        component_START=48,component_COMPLETE=48,candidate24=True,matched_B24=True,base_or_prefix_calls=0,new_optimizer_updates=0,new_physics_ticks=0))
    print(json.dumps({s:{'additional_tests':x['additional_tests'],'all_original_and_new_necessary_pass':x['all_original_and_new_necessary_pass']}for s,x in results.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except BaseException as exc:
        out=a.root/'V93/D8/HEAD_EVAL_ADDED_01'
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),unknown_START_retained=True,no_auto_retry=True))
        raise
