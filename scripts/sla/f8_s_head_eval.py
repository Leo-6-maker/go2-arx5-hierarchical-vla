"""Locked F7 paired evaluation; 156 predictions, outputs sealed before scoring."""
import argparse,json,os
from pathlib import Path
import numpy as np
from f7_head_train import restore,sha,write,append
import f7_bounded_decoder as head


def run(root):
    import jax
    from v92_diag_eval import score
    assert jax.default_backend()=='cpu' and os.getuid()==2009
    scope=root/'V95/F8_S';states=scope/'HEAD_STATES_01';cache=root/'F6/CACHE_02'
    transfer=json.loads((states/'TRANSFER_ACTUAL.json').read_bytes())
    for name,h in transfer['files'].items():assert sha(states/name)==h
    binding=json.loads((states/'BINDING.json').read_bytes());bind=sha(states/'BINDING.json')
    assert binding['scope']=='SLA_V95_F8_S_SMOOTH_REPRESENTATION_HEAD250'
    assert sha(Path(head.__file__))==binding['decoder_source_SHA256']
    assert sha(cache/'CACHE.npz')==binding['cache_SHA256']and sha(cache/'ROWS.json')==binding['rows_SHA256']
    previous=root/'V93/F7_CPU_03/PREVIOUS_ACTUAL64.npy'
    assert sha(previous)==binding['previous_actual64_SHA256']
    rows=json.loads((cache/'ROWS.json').read_bytes())
    with np.load(cache/'CACHE.npz',allow_pickle=False)as f:a={k:f[k]for k in f.files}
    a['previous']=np.load(previous,allow_pickle=False)
    selected=[i for i,r in enumerate(rows)if r['original_mechanism']or r['head_validation_panel']]
    assert len(selected)==78 and not any(rows[i]['head_train']for i in selected)
    assert np.count_nonzero(a['x'][:,-1])==0
    a['x'][:,-1]=((a['previous']-.022)/.020).astype(np.float32)
    old={}
    for folder in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        p=root/folder;actors=json.loads((p/'ACTOR_MANIFEST.json').read_bytes())['packets']
        contexts=json.loads((p/'SCORING_CONTEXT.private.json').read_bytes())['rows']
        for actor,c in zip(actors,contexts,strict=True):
            with np.load(p/actor['file'],allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            assert sha(p/actor['file'])==actor['sha256'];old[actor['id']]=(actor,c,packet)
    (p0,_),n=restore(states/'STEP0000',bind);assert n==0
    assert np.count_nonzero(np.asarray(p0['w3']))==np.count_nonzero(np.asarray(p0['b3']))==0
    out=scope/'HEAD_EVAL_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(steps=[100,250],selected_actor_ids=[rows[i]['actor_id']for i in selected],
        head_component_predictions_max=156,SLA_calls=0,physics_ticks=0,source_SHA256=sha(Path(__file__)),
        zero_decoder_no_network_call=True,original_F6_mean_nonworse_definition_retained=True,
        checkpoint_binding_SHA256=bind,actual_previous_command_SHA256=sha(previous)))
    results={}
    for step in [100,250]:
        (p,_),n=restore(states/f'STEP{step:04d}',bind);assert n==step
        evaluated=[]
        f6_old=json.loads((root/f'F6/HEAD_EVAL_02/STEP{step:04d}_ACTUAL.json').read_bytes())
        f6_by={x['id']:x for x in f6_old['rows']}
        for i in selected:
            r=rows[i];name=r['actor_id'];base=a['base'][i];mask=a['mask'][i];teacher=a['teacher'][i].astype(np.float64);prev=float(a['previous'][i])
            assert mask[:10].all()
            zero=head.numpy_decode(base[None],np.array([prev]),np.zeros((1,40)))
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='HEAD',step=step,id=name))
            logits=np.asarray(head.head_logits(p,a['x'][i:i+1]))
            decoded=head.numpy_decode(base[None],np.array([prev]),logits)
            value=decoded['physical_H40'][0]
            # Persist real network output even if a later evaluator rejects it.
            with(out/f'{step:04d}-{name}.npz').open('xb')as f:
                np.savez(f,physical_H40=value,logits=logits,zero_decoded_H40=zero['physical_H40'][0])
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='HEAD',step=step,id=name,
                output_SHA256=sha(out/f'{step:04d}-{name}.npz')))
            assert np.array_equal(value[:,:9],base[:,:9])and np.isfinite(value).all()
            widths=head.CLOSED+head.STROKE*value[:,9];raw=head.CLOSED+head.STROKE*base[:,9];zw=zero['width_m'][0]
            bfile=root/f'V93/F7_B/HEAD_EVAL_01/{step:04d}-{name}.npz'
            bledger=[json.loads(x)for x in(root/'V93/F7_B/HEAD_EVAL_01/COMPONENT_CALLS.jsonl').read_text().splitlines()]
            assert sha(bfile)in{x.get('output_SHA256')for x in bledger if x['kind']=='COMPLETE'}
            with np.load(bfile,allow_pickle=False)as f:bwidth=.002+.040*f['physical_H40'][:,9]
            d=dict(id=name,group=r['group'],family=r['family'],episode=r['episode'],
                panel=('FIXED'if name.startswith('DIAG')else'EXTRA')if r['original_mechanism']else'HEAD_VALIDATION',
                P10_error_mm=float(1000*abs(widths[9]-teacher[9])),zero_P10_error_mm=float(1000*abs(raw[9]-teacher[9])),
                zero_decoder_P10_error_mm=float(1000*abs(zw[9]-teacher[9])),
                H40_supported_MAE_mm=float(1000*np.abs(widths[mask]-teacher[mask]).mean()),
                zero_H40_supported_MAE_mm=float(1000*np.abs(raw[mask]-teacher[mask]).mean()),
                zero_decoder_H40_supported_MAE_mm=float(1000*np.abs(zw[mask]-teacher[mask]).mean()),
                old_F6_P10_error_mm=f6_by[name]['P10_error_mm'],
                P10_change_mm=float(1000*(widths[9]-prev)),teacher_P10_change_mm=float(1000*(teacher[9]-prev)),
                signed_P10_error_mm=float(1000*(widths[9]-teacher[9])),
                width_min_mm=float(1000*widths.min()),width_max_mm=float(1000*widths.max()),
                working_stroke_pass=bool(np.all((widths>=head.CLOSED)&(widths<=head.OPEN))),
                full_reference_peak_speed_mm_s=float(1000*np.max(abs(np.diff(np.r_[prev,widths])))/.05),
                P10_reference_peak_speed_mm_s=float(1000*np.max(abs(np.diff(np.r_[prev,widths[:10]])))/.05),
                learned_saturated_fraction=float(decoded['saturated'][0].mean()),
                learned_supported_saturated_fraction=float(decoded['saturated'][0][mask].mean()),
                zero_base_projection_max_mm=float(1000*zero['base_projection_m'][0].max()),
                nonjaw_bitwise_equal=True,supported_points=int(mask.sum()),actual_previous_width_m=prev)
            d.update(P10_supported_MAE_mm=float(1000*abs(widths[:10]-teacher[:10]).mean()),
                suffix_supported_MAE_mm=float(1000*abs(widths[10:][mask[10:]]-teacher[10:][mask[10:]]).mean())if mask[10:].any()else None,
                matched_B_P10_error_mm=float(1000*abs(bwidth[9]-teacher[9])),
                matched_B_P10_supported_MAE_mm=float(1000*abs(bwidth[:10]-teacher[:10]).mean()),
                matched_B_H40_supported_MAE_mm=float(1000*abs(bwidth[mask]-teacher[mask]).mean()),
                matched_B_output_SHA256=sha(bfile),zero_smooth_decoder_is_not_raw_identity=True)
            if name in old:
                actor,c,packet=old[name]
                d['original_metrics']=score(value,packet,c,actor['previous_reference'])
                d['zero_original_metrics']=score(base,packet,c,actor['previous_reference'])
                d['zero_decoder_original_metrics']=score(zero['physical_H40'][0],packet,c,actor['previous_reference'])
            write(out/f'{step:04d}-{name}.json',d);evaluated.append(d)
        summaries={}
        for panel in ['FIXED','EXTRA','HEAD_VALIDATION']:
            summaries[panel]={}
            for group in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']:
                q=[r for r in evaluated if r['panel']==panel and r['group']==group]
                summaries[panel][group]=dict(n=len(q),**{k:float(np.mean([r[k]for r in q]))for k in
                    ['P10_error_mm','zero_P10_error_mm','H40_supported_MAE_mm','zero_H40_supported_MAE_mm',
                     'zero_decoder_P10_error_mm','zero_decoder_H40_supported_MAE_mm','old_F6_P10_error_mm']},
                    original_G40_jaw_speed_pass=sum(r['full_reference_peak_speed_mm_s']<=40+1e-8 for r in q),
                    working_stroke_pass=sum(r['working_stroke_pass']for r in q),
                    individual_P10_nonworse=sum(r['P10_error_mm']<=r['zero_P10_error_mm']+1e-9 for r in q))
        s=summaries
        gates={panel+'_CLOSE_atleast25pct_improvement':s[panel]['CLOSE']['P10_error_mm']<=.75*s[panel]['CLOSE']['zero_P10_error_mm']for panel in ['FIXED','EXTRA']}
        key=[r for r in evaluated if r['id']in ['DIAG06','DIAG11']]
        gates['DIAG06_11_improve_and_correct_direction']=len(key)==2 and all(r['P10_error_mm']<r['zero_P10_error_mm']and r['P10_change_mm']*r['teacher_P10_change_mm']>0 for r in key)
        gates['all_CLOSE_correct_direction']=all(r['P10_change_mm']*r['teacher_P10_change_mm']>0 for r in evaluated if r['group']=='CLOSE')
        gates['head_validation_CLOSE_improves']=s['HEAD_VALIDATION']['CLOSE']['P10_error_mm']<s['HEAD_VALIDATION']['CLOSE']['zero_P10_error_mm']
        gates['LIFT_HOLD_error_nonworse']=all(s[panel][group][m]<=s[panel][group]['zero_'+m]+1e-9 for panel in s for group in ['LIFT','HOLD']for m in ['P10_error_mm','H40_supported_MAE_mm'])
        gates['nonjaw_bitwise_and_finite']=all(r['nonjaw_bitwise_equal']for r in evaluated)
        gates['all78_original_working_stroke_and_full_G40_first_seam']=all(r['working_stroke_pass']and r['full_reference_peak_speed_mm_s']<=40+1e-8 for r in evaluated)
        gates['original48_full_geometry_and_jaw_gates']=all(r['original_metrics']['original_envelope']['original_full_H40_pass']and not r['original_metrics']['jaw']['original_execution_speed_exceeded']for r in evaluated if 'original_metrics'in r)
        extra=[r for r in evaluated if r['panel']=='EXTRA'and r['group']=='CLOSE']
        gates['EXTRA_CLOSE_P10_improves_vs_matched_B']=float(np.mean([r['P10_error_mm']for r in extra]))<float(np.mean([r['matched_B_P10_error_mm']for r in extra]))
        matched={panel:{group:{k:float(np.mean([r[k]for r in evaluated if r['panel']==panel and r['group']==group]))for k in
            ['P10_error_mm','P10_supported_MAE_mm','H40_supported_MAE_mm','matched_B_P10_error_mm','matched_B_P10_supported_MAE_mm','matched_B_H40_supported_MAE_mm']}
            for group in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']}for panel in s}
        result=dict(step=step,rows=evaluated,summary=s,necessary_tests=gates,all_necessary_pass=all(gates.values()),native_admitted=False,
            head_only_holdout_not_end_to_end_independent=True,original_raw_and_new_zero_decoder_and_learned_separate=True,
            matched_F7_B=matched,smooth_zero_not_raw_identity=True)
        write(out/f'STEP{step:04d}_ACTUAL.json',result);results[str(step)]={k:result[k]for k in ['summary','matched_F7_B','necessary_tests','all_necessary_pass']}
    calls=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
    assert sum(x['kind']=='START'for x in calls)==sum(x['kind']=='COMPLETE'for x in calls)==156
    write(out/'ACTUAL.json',dict(status='F8_S_HEAD100_250_LOCKED156_COMPLETE_NOT_NATIVE',results=results,
        full_head_Adam_state_restored_on_Core=True,head_component_START=156,head_component_COMPLETE=156,
        SLA_calls=0,physics_ticks=0,optimizer_updates=0,zero_decoder_is_CPU_math_no_network_call=True,
        fresh_live_end_to_end_qualification='PENDING_WITHIN_SEPARATE24_COMPONENT_RESERVE'))
    print(json.dumps({s:{'necessary_tests':r['necessary_tests'],'all_necessary_pass':r['all_necessary_pass']}for s,r in results.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except BaseException as exc:
        out=a.root/'V93/F7_B/HEAD_EVAL_01'
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),unknown_START_retained=True,no_auto_retry=True))
        raise
