"""Recover causal command context for the fixed1419 rows, without inverse replay.

No image decoding, network forward, action-label modification or training. The
new sidecar remains diagnostic and cannot silently enter the existing course.
"""
import argparse, ast, collections, hashlib, json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write


def run(root, output):
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context
    assert not output.exists(); output.mkdir(mode=0o700)
    f0=root/'F0/PACKAGE'
    rows=[json.loads(x)for x in(f0/'ROWS.jsonl').read_text().splitlines()]
    manifest=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json'
    episodes={x['episode']:x for x in json.loads(manifest.read_text())['selected']}
    assert len(rows)==1419 and len(episodes)==20
    inventory=[None]*len(rows);provenance=[]
    for name,ep in episodes.items():
        case=Path(ep['case']);result_path=case/'RESULT.private.json'
        assert sha(result_path)==ep['result_sha256']
        result=json.loads(result_path.read_text());capture_path=Path(result['detail']['capture']['path'])
        assert sha(capture_path)==result['detail']['capture']['sha256']
        capture=json.loads(capture_path.read_text());label=Path(capture['labels']['path'])
        label_sha=sha(label);assert label_sha==capture['labels']['sha256']
        queries=json.loads(label.read_text())
        for row in [x for x in rows if x['episode']==name]:
            q=queries[row['anchor']];prev=q['previous_confirmed_command']
            previous_command_context(prev)
            assert q['phase']==row['phase'] and abs(q['native_time_s']-.002*q['native_step'])<1e-7
            assert abs(prev['query_native_s']-q['native_time_s'])<1e-7
            assert abs(q['native_time_s']-prev['source_native_s']-.05)<1e-7
            state=np.asarray(q['state_eef10']);measured=float(.044*state[9])
            assert 0<=measured<=.044+1e-10
            i=row['local_row'];assert inventory[i]is None
            inventory[i]=dict(local_row=i,original_row=row['original_row'],episode=name,anchor=row['anchor'],
                phase=row['phase'],group=row['group'],width_m=prev['width_m'],measured_width_m=measured,
                source_native_s=prev['source_native_s'],query_native_s=q['native_time_s'],native_step=q['native_step'],
                source_label_SHA256=label_sha)
        provenance.append(dict(episode=name,result_SHA256=sha(result_path),capture_SHA256=sha(capture_path),
            label_SHA256=label_sha,rows=sum(x['episode']==name for x in rows)))
    assert all(x is not None for x in inventory)
    target=output/'CAUSAL_CONTEXT.private.json'
    write(target,dict(schema='V92_EXISTING1419_ACTUAL_PREVIOUS_CONSUMED_GRIPPER_CONTEXT_DIAGNOSTIC_ONLY',rows=inventory,
        no_teacher_future_command=True,no_action_label_rewrite=True,no_training_admission=True))
    statistics={}
    for group in ('ALL','APPROACH_DESCEND','CLOSE','LIFT','HOLD'):
        rr=inventory if group=='ALL'else[x for x in inventory if x['group']==group]
        gap=np.asarray([1000*(x['width_m']-x['measured_width_m'])for x in rr])
        statistics[group]=dict(n=len(rr),command_minus_measured_mm_min=float(gap.min()),
            command_minus_measured_mm_max=float(gap.max()),absolute_gap_median_mm=float(np.median(abs(gap))),
            absolute_gap_p95_mm=float(np.percentile(abs(gap),95)),gap_gt2mm=int((abs(gap)>2).sum()))
    token=np.load(f0/'tokens.npy',mmap_mode='r',allow_pickle=False)
    masks=np.load(f0/'token_masks.npy',mmap_mode='r',allow_pickle=False)
    bins=collections.defaultdict(list)
    for row in inventory:
        i=row['local_row'];key=hashlib.sha256(np.asarray(token[0,i]).tobytes()+np.asarray(masks[0,i]).tobytes()).hexdigest()
        bins[key].append(row)
    aliases=[]
    for key,rr in bins.items():
        widths=[x['width_m']for x in rr]
        if len(rr)>1 and max(widths)-min(widths)>.002:
            aliases.append(dict(token_SHA256=key,rows=[x['local_row']for x in rr],
                command_span_mm=1000*(max(widths)-min(widths))))
    # Source call boundary, not a claim of statistically unobservable dynamics.
    provider=Path(__file__).with_name('v92_provider.py');tree=ast.parse(provider.read_text())
    predict=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='predict')
    infer=next(n for n in ast.walk(predict)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='infer')
    assert [ast.unparse(a)for a in infer.args]==['self.active','self.frozen','obs','noise']
    actual=dict(status='EXISTING1419_CAUSAL_PREVIOUS_COMMAND_CONTEXT_RECOVERED_CPU_ONLY',
        rows=1419,episodes=20,statistics=statistics,source_A3_manifest_SHA256=sha(manifest),
        causal_context_SHA256=sha(target),per_episode_provenance=provenance,
        equal_state_token_groups_with_command_span_gt2mm=aliases,
        alias_count=len(aliases),same_tokens_not_same_RGB_observation=True,
        provider_infer_arguments=[ast.unparse(a)for a in infer.args],provider_source_SHA256=sha(provider),
        previous_reference_used_by_validation_and_external_G7_not_current_neural_input=True,
        causal_need_for_conditioning_not_proven_by_this_inventory=True,
        optimizer_updates=0,model_calls=0,physics_ticks=0,new_training_admission=False,
        no_image_decode_or_second_inverse_transport=True,source_SHA256=sha(Path(__file__)))
    write(output/'ACTUAL.json',actual)
    print(json.dumps(dict(status=actual['status'],statistics=statistics,token_alias_groups=len(aliases))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    run(**vars(p.parse_args()))
