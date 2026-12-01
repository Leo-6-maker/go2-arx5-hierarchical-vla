"""Inventory immutable predictions and exact causal contexts; no model/World."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned


def write(p,v):
    with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def ref(p):return dict(path=str(p),sha256=sha(p))


def run(root):
    out=root/'V911/INPUTS_01';assert not out.exists();out.mkdir(parents=True,mode=0o700)
    data=root/'V910/F9_DATA_01';proof=read(data/'ACTUAL.json');binding=read(pinned(proof['binding']))
    for key in ['dataset','rows','visits','real_D9_admission']:pinned(binding[key])
    rows=read(data/'ROWS.json')
    with np.load(data/'DATA.npz')as f:previous=f['previous'].copy()
    assert len(rows)==414
    actors={a['id']:a for a in read(root/'F6/PACKETS_02/ACTORS.json')['rows']}
    old_eval=root/'V93/F7_B/HEAD_EVAL_01'
    old_events=[json.loads(l)for l in(old_eval/'COMPONENT_CALLS.jsonl').open()]
    old_outputs={l['output_SHA256']for l in old_events if l['kind']=='COMPLETE'}
    eval_events=[json.loads(l)for l in(root/'V910/F9_EVAL_02/COMPONENT_CALLS.jsonl').open()]
    eval_outputs={l['output_SHA256']for l in eval_events if l['kind']=='COMPLETE'}
    episodes={e['episode']:e for e in read(root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20/MANIFEST.json')['selected']}
    contexts={};catalog=[];unknown=[]
    for i,row in enumerate(rows):
        if row['origin']=='OLD':
            e=episodes[row['episode']];case=Path(e['case']);assert sha(case/'RESULT.private.json')==e['result_sha256']
        else:case=root/f'V910/COLLECTION_ENTRY_0{1 if row["family"]=="F1"else 2 if row["head_train"]else 3}B'/row['episode']
        if case not in contexts:
            spec=read(case/'EXECUTION_SPEC.json');result=read(case/'RESULT.private.json');native=case/'native-01'
            assert result['shutdown_clean']and not result['unsafe']and read(case/'control/LEASE.json')['status']=='CLOSED'
            samples={s['native_end_step']:s for s in map(json.loads,(native/'MOBILE_SAMPLES.private.jsonl').open())}
            commands=[json.loads(l)for l in(native/'COMMANDS.private.jsonl').open()]
            bounds={c['native_step']:c for c in commands if c.get('phase')=='mobile-accepted-boundary-050'}
            hold=next(e['poses'][0][7:]for c in commands if c.get('phase')=='installed'for e in c['evidence']if e.get('kind')=='installed'and len(e['poses'][0])==14)
            queries=read(native/'LIVE_DATA/QUERIES.private.json')if row['origin']=='OLD'else None
            contexts[case]=(spec,samples,bounds,hold,queries)
        spec,samples,bounds,hold,queries=contexts[case];native=case/'native-01'
        if row['origin']=='OLD':
            actor=actors[row['actor_id']];packet=root/'F6/PACKETS_02'/actor['file'];assert sha(packet)==actor['SHA256']
            q=queries[row['anchor']];tick=q['native_step'];query=q['query'];prev=q['previous_confirmed_command']
            assert abs(prev['width_m']-previous[i])<1e-14,(i,prev,previous[i])
            state=q['state_eef10'];reference=q['recent_reference'];input_ref=ref(packet)
            raw_context=dict(source='EXECUTED_TEACHER_ARCHIVE',query_ref=ref(native/'LIVE_DATA/QUERIES.private.json'),query_index=row['anchor'],
                state_eef10=state,policy_from_world=spec['policy_from_world'],accepted_pose7=reference['accepted_pose7'],previous_reference=prev,
                actual_TCP=q['actual_state']['tcp'],prompt=actor['prompt'])
            with np.load(packet)as f:assert np.array_equal(f['state_eef10'],np.asarray(state))
            b0=old_eval/f'0250-{row["actor_id"]}.npz'
            if b0.exists():assert sha(b0)in old_outputs
        else:
            query=row['query'];folder=native/'g7-queries'/f'{query:04d}';meta=read(folder/'INPUT_META.private.json');packet=pinned(meta['input']);tick=meta['native_step'];prev=meta['previous_reference']
            assert np.float64(prev['width_m'])==previous[i]
            with np.load(packet)as f:values={k:f[k].copy()for k in f.files}
            raw_context=dict(source='EXECUTED_SAFE_GENUINE',query_ref=ref(folder/'INPUT_META.private.json'),query_index=query,
                state_eef10=values['state_eef10'].tolist(),policy_from_world=values['policy_from_world'].tolist(),
                accepted_reference_TCP=values['accepted_reference_TCP'].tolist(),previous_reference=prev,actual_TCP=samples[tick]['actual_TCP'],prompt=row['prompt'])
            input_ref=ref(packet);b0=root/f'V910/F9_DIAGNOSTICS_01/F7B_{i:03d}.npz'
        reasons=[]
        for t in [tick-25,tick]:
            if t not in samples:reasons.append(f'MISSING_REAL_CONSUMPTION_SAMPLE_{t}');continue
            s=samples[t]
            if s['ticks']!=25 or s['native_start_step']!=t-25 or not s['safety_valid']:reasons.append(f'INVALID_REAL_SAMPLE_{t}')
            if t not in bounds:reasons.append(f'MISSING_ACTUAL_ACCEPTED_BOUNDARY_{t}');continue
            b=bounds[t]
            if not b['exact_receiver_knot']or b['accepted_wire_sha256']!=s['installed_reference_sha256']:reasons.append(f'ACK_IDENTITY_{t}')
        entry=dict(row=i,origin=row['origin'],episode=row['episode'],family=row['family'],group=row.get('group'),phase=row.get('phase'),
            head_train=row['head_train'],input=input_ref,native_spec=ref(case/'EXECUTION_SPEC.json'),case=str(case),query=query,native_step=tick,
            context_status='UNKNOWN'if reasons else'COMPLETE',context_missing=reasons,B0=ref(b0)if b0.exists()else None,F9={})
        for role in ['J','M']:
            for step in [100,250]:
                p=root/f'V910/F9_EVAL_02/{role}{step:04d}_{i:03d}.npz'
                if p.exists():assert sha(p)in eval_outputs;entry['F9'][f'{role}{step}']=ref(p)
        # Private context stores only existing causal evidence; no fallback state.
        context_path=out/f'CTX_{i:03d}.private.json'
        private=dict(**raw_context,case=str(case),query=query,native_step=tick,base_hold=hold,
            spec_path=str(case/'EXECUTION_SPEC.json'),two_samples=[samples[t]for t in [tick-25,tick]if t in samples],
            two_boundaries=[bounds[t]for t in [tick-25,tick]if t in bounds],context_status=entry['context_status'],context_missing=reasons)
        write(context_path,private);entry['context']=ref(context_path);catalog.append(entry)
        if reasons:unknown.append(dict(row=i,episode=row['episode'],query=query,reasons=reasons))
    anchors=[]
    for a in read(root/'V910/F9_DIAGNOSTICS_01/G02_LOCKED_ANCHORS.json')['anchors']:
        p=Path(a['neural_archive']);assert sha(p)==a['archive_SHA256']
        q=a['query'];anchors.append(dict(query=q,source=a,B0_source=ref(p),
            F9={f'{role}{step}':ref(root/f'V910/F9_DIAGNOSTICS_01/G02_{role}{step:04d}_q{q:04d}.npz')for role in ['J','M']for step in [100,250]},
            case=str(root/'V96/ENTRY_02/V95X_F7B_DATA_11'),role='TRAIN_DIAGNOSTIC_NO_SAME_STATE_EXECUTED_TEACHER_LABEL'))
    write(out/'CATALOG.private.json',catalog);write(out/'G02.private.json',anchors)
    audit=dict(schema='V911_INPUT_AND_SPLIT_AUDIT_ACTUAL',epoch=time.time(),rows=414,old_TRAIN=282,new_TRAIN=42,
        protected_old78=78,exposed_G01_correction12=12,never_fit_heldout=True,fresh_blind_test=False,
        complete_context_rows=sum(r['context_status']=='COMPLETE'for r in catalog),unknown_context_rows=unknown,
        saved_F9_predictions=sum(len(r['F9'])for r in catalog),saved_F9_rows=sum(bool(r['F9'])for r in catalog),
        G02_anchors=4,G02_saved_F9_predictions=16,G02_no_executed_Teacher_labels=True,
        saved_B0_rows=sum(r['B0']is not None for r in catalog),
        missing_B0_TRAIN=[r['row']for r in catalog if r['head_train']and not r['B0']],
        missing_M250_new_TRAIN=[r['row']for r in catalog if r['origin']=='D9'and r['head_train']and 'M250'not in r['F9']],
        phase_by_role={role:dict(Counter(r['phase']for r in catalog if ('TRAIN'if r['head_train']else'REGRESSION')==role))for role in ['TRAIN','REGRESSION']},
        catalog=ref(out/'CATALOG.private.json'),G02_catalog=ref(out/'G02.private.json'),
        original_dataset=ref(data/'DATA.npz'),source=ref(Path(__file__)),model_calls=0,optimizer_updates=0,physics_ticks=0)
    write(out/'INPUT_AND_SPLIT_AUDIT_ACTUAL.json',audit)
    print(json.dumps({k:v for k,v in audit.items()if k not in ['unknown_context_rows','missing_B0_TRAIN','missing_M250_new_TRAIN']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
