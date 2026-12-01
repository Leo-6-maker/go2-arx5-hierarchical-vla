"""F9 frozen cache for admitted real D9 boundaries; no physics or updates.

The target is the interval START command actually consumed in this World,
inverse-reanchored into the existing policy space. Unsupported suffixes are
masked, never filled with unexecuted Teacher plans.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import time
import numpy as np
from scripts.pi0292.eval_contract import matrix10
from v97_f9_dataset_contract import audit_native, pinned, read, sha


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def ref(path):
    return dict(path=str(path), sha256=sha(path))


def packet(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def physical_targets(case, selected):
    """Reuse R4 interval-start semantics and verify the inverse round trip."""
    native = case/'native-01'
    samples = {s['native_end_step']: s for s in map(json.loads,
        (native/'MOBILE_SAMPLES.private.jsonl').read_text().splitlines())}
    rows = []; targets = []; masks = []
    request = read(case.parent/'worker/ipc/REQUEST.json')['request']
    spec = read(case/'EXECUTION_SPEC.json')
    assert request['language'] and spec['v97_head_split'] in ('TRAIN', 'CORRECTION_HELDOUT')
    seeds = {c['id']: c['policy_seed'] for c in read(case.parent.parent/
        f'COLLECTION_ROSTER_0{1 if case.name.startswith("V99") else 2 if "FIT" in case.name else 3}B.json')['cards']}
    for row in selected:
        q = int(row['query']); folder = native/'g7-queries'/f'{q:04d}'
        meta = read(folder/'INPUT_META.private.json'); values = packet(pinned(meta['input']))
        actual = read(pinned(row['actual']))
        assert actual['full_P10'] and actual['confirmed_atoms'] == 10
        assert row['genuine_student_visited_correction'] and not row['teacher_continuation']
        frame = values['policy_from_world']; anchor = values['accepted_reference_TCP']
        measured = np.linalg.inv(frame) @ matrix10(values['state_eef10'])
        target = np.zeros((40, 10), np.float64); support = np.arange(40) < 10
        errors = []; widths = []
        for k, interval in enumerate(actual['confirmed_intervals']):
            assert interval['atom'] == k
            sample = samples[interval['native_end_step']]
            assert sample['native_start_step'] == actual['native_start_step']+25*k
            assert sample['ticks'] == 25 and sample['safety_valid']
            assert sample['installed_reference_sha256'] == interval['wire_sha256']
            command = matrix10(sample['installed_EEF10'])
            intent = command.copy()
            intent[:3, 3] += measured[:3, 3]-anchor[:3, 3]
            intent[:3, :3] = measured[:3, :3] @ anchor[:3, :3].T @ command[:3, :3]
            policy = frame @ intent
            width = .044*float(sample['installed_EEF10'][9])
            target[k] = np.r_[policy[:3, 3], policy[:2, :3].reshape(6), (width-.002)/.040]
            # Reapply the original deterministic reanchor, not a nominal plan.
            replay = np.linalg.inv(frame) @ matrix10(target[k])
            replay[:3, 3] += anchor[:3, 3]-measured[:3, 3]
            replay[:3, :3] = anchor[:3, :3] @ measured[:3, :3].T @ replay[:3, :3]
            errors.append(float(np.max(np.abs(replay-command))))
            widths.append(abs(width-float(interval['emitted_gripper_width_m'])))
        assert len(errors) == 10 and max(errors) < 1e-10 and max(widths) < 1e-10
        rows.append(dict(origin='D9', episode=case.name, query=q, family=spec['mobile_condition']['family'],
            head_train=spec['v97_head_split']=='TRAIN', head_split=spec['v97_head_split'],
            genuine_student_visited_correction=True, group='D9_GENUINE',
            phase=row['Teacher_stage'], wrist_gap_m=row['wrist_Oracle_gap_m'],
            input=meta['input'], actual=row['actual'], previous_reference=meta['previous_reference'],
            prompt=request['language'], noise_key=seeds[case.name]+q,
            label_time='ACTUAL_INTERVAL_START', supported_points=10,
            maximum_mapping_error=max(errors), maximum_width_error_m=max(widths),
            unexecuted_Teacher_suffix_excluded=True))
        targets.append(target); masks.append(support)
    return rows, np.stack(targets), np.stack(masks)


def prepare(root, index):
    stage = root/f'V910/COLLECTION_ENTRY_0{index}B'
    closure = read(stage/'STAGE_CLOSE_ACTUAL.json')
    assert closure['worker_exit'] == 0 and closure['unknown_native_results'] == 0
    assert len(closure['started_cards']) == 1
    case = stage/closure['started_cards'][0]
    audit = audit_native([case])['episodes'][0]
    assert audit['passed'], audit
    selected = read(case/'native-01/V97_D9_DATA_ACTUAL.private.json')['selected']
    rows, targets, masks = physical_targets(case, selected)
    # Keep the protected old78 and their input identities separate. No fitting,
    # normalization, candidate selection or task changes use those rows.
    old = read(root/'F6/PACKETS_02/ACTORS.json')['rows']
    contexts = read(root/'F6/PACKETS_02/CONTEXT.private.json')['rows']
    protected = {k:set() for k in ('state_eef10', 'body_rgb', 'wrist_rgb')}
    for actor, context in zip(old, contexts, strict=True):
        if context['head_train']: continue
        p = root/'F6/PACKETS_02'/actor['file']; assert sha(p) == actor['SHA256']
        v = packet(p)
        import hashlib
        for k in protected: protected[k].add(hashlib.sha256(v[k].tobytes()).hexdigest())
    for row in rows:
        import hashlib
        v = packet(pinned(row['input']))
        for k in protected:
            assert hashlib.sha256(v[k].tobytes()).hexdigest() not in protected[k], 'PROTECTED_EVALUATION_STATE_RGB_DUPLICATE:'+k
    out = root/f'V910/F9_CACHE_0{index}'; out.mkdir(mode=0o700)
    write(out/'ROWS.json', rows)
    with (out/'TARGETS.npz').open('xb') as f:
        np.savez_compressed(f, target=targets, original_mask=masks)
    write(out/'INPUT_BINDING.json', dict(schema='V910_REAL_F9_CACHE_INPUT_BINDING',
        index=index, native_admission=audit, actual_result=ref(case/'RESULT.private.json'),
        rows=ref(out/'ROWS.json'), targets=ref(out/'TARGETS.npz'),
        grant=ref(root/'V97/USER_ALLOCATION_ACTUAL.json'),
        maximum_components=2*len(rows), fixed_F9_cache_cap=144,
        protected_other78_not_fit=True, no_new_forward_or_physics_or_update=True,
        source=ref(Path(__file__))))
    print('V910_F9_REAL_CACHE_INPUTS', index, len(rows), flush=True)


def run(root, index):
    # All data/authorization checks precede JAX imports or GPU initialization.
    out = root/f'V910/F9_CACHE_0{index}'
    binding = read(out/'INPUT_BINDING.json')
    assert sha(Path(__file__)) == binding['source']['sha256']
    rows = read(pinned(binding['rows'])); targets = packet(pinned(binding['targets']))
    grant = read(pinned(binding['grant']))
    assert grant['actual_grant'] and grant['formal_J'] == grant['formal_M'] == 250
    prior_calls = 0
    for i in range(1, 4):
        p = root/f'V910/F9_CACHE_0{i}/COMPONENT_CALLS.jsonl'
        if p.exists():
            ledger = [json.loads(l) for l in p.read_text().splitlines()]
            prior_calls += sum(l['kind']=='START' for l in ledger)
    assert prior_calls+binding['maximum_components'] <= 144
    assert not (out/'INTENT.json').exists(), 'UNKNOWN_OR_COMPLETED_CACHE_NOT_REPEATED'
    from scripts.pi0292.durable import OwnerLock
    from v92_diag_eval import GPU, LOCK
    from m38_gpu_preflight_v1 import check_gpu
    from v96_f9_full_action_cpu import inverse
    with closing(OwnerLock(LOCK)):
        assert time.time()+900 <= 1796445712, 'ORIGINAL_DEADLINE'
        resource = check_gpu(GPU, 25763516416, 36*1024**3)
        import shutil
        assert shutil.disk_usage(out).free > 82*1024**3
        write(out/'INTENT.json', dict(epoch=time.time(), pid=os.getpid(),
            role='F9_FIXED_OFFLINE_FROZEN_CACHE', binding=ref(out/'INPUT_BINDING.json'),
            maximum_components=binding['maximum_components'], prior_F9_cache_START=prior_calls,
            original_fixed_START=2364, original_fixed_COMPLETE=2362, fixed_cap=6600,
            resources=resource, allocation_deadline_epoch=min(time.time()+900,1796445712),
            original_owner_lock=str(LOCK), GPU_uuid=GPU, no_physics_or_optimizer=True))
        import jax
        from flax import nnx
        from openpi.models import pi0
        from v91_sla_single_task import config
        from v92_provider import Provider, actor_observation
        from f6_gripper_head import make_prefix_extractor, features
        from v96_f7b_provider import append
        assert jax.default_backend()=='gpu' and len(jax.devices())==1
        behavior=read(root/'V97/D9_ROSTER.json')['behavior']
        checkpoint=pinned(behavior['Control_inference']).parent
        assets=root/'F0/PACKAGE'; load_started=time.time()
        transfer=read(checkpoint/'TRANSFER_ACTUAL.json')
        model=Provider(checkpoint,inference_sha256=transfer['inference_sha256'],
            statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
            tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
        box={}
        def shape(key):
            model_shape=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(model_shape);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));prefix=make_prefix_extractor(box['graph'])
        write(out/'LOAD_ACTUAL.json',dict(epoch=time.time(),seconds=time.time()-load_started,identity=model.identity))
        xs=[]; bases=[]; masks=[]; reports=[]
        for i,row in enumerate(rows):
            v=packet(pinned(row['input'])); previous=row['previous_reference']
            ledger=out/'COMPONENT_CALLS.jsonl'
            append(ledger,dict(kind='START',component='BASE_CONTROL250',row=i,actual_noise_key=row['noise_key']))
            result=model.predict(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],row['prompt'],
                v['T_policy_from_mount'],noise_id=row['noise_key']-2026111200,previous_reference=previous)
            append(ledger,dict(kind='COMPLETE',component='BASE_CONTROL250',row=i,noise_SHA256=result['actual_noise_sha256']))
            obs,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],row['prompt'],
                v['T_policy_from_mount'],model.statistics,model.tokenizer,model.resize)
            append(ledger,dict(kind='START',component='PREFIX_CONTROL250',row=i))
            h=np.asarray(prefix(model.active,model.frozen,obs))
            assert h.shape==(1,2048) and np.isfinite(h).all()
            append(ledger,dict(kind='COMPLETE',component='PREFIX_CONTROL250',row=i))
            x=np.array(features(h,result['normalized'],obs.state[...,:7],np.zeros((1,1),np.float32)),copy=True)[0]
            x[-1]=np.float32((previous['width_m']-.022)/.020)
            support=targets['original_mask'][i]
            target=targets['target'][i].copy();target[~support]=result['physical_H40'][~support]
            represented=inverse(result['physical_H40'],target,support)
            xs.append(x);bases.append(result['physical_H40']);masks.append(represented['supported'])
            reports.append(dict(query=row['query'],common_points=int(represented['supported'].sum()),
                violations=represented['candidate_bound_violations'],amplitudes=represented['amplitudes_m_rad_m']))
            with (out/f'ROW_{i:03d}.npz').open('xb')as f:
                np.savez_compressed(f,x=x,base=bases[-1],target=target,original_mask=support,common_fit_mask=masks[-1])
            print('V910_REAL_F9_CACHE',index,i+1,'COMMON',int(masks[-1].sum()),flush=True)
        with (out/'CACHE.npz').open('xb')as f:
            np.savez_compressed(f,x=np.stack(xs),base=np.stack(bases),target=targets['target'],
                original_mask=targets['original_mask'],common_fit_mask=np.stack(masks),
                previous=np.asarray([r['previous_reference']['width_m']for r in rows],np.float64))
        calls=[json.loads(l)for l in (out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        starts=sum(l['kind']=='START'for l in calls);complete=sum(l['kind']=='COMPLETE'for l in calls)
        assert starts==complete==2*len(rows)
        eligible=int(np.any(masks,axis=1).sum())
        passed=eligible>=8 if binding['native_admission']['head_split']=='TRAIN' else True
        actual=dict(schema='V910_F9_COMMON_SUPPORT_ACTUAL',index=index,passed=passed,
            native_admission_passed=True,genuine_rows=len(rows),common_supported_genuine_rows=eligible,
            minimum_TRAIN_rows=8,original_supported_points=int(targets['original_mask'].sum()),
            common_supported_points=int(np.sum(masks)),component_START=starts,component_COMPLETE=complete,
            cache=ref(out/'CACHE.npz'),rows=ref(out/'ROWS.json'),details=reports,
            unexecuted_suffix_not_labels=True,actual_interval_start_inverse_reanchor=True,
            residual_bounds_unchanged=True,physics_ticks=0,optimizer_updates=0)
        write(out/'ACTUAL.json',actual)
        write(root/f'V910/COMMON_SUPPORT_0{index}_ACTUAL.json',actual)
        print('V910_COMMON_SUPPORT',index,passed,eligible,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);p.add_argument('index',type=int,choices=[1,2,3]);a=p.parse_args()
    try:
        (prepare if a.mode=='prepare'else run)(a.root,a.index)
    except BaseException as error:
        out=a.root/f'V910/F9_CACHE_0{a.index}'
        if out.exists() and not(out/'FAILURE.json').exists():
            write(out/'FAILURE.json',dict(type=type(error).__name__,error=str(error),unknown_START_never_repeated=True))
        raise
