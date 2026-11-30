"""Allocated D8 frozen Control base+prefix cache: 96 fixed inputs, 192 charged components."""
import argparse,datetime,json,os,time
from contextlib import closing
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write
from v92_diag_eval import LOCK,GPU,append


def run(root):
    import jax
    from flax import nnx
    from openpi.models import pi0
    from openpi_client.image_tools import resize_with_pad
    from v91_sla_single_task import config
    from v92_provider import Provider,actor_observation
    from v92_shared_resource import check
    from f6_gripper_head import features,make_prefix_extractor
    from scripts.pi0292.durable import OwnerLock
    scope=root/'V93';packets=scope/'D8_PACKETS_02'
    grant_path=scope/'V94_USER_BUNDLED_ALLOCATION_ACTUAL.json';grant=json.loads(grant_path.read_bytes())
    assert grant['actual_grant']and grant['approved_plan_SHA']=='a816f0a36885347155cc8283438271321ba737e9'
    assert grant['bundle_II']['D8_components']==420 and grant['active_caps']['fixed_offline']==5520
    deadline=datetime.datetime.fromisoformat(grant['active_caps']['deadline_sgt']).timestamp();assert time.time()+3600<deadline
    # The shared new data cache is independent of the A/B Actor command slot;
    # its admission uses A's actual viable decoder and failed extra panel.
    decision=scope/'F7_A/DECISION_BEFORE_B.json';e=json.loads(decision.read_bytes())
    assert e['technical_qualification']['all_finite']and not e['results']['250']['necessary_tests']['EXTRA_CLOSE_atleast25pct_improvement']
    proof=json.loads((packets/'ACTUAL.json').read_bytes());assert proof['rows']==96 and proof['same_deployed_model_Observations_checked']==96
    reconciled=scope/'D8_CACHE_01/PREVALIDATION_RECONCILED_ACTUAL.json'
    correction=json.loads(reconciled.read_bytes());assert correction['actual_neural_forwards']==0 and correction['component_attempts']==1
    assert correction['revised_D8_component_bound']['total']==418 and correction['revised_D8_component_bound']['cap']==420
    assert sha(packets/'ACTORS.json')==proof['actor_manifest_SHA256']and sha(packets/'CONTEXT.private.json')==proof['context_SHA256']
    actors=json.loads((packets/'ACTORS.json').read_bytes())['rows'];contexts=json.loads((packets/'CONTEXT.private.json').read_bytes())['rows']
    assert len(actors)==len(contexts)==96
    out=scope/'D8_CACHE_02';assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resource=check(root,GPU,Path(__import__('v92_provider').__file__))
        assert jax.default_backend()=='gpu'and len(jax.devices())==1
        out.mkdir(mode=0o700)
        write(out/'INTENT.json',dict(grant_SHA256=sha(grant_path),plan_SHA=grant['approved_plan_SHA'],
            packet_proof_SHA256=sha(packets/'ACTUAL.json'),roster_SHA256=proof['roster_SHA256'],
            decoder_coverage_gap_admission_SHA256=sha(decision),maximum_new_components=192,
            D8_total_role_components_max=420,one_prevalidation_attempt_retained=True,total_reserved_D8_components=418,reconciliation_SHA256=sha(reconciled),no_head_prediction_or_training=True,resources=resource,source_SHA256=sha(Path(__file__))))
        checkpoint=root/'F4_CONTROL_STEP0250_STAGING';assert sha(checkpoint/'SOURCE_COMPLETE.json')=='1dee5c67ae7733517464279ba3e0e86cfd281fa49663b0bf0ae5a4cdeda46f48'
        transfer=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes());assets=root/'F0/PACKAGE'
        model=Provider(checkpoint,inference_sha256=transfer['inference_sha256'],statistics=assets/'STATISTICS.json',
            statistics_sha256=sha(assets/'STATISTICS.json'),tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
        box={}
        def shape(key):
            policy=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(policy);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));prefix=make_prefix_extractor(box['graph']);cached=[]
        write(out/'LOAD_ACTUAL.json',dict(provider=model.identity,parameters_frozen=True))
        for actor,c in zip(actors,contexts,strict=True):
            assert actor['id']==c['actor_id'];p=packets/actor['file'];assert sha(p)==actor['SHA256']
            with np.load(p,allow_pickle=False)as f:v={k:f[k]for k in f.files}
            name=actor['id'];append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='BASE',id=name))
            generated=model.predict(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],actor['prompt'],v['T_policy_from_mount'],
                noise_id=actor['noise_id'],previous_reference=actor['previous_reference'])
            base=generated['physical_H40'];normalized=np.asarray(generated['normalized'])
            with(out/(name+'-base.npz')).open('xb')as f:np.savez(f,physical_H40=base,normalized=normalized)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='BASE',id=name,
                actual_noise_SHA256=generated['actual_noise_sha256'],output_SHA256=sha(out/(name+'-base.npz'))))
            obs,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],actor['prompt'],v['T_policy_from_mount'],model.statistics,model.tokenizer,resize_with_pad)
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='START',component='PREFIX',id=name))
            h=np.asarray(prefix(model.active,model.frozen,obs));assert h.shape==(1,2048)and np.isfinite(h).all()
            if normalized.shape==(40,32):normalized=normalized[None]
            x=np.asarray(features(h,normalized,obs.state[...,:7],np.zeros((1,1),np.float32)))[0]
            output=out/(name+'.npz')
            with output.open('xb')as f:np.savez(f,x=x,base=base,teacher=np.asarray(c['teacher_width_m'],np.float32),mask=np.asarray(c['support_mask'],bool),previous=np.asarray(c['previous_width_m'],np.float64))
            append(out/'COMPONENT_CALLS.jsonl',dict(kind='COMPLETE',component='PREFIX',id=name,output_SHA256=sha(output)))
            cached.append(dict(c,file=output.name,SHA256=sha(output),actual_noise_SHA256=generated['actual_noise_sha256']))
        arrays={}
        for name in ['x','base','teacher','mask','previous']:
            arrays[name]=np.stack([np.load(out/x['file'],allow_pickle=False)[name]for x in cached])
        with(out/'CACHE.npz').open('xb')as f:np.savez(f,**arrays)
        write(out/'ROWS.json',cached)
        ledger=[json.loads(x)for x in(out/'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        started=sum(x['kind']=='START'for x in ledger);completed=sum(x['kind']=='COMPLETE'for x in ledger)
        assert started==completed==192
        write(out/'ACTUAL.json',dict(status='V94_D8_96_FROZEN_BASE_AND_PREFIX_CACHE_COMPLETE_192_NOT_HEAD_TRAINING',rows=96,
            component_START=started,component_COMPLETE=completed,cache_SHA256=sha(out/'CACHE.npz'),row_manifest_SHA256=sha(out/'ROWS.json'),
            frozen_Control_provider_identity=model.identity,previous_actual_is_float64=True,Actor_command_slot_is_zero_until_architecture_selection=True,
            old_F7_cache_not_modified=True,new_optimizer_updates=0,new_physics_ticks=0))
        print(json.dumps(dict(status='D8_CACHE_COMPLETE',rows=96,components=192)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except BaseException as exc:
        out=a.root/'V93/D8_CACHE_02'
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),unknown_START_not_repeated=True,no_auto_retry=True))
        raise
