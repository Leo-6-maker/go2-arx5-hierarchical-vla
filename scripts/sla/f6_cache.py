"""Allocated frozen Control samples plus separate prefix passes, exact per-component ledger."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha, write
from v92_diag_eval import GPU, LOCK, append


def canonical(data, index):
    from openpi.models.model import Observation
    arrays, images = data
    rgb={};padding={};mask={}
    for name, info in images.items():
        rgb[name]=np.asarray(arrays[name][index])[None] if info['active'] else np.full((1,*info['shape']),info['constant'],dtype=info['dtype'])
        padding[name]=np.asarray(arrays[name+'_padding'][index])[None] if info['active'] else np.zeros((1,224,224),bool)
        mask[name]=np.asarray([info['active']],bool)
    return Observation.from_dict(dict(image=rgb,image_mask=mask,image_padding_mask=padding,
        state=np.asarray(arrays['state'][index])[None],tokenized_prompt=np.asarray(arrays['tokens'][0,index])[None],
        tokenized_prompt_mask=np.asarray(arrays['token_masks'][0,index])[None]))


def canonical_data(root):
    folder=root/'F0/PACKAGE'
    return ({p.stem:np.load(p,mmap_mode='r',allow_pickle=False)for p in folder.glob('*.npy')},
            json.loads((folder/'IMAGES.json').read_bytes())['slots'])


def observation_parity(root):
    import jax
    from v92_provider import actor_observation
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    from openpi_client.image_tools import resize_with_pad
    folder=root/'F6/PACKETS_02';data=canonical_data(root)
    actors=json.loads((folder/'ACTORS.json').read_bytes())['rows'];contexts=json.loads((folder/'CONTEXT.private.json').read_bytes())['rows']
    stats={k:Quantiles(v['q01'],v['q99'])for k,v in json.loads((root/'F0/PACKAGE/STATISTICS.json').read_bytes())['roles'].items()}
    tokenizer=Tokenizer(root/'F0/PACKAGE/tokenizer.model');checked=0
    for a,c in zip(actors,contexts,strict=True):
        if not a['reuse_base']:continue
        with np.load(a['reuse_base']['original_packet'],allow_pickle=False)as f:v={k:f[k]for k in f.files}
        obs,_=actor_observation(v['state_eef10'],[v['body_rgb'],v['wrist_rgb']],a['prompt'],v['T_policy_from_mount'],stats,tokenizer,resize_with_pad)
        canon=canonical(data,c['local_row'])
        assert all(np.array_equal(np.asarray(x),np.asarray(y))for x,y in zip(jax.tree.leaves(obs),jax.tree.leaves(canon),strict=True)),a['id']
        checked+=1
    assert checked==48
    write(root/'F6/F6_CANONICAL_OBSERVATION_PARITY_CPU_ACTUAL.json',dict(status='F6_ALL48_OLD_ACTOR_OBSERVATIONS_BITWISE_MATCH_CANONICAL_F0_INPUTS',checked=48,no_RGB256_upsampling=True,original_infer_function_unchanged=True,SLA_calls=0,optimizer_updates=0))


def run(root):
    import jax
    from flax import nnx
    from openpi.models import pi0
    from v91_sla_single_task import config
    from v92_provider import Provider, actor_observation
    from v92_shared_resource import check
    from scripts.pi0292.durable import OwnerLock
    from contextlib import closing
    from f6_gripper_head import make_prefix_extractor, features
    scope = root / 'F6'; packets = scope / 'PACKETS_02'
    grant = json.loads((scope / 'F6_A_USER_ALLOCATION_ACTUAL.json').read_bytes())
    assert grant['new_offline_component_calls_max'] == 900 and grant['formal_head_updates_max'] == 250
    actors = json.loads((packets / 'ACTORS.json').read_bytes())['rows']
    contexts = json.loads((packets / 'CONTEXT.private.json').read_bytes())['rows']; assert len(actors) == len(contexts) == 360
    assert json.loads((scope/'F6_CANONICAL_OBSERVATION_PARITY_CPU_ACTUAL.json').read_bytes())['checked']==48
    data=canonical_data(root)
    out = scope / 'CACHE_02'; assert not out.exists()
    with closing(OwnerLock(LOCK)):
        resource = check(root, GPU, Path(__import__('v92_provider').__file__))
        assert jax.default_backend() == 'gpu' and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
        out.mkdir(mode=0o700); write(out / 'INTENT.json', dict(resources=resource, grant_SHA256=sha(scope / 'F6_A_USER_ALLOCATION_ACTUAL.json'), max_components=720))
        checkpoint = root / 'F4_CONTROL_STEP0250_STAGING'
        assert sha(checkpoint / 'SOURCE_COMPLETE.json') == '1dee5c67ae7733517464279ba3e0e86cfd281fa49663b0bf0ae5a4cdeda46f48'
        transfer = json.loads((checkpoint / 'TRANSFER_ACTUAL.json').read_bytes()); assets = root / 'F0/PACKAGE'
        model = Provider(checkpoint, inference_sha256=transfer['inference_sha256'], statistics=assets / 'STATISTICS.json',
            statistics_sha256=sha(assets / 'STATISTICS.json'), tokenizer=assets / 'tokenizer.model', tokenizer_sha256=sha(assets / 'tokenizer.model'), stream_arrays=True)
        box = {}
        def shape(key):
            policy = pi0.Pi0(config(), rngs=nnx.Rngs(key)); g, s = nnx.split(policy); box['graph'] = g; return s
        jax.eval_shape(shape, jax.random.PRNGKey(529910))
        prefix = make_prefix_extractor(box['graph']); records = []; cache = []; start = time.monotonic()
        for actor, context in zip(actors, contexts, strict=True):
            assert actor['id'] == context['actor_id']; packet = packets / actor['file']; assert sha(packet) == actor['SHA256']
            with np.load(packet, allow_pickle=False) as f: values = {k: f[k] for k in f.files}
            images = [values['body_rgb'], values['wrist_rgb']]; state = values['state_eef10']; transform = values['T_policy_from_mount']
            reuse = actor['reuse_base']
            obs=canonical(data,context['local_row'])
            from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
            from go2arx5_vla.sla_adapter.codec_v1 import pad32
            codec=GripLogitCodec(transform)
            if reuse:
                assert sha(Path(reuse['path'])) == reuse['SHA256']
                with np.load(reuse['path'], allow_pickle=False) as f: normalized = f['normalized']; base = f['physical_H40']
                noise = jax.random.normal(jax.random.PRNGKey(2026111200 + actor['noise_id']), (1, 40, 32))
                import hashlib
                assert hashlib.sha256(np.asarray(noise).tobytes()).hexdigest() == reuse['actual_noise_SHA256']
            else:
                append(out / 'COMPONENT_CALLS.jsonl', dict(kind='START', component='BASE', id=actor['id']))
                noise=jax.random.normal(jax.random.PRNGKey(2026111200+actor['noise_id']),(1,40,32))
                normalized=np.asarray(model.infer(model.active,model.frozen,obs,noise))
                assert normalized.shape==(1,40,32)and np.isfinite(normalized).all()
                base=codec.decode(state,pad32(model.statistics['actions'].unnormalize(normalized[0,:,:7])))
                import hashlib
                append(out / 'COMPONENT_CALLS.jsonl', dict(kind='COMPLETE', component='BASE', id=actor['id'], actual_noise_SHA256=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest()))
            append(out / 'COMPONENT_CALLS.jsonl', dict(kind='START', component='PREFIX', id=actor['id']))
            h = np.asarray(prefix(model.active, model.frozen, obs)); assert h.shape == (1, 2048) and np.isfinite(h).all()
            append(out / 'COMPONENT_CALLS.jsonl', dict(kind='COMPLETE', component='PREFIX', id=actor['id']))
            x = np.asarray(features(h, normalized, obs.state[..., :7], np.zeros((1, 1), np.float32)))[0]
            path = out / (actor['id'] + '.npz')
            with path.open('xb') as f:
                np.savez(f, x=x, base=base, teacher=np.asarray(context['teacher_width_m'], np.float32), mask=np.asarray(context['support_mask'], bool),
                    previous=np.asarray(context['previous_width_m'], np.float32))
            cache.append(dict(context, file=path.name, SHA256=sha(path)))
            print('F6_CACHE_ROW', actor['id'], len(cache), 'REUSED' if reuse else 'BASE_NEW', flush=True)
        arrays = {}
        for name in ('x', 'base', 'teacher', 'mask', 'previous'):
            arrays[name] = np.stack([np.load(out / x['file'], allow_pickle=False)[name] for x in cache])
        with (out / 'CACHE.npz').open('xb') as f: np.savez(f, **arrays)
        write(out / 'ROWS.json', cache)
        ledger = [json.loads(x) for x in (out / 'COMPONENT_CALLS.jsonl').read_text().splitlines()]
        completed = sum(x['kind'] == 'COMPLETE' for x in ledger); started = sum(x['kind'] == 'START' for x in ledger)
        assert started == completed <= 720
        write(out / 'ACTUAL.json', dict(status='F6_360_FROZEN_COMPONENT_FEATURE_AND_ACTION_CACHE_COMPLETE_NOT_TRAINING',
            rows=360, component_START=started, component_COMPLETE=completed, full_base_generations=sum(x['kind']=='COMPLETE'and x['component']=='BASE'for x in ledger),
            prefix_passes=360, reused_base48=sum(x['reuse_base'] is not None for x in actors),
            cache_SHA256=sha(out / 'CACHE.npz'), row_manifest_SHA256=sha(out / 'ROWS.json'),
            frozen_Control_provider_identity=model.identity, seconds=time.monotonic()-start, formal_updates=0, physics_ticks=0))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    args=p.parse_args()
    try: run(args.root)
    except BaseException as exc:
        out=args.root/'F6/CACHE_02'
        if out.exists(): write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),unknown_START_not_repeated=True))
        raise
