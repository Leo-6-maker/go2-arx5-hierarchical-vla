"""Reuse exact F6 caches/visits and qualify F7 math, labels and causal anchors on CPU."""
import argparse,hashlib,json,collections
from pathlib import Path
import numpy as np
from f7_bounded_decoder import numpy_decode,inverse_supported,jax_widths,CLOSED,OPEN,STROKE


def run(root):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out=root/'V93/F7_CPU_03';assert not out.exists();out.mkdir(mode=0o700,parents=True)
    cache=root/'F6/CACHE_02';receipt=json.loads((cache/'ACTUAL.json').read_bytes())
    assert sha(cache/'CACHE.npz')==receipt['cache_SHA256']and sha(cache/'ROWS.json')==receipt['row_manifest_SHA256']
    rows=json.loads((cache/'ROWS.json').read_bytes())
    with np.load(cache/'CACHE.npz',allow_pickle=False)as f:a={k:f[k]for k in f.files}
    inventory=root/'F4_PREVIOUS_COMMAND_INVENTORY_01';proof=json.loads((inventory/'ACTUAL.json').read_bytes())
    context=inventory/'CAUSAL_CONTEXT.private.json';assert sha(context)==proof['causal_context_SHA256']
    contexts={x['local_row']:x for x in json.loads(context.read_bytes())['rows']};previous=[]
    for r in rows:
        c=contexts[r['local_row']]
        assert all(c[k]==r[k]for k in ['episode','anchor','original_row','group'])
        assert abs(c['query_native_s']-.002*c['native_step'])<1e-7
        assert abs(c['query_native_s']-c['source_native_s']-.05)<1e-7
        previous.append(c['width_m'])
    previous=np.asarray(previous,np.float64)
    assert np.array_equal(previous.astype(np.float32),a['previous'])
    np.save(out/'PREVIOUS_ACTUAL64.npy',previous,allow_pickle=False)
    visits=root/'F6/HEAD_STATES_01/VISITS.jsonl'
    recorded=[json.loads(x)for x in visits.read_text().splitlines()if json.loads(x)['role']=='FORMAL'];assert len(recorded)==250
    choices={(g,f):np.asarray([i for i,r in enumerate(rows)if r['head_train']and r['group']==g and r['family']==f])
        for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']for f in ['F1','F2']}
    for step,r in enumerate(recorded):
        rng=np.random.default_rng(530610+step);indices=np.concatenate([rng.choice(x,8,replace=False)for x in choices.values()])
        assert r['step']==step and indices.tolist()==r['indices']
    inverse=inverse_supported(a['base'],previous,a['teacher'],a['mask'])
    np.save(out/'INVERSE_TEACHER_LOGITS.npy',inverse['logits'],allow_pickle=False)
    zero=numpy_decode(a['base'],previous,np.zeros((360,40)))
    rates=np.max(abs(np.diff(np.concatenate([previous[:,None],zero['width_m']],axis=-1),axis=-1))/.05)
    assert rates<=.04+1e-12 and zero['width_m'].min()>=CLOSED and zero['width_m'].max()<=OPEN
    assert np.array_equal(zero['physical_H40'][...,:9],a['base'][...,:9])
    feasible=np.all(abs(np.diff(np.concatenate([previous[:,None],CLOSED+STROKE*a['base'][...,9]],axis=-1),axis=-1))<=.002,axis=1)
    feasible &=np.all((CLOSED+STROKE*a['base'][...,9]>=CLOSED)&(CLOSED+STROKE*a['base'][...,9]<=OPEN),axis=1)
    assert np.array_equal(zero['physical_H40'][feasible],a['base'][feasible])
    # Math-only logits are fixtures, not head/provider component evaluations.
    h=np.random.default_rng(93).normal(size=(360,40))
    expected=numpy_decode(a['base'],previous,h)
    actual=np.asarray(jax_widths(CLOSED+STROKE*a['base'][...,9],previous,h))
    assert np.max(abs(actual-expected['width_m']))<1e-12
    gradient_checks={}
    for name,width,direction in [('open',OPEN,-1.),('closed',CLOSED,1.)]:
        b=np.full((1,40),width);p=np.array([width]);z=np.zeros((1,40),np.float32)
        grad=np.asarray(jax.grad(lambda x:jax_widths(b,p,x)[0,0].astype(jnp.float32))(jnp.asarray(z)))
        moved=np.asarray(jax_widths(b,p,z+direction*1e-3))
        assert grad[0,0]>0 and direction*(moved[0,0]-width)>0
        gradient_checks[name]=dict(initial_first_logit_derivative_m=float(grad[0,0]),
            inward_change_m=float(moved[0,0]-width))
    def masked_loss(z):
        y=jax_widths(np.full((1,40),.022),np.array([.022]),z)
        valid=jnp.arange(40)[None,:]<10
        target=jnp.where(valid,.02,jnp.nan)
        e=jnp.where(valid,y-target,0.)
        return jnp.sum(e*e).astype(jnp.float32)
    assert np.isfinite(np.asarray(jax.grad(masked_loss)(jnp.zeros((1,40),jnp.float32)))).all()
    # Original full scorer, same input packets and causal previous references.
    from v92_diag_eval import score
    scores=[];by_id={r['actor_id']:i for i,r in enumerate(rows)}
    for folder in ['F3_DIAG24_PACKETS','F5_EXTRA24_PACKETS']:
        d=root/folder;actors=json.loads((d/'ACTOR_MANIFEST.json').read_bytes())['packets']
        contexts24=json.loads((d/'SCORING_CONTEXT.private.json').read_bytes())['rows']
        for actor,c in zip(actors,contexts24,strict=True):
            with np.load(d/actor['file'],allow_pickle=False)as f:packet={k:f[k]for k in f.files}
            value=score(zero['physical_H40'][by_id[actor['id']]],packet,c,actor['previous_reference'])
            scores.append(dict(id=actor['id'],group=c['group'],original_metrics=value))
    result=dict(status='F7_EXACT_F6_CACHE360_CAUSAL_ANCHOR_SAMPLER250_INVERSE_AND_BOUNDED_DECODER_CPU_PASS',
        cache_rows=360,training_rows=282,teacher_supported_points=inverse['valid_points'],
        supported_inverse_max_error_m=inverse['maximum_supported_error_m'],original_F6_all250_saved_batches_exact=True,
        causal_context_SHA256=sha(context),previous_actual64_SHA256=sha(out/'PREVIOUS_ACTUAL64.npy'),
        teacher_inverse_logits_SHA256=sha(out/'INVERSE_TEACHER_LOGITS.npy'),
        already_feasible_base_rows_bitwise_zero_identity=int(feasible.sum()),
        zero_decoder_max_reference_rate_m_s=float(rates),zero_decoder_width_range_m=[float(zero['width_m'].min()),float(zero['width_m'].max())],
        full_nonjaw_bitwise_preserved=True,CPU_numpy_JAX64_decoder_max_difference_m=float(np.max(abs(actual-expected['width_m']))),
        inward_endpoint_gradient=gradient_checks,masked_nan_gradient_finite=True,
        zero_decoder_original48_scores=scores,
        raw_projection_distortion_peak_mm=float(1000*zero['base_projection_m'].max()),
        frozen_Control_component_unchanged=True,new_model_component_calls=0,new_optimizer_updates=0,new_physics_ticks=0,
        formal250_and_offline180_allocation='NOT_YET_GRANTED',F7_B_not_started=True)
    (out/'ACTUAL.json').open('x').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='zero_decoder_original48_scores'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
