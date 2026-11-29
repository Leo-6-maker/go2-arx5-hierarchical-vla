"""Real JAX CPU checks of V9 masking/aggregation/RNG; not full-model qualification."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from v9_math import BATCH,HORIZON,PEAK,canonical_actions,flow_inputs,fm_per_sample,combine_micro_gradients,clip_global,rates,slot_key,flow_randomness

def run(output):
 import jax
 import jax.numpy as jnp
 if jax.default_backend()!='cpu':raise ValueError('No GPU allocation in this CPU check')
 checks=[]
 def check(name,condition):
  if not bool(condition):raise AssertionError(name)
  checks.append(name)
 rng=np.random.default_rng(529900)
 for domain,h in HORIZON.items():
  a=jnp.asarray(rng.normal(size=(2,h,32)),jnp.float32);noise=jnp.asarray(rng.normal(size=a.shape),jnp.float32)
  support=np.ones((2,h),bool);support[1,h//2:]=False;mask=jnp.asarray(support);tau=jnp.asarray([.2,.8])
  poison=jnp.where(mask[...,None],a,jnp.full_like(a,1e8))
  x,u=flow_inputs(a,mask,noise,tau,xp=jnp);y,v=flow_inputs(poison,mask,noise,tau,xp=jnp)
  check(domain+'_invalid_label_poison_same_flow',np.array_equal(x,y)and np.array_equal(u,v))
  check(domain+'_all32_noise_retained',np.array_equal(np.asarray(x)[1,~support[1]],np.asarray(tau[:,None,None]*noise)[1,~support[1]]))
  # Mixing all action times makes this sensitive to uncanonicalized invalid labels.
  def loss(theta,labels):
   xx,uu=flow_inputs(labels,mask,noise,tau,xp=jnp)
   prediction=theta*(xx+jnp.mean(xx,axis=1,keepdims=True))
   return fm_per_sample(prediction,uu,mask,xp=jnp).mean()
  f=jax.value_and_grad(loss);l,g=f(jnp.asarray(.3),a);ll,gg=f(jnp.asarray(.3),poison)
  check(domain+'_invalid_poison_loss_and_gradient_identical',np.array_equal(l,ll)and np.array_equal(g,gg))
  check(domain+'_finite_nonzero_CPU_gradient',np.isfinite(g)and abs(float(g))>0)
  full_n,full_t=flow_randomness(529900,0,domain,range(BATCH[domain]))
  pieces=[flow_randomness(529900,0,domain,range(i,min(i+8,BATCH[domain])))for i in range(0,BATCH[domain],8)]
  check(domain+'_microbatch_independent_noise_tau',np.array_equal(full_n,jnp.concatenate([p[0]for p in pieces]))and np.array_equal(full_t,jnp.concatenate([p[1]for p in pieces])))
  other,_=flow_randomness(529901,0,domain,range(2));check(domain+'_independent_seed_changes_noise',not np.array_equal(full_n[:2],other))
 components=[]
 for i,(domain,count)in enumerate(BATCH.items()):
  for first in range(0,count,8):components.append((domain,min(8,count-first),dict(x=jnp.asarray([i+1.,2*(i+1.)]))))
 combined=combine_micro_gradients(components);expected=sum(count/128*np.asarray([i+1.,2*(i+1.)])for i,count in enumerate(BATCH.values()))
 check('domain_weight_once_sample_weight_once',np.array_equal(combined['x'],expected))
 clipped,norm,factor=clip_global(combined)
 check('clip_after_full128_aggregation',np.isclose(float(jnp.linalg.norm(clipped['x'])),1.)and float(norm)>1 and float(factor)<1)
 for i in(0,199,200,1999,3999):check('rate_finite_'+str(i),all(np.isfinite(v)and v>0 for v in rates(i).values()))
 check('first_update_one_over200_peak',all(np.isclose(rates(0)[k],PEAK[k]/200,rtol=1e-14,atol=0)for k in PEAK))
 check('update200_peak',rates(199)==PEAK)
 check('update4000_one_tenth_peak',all(np.isclose(rates(3999)[k],PEAK[k]*.1,atol=0,rtol=1e-14)for k in PEAK))
 check('C0_M0_same_RNG_stream',np.array_equal(slot_key(529900,3,'target','FM_noise',4),slot_key(529900,3,'target','FM_noise',4)))
 check('separate_dropout_augmentation_streams',not np.array_equal(slot_key(529900,3,'target','state_dropout',4),slot_key(529900,3,'target','augmentation',4)))
 value=dict(status='V9_ACTUAL_JAX_CPU_MATH_CHECKS_PASS',checks=checks,count=len(checks),jax_version=jax.__version__,
  backend=jax.default_backend(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  full_SLA_model_loaded=False,full_model_gradient_qualified=False,optimizer_updates=0,GPU_model_forwards=0,physics_ticks=0)
 output.parent.mkdir(parents=True,exist_ok=True);output.open('x').write(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(**vars(p.parse_args()))
