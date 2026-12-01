"""Frozen F7-B diagnostic Provider for the prelocked V95 TRAIN-only role.

This composes the already-qualified Control provider/prefix/head path. It does
not install references, advance physics, or claim A_FAST/A_GATE eligibility.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def append(path,row):
    import os,time
    with path.open('a')as f:
        f.write(json.dumps(dict(epoch=time.time(),**row))+'\n');f.flush();os.fsync(f.fileno())


class Provider:
    def __init__(self,root,role,ledger):
        import jax
        from flax import nnx
        from openpi.models import pi0
        from v91_sla_single_task import config
        from v92_provider import Provider as Frozen
        from f6_gripper_head import make_prefix_extractor
        from f6_head_train import restore
        import f7_bounded_decoder as head
        self.root=Path(root);self.role=role;self.ledger=Path(ledger);self.requests=0;self.calls=0
        self.head=head;self.append=append
        assert role['behavior']['name']=='F7_B250_DIAGNOSTIC'and role['behavior']['optimizer_during_collection']==0
        grant_path=Path(role['actual_grant']['path'])
        assert sha(grant_path)==role['actual_grant']['sha256']
        grant=json.loads(grant_path.read_bytes())
        assert grant['actual_grant']and grant['plan_SHA']=='0d3bc20e6db191fcd80bad64043fe3ad87a4275c'
        assert {k:role['caps'][k]for k in ['requests','components']}=={k:grant['D0_caps'][k]for k in ['requests','components']}and role['caps']['requests']==480 and role['caps']['components']==1440
        assert jax.default_backend()=='gpu'and not jax.config.jax_enable_x64
        for key in ['Control_complete','Control_inference','head_binding','head_complete']:
            p=Path(role['behavior'][key]['path']);assert sha(p)==role['behavior'][key]['sha256']
        assert sha(Path(head.__file__))==role['behavior']['decoder_SHA256']
        checkpoint=Path(role['behavior']['Control_inference']['path']).parent
        assets=self.root/'F0/PACKAGE';transfer=json.loads((checkpoint/'TRANSFER_ACTUAL.json').read_bytes())
        self.base=Frozen(checkpoint,inference_sha256=transfer['inference_sha256'],statistics=assets/'STATISTICS.json',
                         statistics_sha256=sha(assets/'STATISTICS.json'),tokenizer=assets/'tokenizer.model',
                         tokenizer_sha256=sha(assets/'tokenizer.model'),stream_arrays=True)
        box={}
        def shape(key):
            model=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(model);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));self.prefix=make_prefix_extractor(box['graph'])
        states=Path(role['behavior']['head_binding']['path']).parent
        (self.parameters,_),step=restore(states/'STEP0250',sha(states/'BINDING.json'));assert step==250
        self.identity=dict(behavior='F7_B250_TRAIN_ONLY_DIAGNOSTIC',Control=self.base.identity,
                           head_binding_SHA256=sha(states/'BINDING.json'),head_complete_SHA256=sha(states/'STEP0250/COMPLETE.json'),
                           decoder_SHA256=sha(Path(head.__file__)),old_scientific_gates='NEGATIVE',
                           A_FAST_or_A_GATE_admitted=False,no_optimizer_during_collection=True)

    @property
    def infer(self):
        return self.base.infer

    @infer.setter
    def infer(self,value):
        self.base.infer=value

    def charge(self,kind,component,request,**extra):
        if kind=='START':
            assert self.calls<self.role['caps']['components'];self.calls+=1
        self.append(self.ledger,dict(kind=kind,component=component,request=request,**extra))

    def predict(self,state10,images,prompt,T_policy_from_mount,*,noise_id,previous_reference):
        import jax
        from v92_provider import actor_observation
        from f6_gripper_head import features
        from go2arx5_vla.sla_adapter.dense_g7_v6 import label_margin_report
        assert self.requests<self.role['caps']['requests'];self.requests+=1;n=self.requests
        # Original native request carries the actual PRNG key. Control's qualified
        # interface takes a logical offset; map only the integer argument so the
        # actual frozen-network noise stays exactly the prelocked native key.
        self.charge('START','BASE_CONTROL250',n,actual_native_noise_id=int(noise_id))
        result=self.base.predict(state10,images,prompt,T_policy_from_mount,
                                 noise_id=int(noise_id)-2026111200,previous_reference=previous_reference)
        self.charge('COMPLETE','BASE_CONTROL250',n,actual_noise_SHA256=result['actual_noise_sha256'])
        obs,_=actor_observation(state10,images,prompt,T_policy_from_mount,self.base.statistics,self.base.tokenizer,self.base.resize)
        self.charge('START','PREFIX_CONTROL250',n)
        prefix=np.asarray(self.prefix(self.base.active,self.base.frozen,obs));assert prefix.shape==(1,2048)and np.isfinite(prefix).all()
        self.charge('COMPLETE','PREFIX_CONTROL250',n)
        normalized=np.asarray(result['normalized']);assert normalized.shape==(1,40,32)
        x=np.array(features(prefix,normalized,obs.state[...,:7],np.zeros((1,1),np.float32)),copy=True)
        x[:,-1]=np.float32((previous_reference['width_m']-.022)/.020)
        self.charge('START','HEAD_F7_B250',n)
        logits=np.asarray(self.head.head_logits(self.parameters,x));raw=result['physical_H40']
        output=self.head.numpy_decode(raw[None],np.array([previous_reference['width_m']],np.float64),logits)['physical_H40'][0]
        assert np.array_equal(output[:,:9],raw[:,:9])and np.isfinite(output).all()
        self.charge('COMPLETE','HEAD_F7_B250',n,physical_H40_SHA256=hashlib.sha256(output.tobytes()).hexdigest())
        from v95_neural_intermediate_archive import save
        save(self.ledger.parent/'NEURAL_INTERMEDIATES',n,prefix=prefix,x=x,normalized=normalized,raw=raw,
             physical=output,logits=logits,previous=previous_reference['width_m'],noise_id=int(noise_id),identity=self.identity)
        return dict(result,physical_H40=output,G7_gripper_speed=label_margin_report(output,previous_reference),
                    diagnostic_component_identity=self.identity,no_native_install_or_step_in_provider=True)
