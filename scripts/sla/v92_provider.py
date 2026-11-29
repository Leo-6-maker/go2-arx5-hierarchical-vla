"""Ordinary RGB/state SLA-base target-only H40 provider.

Loads only raw trained parameters + frozen model arrays + pinned tokenizer /
statistics. No optimizer, training reader, spatial teacher, future state, GT,
phase, control compensation or gripper-output repair. Original gate/receiver
owns safety and physical reference conversion after this raw output.
"""
import hashlib,json,pickle
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha

def actor_observation(state10,images,prompt,T_policy_from_mount,statistics,tokenizer,resize):
    """The single deployment input path, also checked against sealed real rows."""
    from go2arx5_vla.sla_adapter.codec_v1 import pad32
    from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
    from go2arx5_vla.sla_adapter.dataset_v1 import images224
    from go2arx5_vla.sla_adapter.model_v1 import observation
    codec=GripLogitCodec(T_policy_from_mount)
    dummy=np.broadcast_to(np.asarray(state10),(40,10)).copy();dummy[:,9]=.5
    state,_=codec.encode(state10,dummy)
    item=images224(images,resize)
    item.update(state=pad32(statistics['state'].normalize(state)).astype(np.float32),
        actions=np.zeros((40,32),np.float32),prompt=prompt)
    obs,_=observation(item,tokenizer,drop_state=False)
    return obs,codec

class Provider:
    def __init__(self,checkpoint,*,inference_sha256,statistics,statistics_sha256,tokenizer,tokenizer_sha256,stream_arrays=False):
        import jax
        from flax import nnx
        from openpi.models import pi0
        from openpi_client.image_tools import resize_with_pad
        from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
        from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
        from v91_sla_single_task import config
        root=Path(checkpoint);manifest=root/'INFERENCE.json'
        if sha(manifest)!=inference_sha256:raise ValueError('EXACT_RAW_INFERENCE_MANIFEST_REQUIRED')
        spec=json.loads(manifest.read_bytes())
        if not spec['raw_parameters']or spec['optimizer_required']or spec['training_dataset_required']or spec['EMA_loaded']:
            raise ValueError('RAW_INFERENCE_ONLY_CONTRACT_REQUIRED')
        if len(jax.devices())!=1 or jax.default_backend()!='gpu':raise ValueError('ONE_REAL_CUDA_DEVICE_REQUIRED')
        if sha(root/'inference_tree.pkl')!=spec['tree_sha256']:raise ValueError('INFERENCE_TREE_METADATA_CHANGED')
        with(root/'inference_tree.pkl').open('rb')as f:definition=pickle.load(f)
        leaves=[]
        for r in spec['members']:
            if r['root_role']not in('parameters','frozen'):raise ValueError('OPTIMIZER_OR_EMA_MUST_NOT_ENTER_PROVIDER')
            p=root/r['file']
            if not p.resolve().is_relative_to(root.resolve())or sha(p)!=r['sha256']:raise ValueError('INFERENCE_MODEL_ARRAY_CHANGED')
            value=np.load(p,allow_pickle=False,mmap_mode='r'if stream_arrays else None)
            if str(value.dtype)!=r['dtype']:
                dtype=np.dtype(r['dtype'])
                if value.dtype.kind!='V'or value.dtype.itemsize!=dtype.itemsize:raise ValueError('UNREGISTERED_ARRAY_DTYPE')
                value=value.view(dtype)
            if list(value.shape)!=r['shape']:raise ValueError('MODEL_SHAPE_CHANGED')
            device_value=jax.device_put(value)
            if stream_arrays:
                # Finish the immutable copy before admitting another array;
                # host residency changes, model values and math do not.
                jax.block_until_ready(device_value)
                mapping=getattr(value,'_mmap',None)
                if mapping is not None:mapping.close()
            leaves.append(device_value)
            del value
        self.active,self.frozen=jax.tree.unflatten(definition,leaves)
        box={}
        def shape(key):
            m=pi0.Pi0(config(),rngs=nnx.Rngs(key));g,s=nnx.split(m);box['graph']=g;return s
        jax.eval_shape(shape,jax.random.PRNGKey(529910));graph=box['graph']
        if sha(Path(statistics))!=statistics_sha256 or sha(Path(tokenizer))!=tokenizer_sha256:raise ValueError('TRAIN_DEPLOY_ASSET_BINDING_CHANGED')
        stats=json.loads(Path(statistics).read_bytes())
        if stats['schema']!='V91_BLUE_HOLD20_TRAIN_ONLY_STATISTICS':raise ValueError('FIXED20_TRAIN_ONLY_QUANTILES_REQUIRED')
        self.statistics={k:Quantiles(v['q01'],v['q99'])for k,v in stats['roles'].items()}
        self.tokenizer=Tokenizer(tokenizer);self.resize=resize_with_pad
        self.infer=jax.jit(lambda active,frozen,obs,noise:nnx.merge(graph,active['expert'],active['io'],active['vlm_lora'],frozen).sample_actions(jax.random.PRNGKey(0),obs,num_steps=10,noise=noise))
        self.identity=dict(checkpoint=str(root),step=spec['step'],inference_sha256=inference_sha256,statistics_sha256=statistics_sha256,
            tokenizer_sha256=tokenizer_sha256,raw=True,optimizer_loaded=False,training_reader_loaded=False,teacher_loaded=False,
            H40=40,P10=10,command_dt_s=.05,model_source='OFFICIAL_SLA_BASE_TARGET_ONLY')
        self.identity['array_loader']='MMAP_SEQUENTIAL_SYNCHRONOUS_H2D'if stream_arrays else'ORIGINAL_NUMPY_ARRAYS'

    def predict(self,state10,images,prompt,T_policy_from_mount,*,noise_id,previous_reference):
        import jax
        from go2arx5_vla.sla_adapter.codec_v1 import pad32
        from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context,label_margin_report,VERSION
        previous_command_context(previous_reference)
        obs,codec=actor_observation(state10,images,prompt,T_policy_from_mount,self.statistics,self.tokenizer,self.resize)
        noise=jax.random.normal(jax.random.PRNGKey(2026111200+noise_id),(1,40,32))
        normalized=np.asarray(self.infer(self.active,self.frozen,obs,noise))
        if normalized.shape!=(1,40,32)or not np.isfinite(normalized).all():raise ValueError('FINITE_FULL_H40_REQUIRED')
        physical=codec.decode(state10,pad32(self.statistics['actions'].unnormalize(normalized[0,:,:7])))
        return dict(normalized=normalized,physical_H40=physical,codec=VERSION,raw_before_endpoint_basis=True,
            state_token_dropout=False,teacher_calls=0,optimizer_updates=0,previous_reference_required=True,
            actual_noise_sha256=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),
            G7_gripper_speed=label_margin_report(physical,previous_reference),provider_identity=self.identity)
