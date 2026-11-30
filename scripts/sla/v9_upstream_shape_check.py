"""Actual pinned upstream shape/partition inspection on Core CPU only.

No checkpoint tensors are restored and no model prediction/update occurs.
This does not qualify initialization, gradients or real H200 execution.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def run(root):
    import jax
    from flax import nnx,traverse_util
    import openpi.shared.nnx_utils as nx
    from openpi.models.pi0_align import Pi0Align
    from v9_model_paths import IO_BLOCKS,model_config
    if jax.default_backend()!='cpu':raise ValueError('CPU metadata inspection only')
    cfg=model_config()
    private=nnx.All(nnx.Param,lambda path,_:path[0]in IO_BLOCKS)
    trainable=nnx.All(nnx.Param,nnx.Not(cfg.model.get_freeze_filter()),nnx.Not(nx.PathRegex('.*img.*')))
    common=nnx.All(trainable,nnx.Not(private))
    def inspect(key):
        model=Pi0Align(cfg,rngs=nnx.Rngs(key))
        _,a,b,c=nnx.split(model,common,private,...)
        return dict(common=a,private=b,frozen=c)
    shapes=jax.eval_shape(inspect,jax.random.PRNGKey(529900));rows=[]
    for part,tree in shapes.items():
        for path,value in traverse_util.flatten_dict(tree.to_pure_dict()).items():
            rows.append(dict(part=part,path='/'.join(map(str,path)),shape=list(value.shape),dtype=str(value.dtype),parameters=int(np.prod(value.shape))))
    result=dict(status='PINNED_UPSTREAM_REAL_CPU_SHAPE_PARTITION_READBACK_ONLY',backend=jax.default_backend(),
        upstream='db09d6141f58b113261aaba840a835df5883c2cc',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        layers=rows,partitions={p:dict(leaves=sum(r['part']==p for r in rows),parameters=sum(r['parameters']for r in rows if r['part']==p))for p in shapes},
        active_VLM_LoRA_leaves=[r['path']for r in rows if r['part']=='common'and'lora'in r['path'].lower()],
        active_alignment_leaves=[r['path']for r in rows if r['part']=='common'and r['path'].startswith('align_projector/')],
        trainable_SigLIP_leaves=[r['path']for r in rows if r['part']!='frozen'and'img'in r['path']],
        official_checkpoint_tensors_loaded=False,model_predictions=0,optimizer_updates=0,physics_ticks=0,H200_qualified=False)
    if not result['active_VLM_LoRA_leaves']or not result['active_alignment_leaves']or result['trainable_SigLIP_leaves']:
        raise ValueError('Declared active/frozen path partition is not the real upstream graph')
    out=root/'P3_UPSTREAM_CPU_SHAPE_ACTUAL.json';out.open('x').write(json.dumps(result,indent=2)+'\n');print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
