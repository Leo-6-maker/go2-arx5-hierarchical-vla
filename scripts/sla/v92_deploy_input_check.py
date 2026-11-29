"""Check real raw RGB/state deployment inputs against sealed F0 diagnostic rows.

CPU only: no network model, physics, optimizer, new whole-dataset scan or
privileged actor fields. The checked path is the actual provider input path.
"""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write

def run(root):
    from v71_c1_combined_reader import build
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context
    from openpi_client.image_tools import resize_with_pad
    from openpi.models.model import Observation
    from v92_provider import actor_observation
    import jax
    assert jax.default_backend()=='cpu'
    out=root/'CPU_DEPLOY_INPUT24_R2';out.mkdir(mode=0o700)
    folder=root/'F0/PACKAGE';context=root/'F3_DIAG24_CONTEXT_R2/CONTEXT.private.json'
    data=json.loads(context.read_bytes());target,*_=build(WORK)
    stats=json.loads((folder/'STATISTICS.json').read_bytes())
    quantiles={k:Quantiles(v['q01'],v['q99'])for k,v in stats['roles'].items()}
    tokenizer=Tokenizer(str(folder/'tokenizer.model'))
    sealed={p.stem:np.load(p,mmap_mode='r',allow_pickle=False)for p in folder.glob('*.npy')}
    image_slots=json.loads((folder/'IMAGES.json').read_bytes())['slots']
    checked=[]
    for row in data['rows']:
        reader,index=target,row['original_row']
        while hasattr(reader,'member'):reader,index=reader.member(index)
        state,_,images,prompt=reader.raw(index)
        assert prompt==row['language'] and np.max(np.abs(state-np.asarray(row['state_eef10'])))<1e-7
        previous_command_context(row['previous_confirmed_command'])
        obs,_=actor_observation(state,images,prompt,row['T_policy_from_mount'],quantiles,tokenizer,resize_with_pad)
        i=row['local_row']
        # F0 stores pre-Observation uint8. Compare after the SAME pinned
        # uint8→float conversion, including the masked zero image becoming-1.
        expected=Observation.from_dict(dict(
            image={k:(np.asarray(sealed[k][i])if v['active']else np.full(v['shape'],v['constant'],v['dtype']))[None]for k,v in image_slots.items()},
            image_mask={k:np.array([v['active']])for k,v in image_slots.items()},
            image_padding_mask={k:(np.asarray(sealed[k+'_padding'][i])if v['active']else np.zeros((224,224),bool))[None]for k,v in image_slots.items()},
            state=sealed['state'][i:i+1],tokenized_prompt=sealed['tokens'][0,i:i+1],tokenized_prompt_mask=sealed['token_masks'][0,i:i+1]))
        state_error=float(np.max(np.abs(np.asarray(obs.state)-np.asarray(expected.state))))
        checks=dict(state_max_abs=state_error,tokens=np.array_equal(np.asarray(obs.tokenized_prompt)[0],sealed['tokens'][0,i]),
            token_mask=np.array_equal(np.asarray(obs.tokenized_prompt_mask)[0],sealed['token_masks'][0,i]))
        for key,value in obs.images.items():
            checks[key+'_active_mask']=np.array_equal(np.asarray(obs.image_masks[key]),np.asarray(expected.image_masks[key]))
            checks[key+'_RGB']=np.array_equal(np.asarray(value),np.asarray(expected.images[key]))
            checks[key+'_padding']=np.array_equal(np.asarray(obs.image_padding_mask[key]),np.asarray(expected.image_padding_mask[key]))
        checked.append(dict(local_row=i,episode=row['episode'],anchor=row['anchor'],checks=checks))
    write(out/'ACTUAL.json',dict(status='REAL24_DEPLOYMENT_INPUT_PARITY_PASS'if all(r['checks']['state_max_abs']<1e-6 and all(v for k,v in r['checks'].items()if k!='state_max_abs')for r in checked)else'REAL24_DEPLOYMENT_INPUT_PARITY_FAIL',
        rows=checked,context_sha256=sha(context),provider_sha256=sha(Path(__file__).with_name('v92_provider.py')),
        original_RGB256_read=True,pinned_uint8_to_float_conversion_on_both_sides=True,
        prior_harness_failure='R1_COMPARED_POST_OBSERVATION_FLOAT_TO_PRE_OBSERVATION_UINT8; PROVIDER_UNCHANGED',
        new_full8245_scan=False,neural_model_calls=0,optimizer_updates=0,physics_ticks=0))
    result=json.loads((out/'ACTUAL.json').read_bytes());print(result['status'],flush=True)
    assert result['status']=='REAL24_DEPLOYMENT_INPUT_PARITY_PASS'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
