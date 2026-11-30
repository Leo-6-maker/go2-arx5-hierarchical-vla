"""Actual new extra24 provider inputs vs original FM tensors and progress labels."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write


def run(root):
    import jax
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    from openpi_client.image_tools import resize_with_pad
    from openpi.models.model import Observation
    from v92_provider import actor_observation
    from v92_progress import load_aux
    assert jax.default_backend()=='cpu'
    folder=root/'F0/PACKAGE';source=root/'F5_EXTRA24_PACKETS';proof=root/'F5_PROGRESS_DATA/ACTUAL.json'
    roster=json.loads(proof.read_bytes())['extra24'];actors=json.loads((source/'ACTOR_MANIFEST.json').read_bytes())['packets']
    contexts=json.loads((source/'SCORING_CONTEXT.private.json').read_bytes())['rows']
    stats=json.loads((folder/'STATISTICS.json').read_bytes());quantiles={k:Quantiles(v['q01'],v['q99'])for k,v in stats['roles'].items()}
    tokenizer=Tokenizer(str(folder/'tokenizer.model'));slots=json.loads((folder/'IMAGES.json').read_bytes())['slots']
    arrays={p.stem:np.load(p,allow_pickle=False,mmap_mode='r')for p in folder.glob('*.npy')};aux=load_aux(root);checks=[]
    for row,actor,context in zip(roster,actors,contexts,strict=True):
        i=row['local_row'];path=source/actor['file'];assert sha(path)==actor['sha256']
        with np.load(path,allow_pickle=False)as f:packet={k:f[k]for k in f.files}
        obs,_=actor_observation(packet['state_eef10'],[packet['body_rgb'],packet['wrist_rgb']],actor['prompt'],packet['T_policy_from_mount'],quantiles,tokenizer,resize_with_pad)
        expected=Observation.from_dict(dict(
            image={k:(np.asarray(arrays[k][i])if v['active']else np.full(v['shape'],v['constant'],v['dtype']))[None]for k,v in slots.items()},
            image_mask={k:np.array([v['active']])for k,v in slots.items()},
            image_padding_mask={k:(np.asarray(arrays[k+'_padding'][i])if v['active']else np.zeros((224,224),bool))[None]for k,v in slots.items()},
            state=arrays['state'][i:i+1],tokenized_prompt=arrays['tokens'][0,i:i+1],tokenized_prompt_mask=arrays['token_masks'][0,i:i+1]))
        state=float(np.max(abs(np.asarray(obs.state)-np.asarray(expected.state))));assert state<1e-6
        for name in ('tokenized_prompt','tokenized_prompt_mask'):assert np.array_equal(np.asarray(getattr(obs,name)),np.asarray(getattr(expected,name)))
        for name in ('images','image_masks','image_padding_mask'):
            for k,v in getattr(obs,name).items():assert np.array_equal(np.asarray(v),np.asarray(getattr(expected,name)[k]))
        previous=np.float32(actor['previous_reference']['width_m']);assert previous==aux['PREVIOUS_WIDTH'][i]
        teacher=.002+.040*float(context['teacher_corrected_nominal'][9][9]);error=abs(teacher-float(aux['TEACHER_ENDPOINT'][i]));assert error<1e-7
        checks.append(dict(id=actor['id'],local_row=i,state_max_abs=state,RGB_masks_tokens_padding_exact=True,
            actual_consumed_previous_float32_exact=True,teacher_endpoint_error_m=error,original_support=int(sum(context['support_mask']))))
    out=root/'F5_EXTRA24_INPUT_AND_LABEL_CPU_ACTUAL.json';assert not out.exists()
    write(out,dict(status='F5_EXTRA24_RAW_PROVIDER_INPUTS_AND_PHYSICAL_P10_LABELS_MATCH_ORIGINAL_FM_AND_CONSUMPTION',
        checks=checks,provider_SHA256=sha(Path(__import__('v92_provider').__file__)),source_SHA256=sha(Path(__file__)),
        roster_SHA256=sha(proof),actor_manifest_SHA256=sha(source/'ACTOR_MANIFEST.json'),
        original_uint8_to_float_masks_and_tokenizer_used=True,no_new_actor_condition=True,model_calls=0,optimizer_updates=0,physics_ticks=0))
    print('F5_EXTRA24_ACTUAL_PROVIDER_AND_PROGRESS_LABEL_PARITY_PASS',len(checks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
