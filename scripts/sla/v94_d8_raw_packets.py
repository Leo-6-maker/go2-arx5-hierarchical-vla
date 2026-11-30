"""Recover real raw256 pixels and prove exact locked224 preprocessing; no upsampling or gate change."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.open('x').write(json.dumps(v,indent=2)+'\n')


def run(root):
    import jax
    from scipy.spatial.transform import Rotation
    from openpi_client.image_tools import resize_with_pad
    from v91_runtime_audit import WORK
    from v71_c1_combined_reader import build
    from v92_provider import actor_observation
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles,pad32
    from go2arx5_vla.sla_adapter.dataset_v1 import images224
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer,observation
    from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
    from scripts.pi0292.eval_contract import matrix10
    assert os.getuid()==2009 and jax.default_backend()=='cpu'
    old=root/'V93/D8_PACKETS_01';proof=json.loads((old/'ACTUAL.json').read_bytes())
    assert sha(old/'ACTORS.json')==proof['actor_manifest_SHA256']and sha(old/'CONTEXT.private.json')==proof['context_SHA256']
    actors=json.loads((old/'ACTORS.json').read_bytes())['rows'];contexts=json.loads((old/'CONTEXT.private.json').read_bytes())['rows']
    assert len(actors)==len(contexts)==96
    reconciled=root/'V93/D8_CACHE_01/PREVALIDATION_RECONCILED_ACTUAL.json'
    assert json.loads(reconciled.read_bytes())['actual_neural_forwards']==0
    target,*_=build(WORK)
    assets=root/'F0/PACKAGE';stats=json.loads((assets/'STATISTICS.json').read_bytes())
    quant={k:Quantiles(v['q01'],v['q99'])for k,v in stats['roles'].items()};tokenizer=Tokenizer(assets/'tokenizer.model')
    numeric=root.parent/'sla-v9-base-multisource-20261129-01/P2_TARGET_NUMERIC_RECOVERY'
    numeric_proof=json.loads((numeric/'ACTUAL.json').read_bytes());assert sha(numeric/'NUMERIC.npz')==numeric_proof['numeric_sha256']
    with np.load(numeric/'NUMERIC.npz',allow_pickle=False)as f:actions7=f['actions7']
    out=root/'V93/D8_PACKETS_02';assert not out.exists();out.mkdir(mode=0o700)
    new=[];scoring=[];captures={}
    for actor,c in zip(actors,contexts,strict=True):
        p=old/actor['file'];assert sha(p)==actor['SHA256']
        with np.load(p,allow_pickle=False)as f:v={k:f[k]for k in f.files}
        reader,i=target,int(c['original_combined_row'])
        while hasattr(reader,'member'):reader,i=reader.member(i)
        observed,_,images,prompt=reader.raw(i)
        assert np.max(abs(observed-v['state_eef10']))<1e-7 and prompt==actor['prompt']
        assert all(a.dtype==np.uint8 and a.shape==(256,256,3)for a in images)
        canonical=images224(images,resize_with_pad)
        assert np.array_equal(canonical['image']['base_0_rgb'],v['body_rgb'])
        assert np.array_equal(canonical['image']['left_wrist_0_rgb'],v['wrist_rgb'])
        deployed,codec=actor_observation(v['state_eef10'],images,prompt,v['T_policy_from_mount'],quant,tokenizer,resize_with_pad)
        # Construct the intended locked224 Observation independently of the
        # raw256 Provider guard, using the unchanged codec/tokens and pixels.
        expected={k:dict(x)if isinstance(x,dict)else x for k,x in canonical.items()}
        expected['image']['base_0_rgb']=v['body_rgb'];expected['image']['left_wrist_0_rgb']=v['wrist_rgb']
        dummy=np.broadcast_to(v['state_eef10'],(40,10)).copy();dummy[:,9]=.5
        state7,_=codec.encode(v['state_eef10'],dummy)
        expected.update(state=pad32(quant['state'].normalize(state7)).astype(np.float32),actions=np.zeros((40,32),np.float32),prompt=prompt)
        fixed,_=observation(expected,tokenizer,drop_state=False)
        assert all(np.array_equal(np.asarray(a),np.asarray(b))for a,b in zip(jax.tree.leaves(deployed),jax.tree.leaves(fixed),strict=True))
        dest=out/actor['file']
        with dest.open('xb')as f:np.savez(f,state_eef10=v['state_eef10'],body_rgb=images[0],wrist_rgb=images[1],T_policy_from_mount=v['T_policy_from_mount'])
        new.append(dict(actor,SHA256=sha(dest),original_locked224_packet_SHA256=sha(p)))
        case=Path(c['original_case'])
        if c['episode']not in captures:
            capture=json.loads((case/'RESULT.private.json').read_bytes())['detail']['capture'];manifest=Path(capture['path']);assert sha(manifest)==capture['sha256']
            label=json.loads(manifest.read_bytes())['labels'];q=Path(label['path']);assert sha(q)==label['sha256']==c['original_query_labels_SHA256']
            captures[c['episode']]=json.loads(q.read_bytes())
        query=captures[c['episode']][c['source_query_row']];spec=json.loads((case/'EXECUTION_SPEC.json').read_bytes());frame=np.asarray(spec['policy_from_world'])
        assert np.max(abs(np.linalg.inv(frame)@matrix10(v['state_eef10'])-query['actual_state']['tcp']))<1e-8
        pose=np.asarray(query['recent_reference']['accepted_pose7']);reference=np.eye(4);reference[:3,3]=pose[:3];reference[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
        nominal=GripLogitCodec(v['T_policy_from_mount']).decode(v['state_eef10'],pad32(actions7[c['original_combined_row']]))
        scoring.append(dict(id=actor['id'],group=c['group'],family=c['family'],episode=c['episode'],support_mask=c['support_mask'],
            teacher_corrected_nominal=nominal.tolist(),policy_from_world=frame.tolist(),accepted_reference_TCP=reference.tolist(),
            accepted_reference_is_not_direct_selected=True,original_case_spec_SHA256=sha(case/'EXECUTION_SPEC.json')))
    write(out/'ACTORS.json',dict(rows=new,no_Teacher_or_phase_in_Actor=True))
    write(out/'CONTEXT.private.json',dict(rows=contexts,actor_manifest_SHA256=sha(out/'ACTORS.json')))
    write(out/'SCORING_CONTEXT.private.json',dict(rows=scoring,actor_manifest_SHA256=sha(out/'ACTORS.json'),privileged_evaluator_only=True))
    actual=dict(proof,status='V94_D8_REAL_RAW256_AND_LOCKED224_OBSERVATIONS_ALL96_BITWISE_PARITY_CPU_PASS',
        original_locked_packet_proof_SHA256=sha(old/'ACTUAL.json'),actor_manifest_SHA256=sha(out/'ACTORS.json'),
        context_SHA256=sha(out/'CONTEXT.private.json'),scoring_context_SHA256=sha(out/'SCORING_CONTEXT.private.json'),
        same_deployed_model_Observations_checked=96,raw_RGB_shape=[256,256,3],original_Provider_guard_unchanged=True,
        no_upsampling_or_pixel_fabrication=True,actual_subset_raw_reads=96,reconciled_first_attempt_SHA256=sha(reconciled),
        source_SHA256=sha(Path(__file__)),new_model_calls=0,new_updates=0,new_physics_ticks=0)
    write(out/'ACTUAL.json',actual);print(json.dumps(dict(status=actual['status'],parity=96,new_calls=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except BaseException as exc:
        out=a.root/'V93/D8_PACKETS_02'
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),new_model_calls=0,new_updates=0,new_physics_ticks=0))
        raise
