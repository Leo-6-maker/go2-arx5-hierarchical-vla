"""Seal extra24 TRAIN actor/scoring packets from original observed histories."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write


def run(root):
    from v71_c1_combined_reader import build
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context
    from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
    from go2arx5_vla.sla_adapter.codec_v1 import pad32
    from scripts.pi0292.eval_contract import matrix10
    from scipy.spatial.transform import Rotation
    proof=root/'F5_PROGRESS_DATA/ACTUAL.json';spec=json.loads(proof.read_bytes())
    f0=root/'F0/PACKAGE';metadata=[json.loads(x)for x in(f0/'ROWS.jsonl').read_text().splitlines()]
    a3=root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    episodes={x['episode']:x for x in json.loads((a3/'MANIFEST.json').read_bytes())['selected']}
    numeric=np.load(a3/'NUMERIC.npz',allow_pickle=False);target,*_=build(WORK)
    out=root/'F5_EXTRA24_PACKETS';assert not out.exists();out.mkdir(mode=0o700);actors=[];scoring=[];cache={}
    for j,selection in enumerate(spec['extra24']):
        index=selection['local_row'];r=metadata[index];ep=episodes[r['episode']];case=Path(ep['case'])
        assert r['original_row']==selection['original_row']and r['episode']==selection['episode']
        if r['episode']not in cache:
            result=case/'RESULT.private.json';assert sha(result)==ep['result_sha256']
            rc=json.loads(result.read_bytes());capture=Path(rc['detail']['capture']['path']);assert sha(capture)==rc['detail']['capture']['sha256']
            c=json.loads(capture.read_bytes());label=Path(c['labels']['path']);assert sha(label)==c['labels']['sha256']
            cache[r['episode']]=(json.loads(label.read_bytes()),label)
        queries,label=cache[r['episode']];q=queries[r['anchor']];previous_command_context(q['previous_confirmed_command'])
        assert q['phase']==r['phase']and abs(q['native_time_s']-.002*q['native_step'])<1e-7
        state=np.asarray(q['state_eef10']);T=np.asarray(q['episode_fixed_T_policy_from_mount']);codec=GripLogitCodec(T)
        dummy=np.broadcast_to(state,(40,10)).copy();dummy[:,9]=.5;encoded,_=codec.encode(state,dummy)
        assert np.max(abs(encoded-numeric['state7'][index]))<1e-5
        nominal=codec.decode(state,pad32(numeric['actions7'][index]));mask=numeric['support'][index]
        assert mask[:10].all()and int(mask.sum())==selection['support_points']
        reader,i=target,int(r['original_row'])
        while hasattr(reader,'member'):reader,i=reader.member(i)
        observed,_,images,prompt=reader.raw(i);assert prompt==ep['language']and np.max(abs(observed-state))<1e-7
        packet=out/f'EXTRA{j:02d}.npz'
        with packet.open('xb')as f:np.savez(f,state_eef10=observed,body_rgb=images[0],wrist_rgb=images[1],T_policy_from_mount=T)
        actors.append(dict(id=f'EXTRA{j:02d}',file=packet.name,sha256=sha(packet),prompt=prompt,noise_id=selection['noise_id'],previous_reference=q['previous_confirmed_command']))
        native=json.loads((case/'EXECUTION_SPEC.json').read_bytes());frame=np.asarray(native['policy_from_world'])
        assert np.max(abs(np.linalg.inv(frame)@matrix10(state)-np.asarray(q['actual_state']['tcp'])))<1e-8
        pose=np.asarray(q['recent_reference']['accepted_pose7']);reference=np.eye(4);reference[:3,3]=pose[:3];reference[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
        scoring.append(dict(id=f'EXTRA{j:02d}',phase=r['phase'],group=r['group'],family=r['family'],episode=r['episode'],
            support_mask=mask.tolist(),teacher_corrected_nominal=nominal.tolist(),policy_from_world=frame.tolist(),
            accepted_reference_TCP=reference.tolist(),accepted_reference_is_not_direct_selected=True,
            original_query_native_step=q['native_step'],original_label_SHA256=sha(label),original_row=r['original_row']))
    manifest=out/'ACTOR_MANIFEST.json';write(manifest,dict(schema='F5_EXTRA24_ORIGINAL_REAL_ACTOR_PACKETS',packets=actors,
        source_data_receipt_SHA256=sha(proof),no_privileged_fields_in_actor=True,original_provider_noise_rule='PRNGKey(2026111200+noise_id)'))
    context=out/'SCORING_CONTEXT.private.json';write(context,dict(rows=scoring,actor_manifest_sha256=sha(manifest),privileged_scoring_only=True))
    write(out/'EVALUATION_CONTRACT.json',dict(plan=spec['plan'],role='EXTRA24_TRAIN_MECHANISM_NOT_INDEPENDENT_DEV',
        actor_sha256=sha(manifest),scoring_sha256=sha(context),same_noises_Control_F5_R4=True,
        original_full_raw_H40_G7_40=True,teacher_error_only_actual_support=True,normalization_codec_state_clock_unchanged=True,
        threshold_registry='F5_REGISTRATION.json',no_threshold_selection_from_outputs=True))
    write(root/'F5_EXTRA24_PACKETS_CPU_ACTUAL.json',dict(status='F5_EXTRA24_REAL_ACTORS_SEPARATE_SCORING_AND_ORIGINAL_SUPPORT_SEALED',
        actors=len(actors),phase_counts=dict(collections.Counter(x['group']for x in scoring)),
        support_lengths=dict(collections.Counter(str(sum(x['support_mask']))for x in scoring)),
        distinct_episodes=len(cache),actor_manifest_SHA256=sha(manifest),scoring_context_SHA256=sha(context),
        data_receipt_SHA256=sha(proof),source_SHA256=sha(Path(__file__)),no_actor_GT_or_future=True,
        new_model_calls=0,optimizer_updates=0,physics_ticks=0))
    print('F5_EXTRA24_REAL_PACKETS_SEALED',len(actors),len(cache),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
