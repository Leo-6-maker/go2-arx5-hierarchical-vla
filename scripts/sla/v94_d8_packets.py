"""Read only the 96 prelocked old-TRAIN windows; preserve R4 physical labels and Control statistics."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.open('x').write(json.dumps(v,indent=2)+'\n')


def run(root):
    import jax
    from v91_runtime_audit import WORK
    from v71_c1_combined_reader import build,fingerprint
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles,pad32
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer,observation
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context
    from scipy.special import expit
    assert jax.default_backend()=='cpu'and os.getuid()==2009
    roster=root/'V93/D8_PREP_01/ACTUAL.json';locked=json.loads(roster.read_bytes());assert locked['cache_rows']==96
    old=root.parent/'sla-v9-base-multisource-20261129-01';numeric_root=old/'P2_TARGET_NUMERIC_RECOVERY'
    proof=json.loads((numeric_root/'ACTUAL.json').read_bytes());journal_path=Path(proof['original_read_journal']['path'])
    assert sha(journal_path)==proof['original_read_journal']['sha256']
    journal=[json.loads(x)for x in journal_path.read_text().splitlines()]
    index={(x['episode'],x['anchor']):x for x in journal};assert len(journal)==len(index)==8245
    assert sha(numeric_root/'NUMERIC.npz')==proof['numeric_sha256']
    with np.load(numeric_root/'NUMERIC.npz',allow_pickle=False)as f:num={k:f[k]for k in ['state7','actions7','support','episode']}
    replay=old/'P2_FULL98_PHYSICAL_REPLAY/ACTUAL.json'
    assert sha(replay)=='01fc4e697b339702813f68e4ec997b306cbc323c959f731a26563b755e990926'
    assert json.loads(replay.read_bytes())['status']=='FULL98_V9_STATS_REAL_COMMAND_REPLAY_PASS'
    target,_,_,receiver=build(WORK)
    original_tokenizer=Tokenizer(receiver['tokenizer']['path']);assert sha(Path(receiver['tokenizer']['path']))==receiver['tokenizer']['sha256']
    stats_path=root/'F0/PACKAGE/STATISTICS.json';stats=json.loads(stats_path.read_bytes())
    action_q=Quantiles(stats['roles']['actions']['q01'],stats['roles']['actions']['q99'])
    inventory=json.loads((root/'V93/D0_INVENTORY_02/ACTUAL.json').read_bytes());episodes={x['episode']:x for x in inventory['rows']}
    out=root/'V93/D8_PACKETS_01';assert not out.exists();out.mkdir(mode=0o700)
    write(out/'INTENT.json',dict(roster_SHA256=sha(roster),rows=96,only_locked_RGB_windows=True,original8245_read_not_repeated=True,
        full98_physical_replay_reused_SHA256=sha(replay),statistics_SHA256=sha(stats_path),no_new_quantile_fit=True))
    captures={};actors=[];contexts=[]
    for k,row in enumerate(locked['rows']):
        name=row['episode'];anchor=row['source_query_row'];ep=episodes[name]
        original=index[(name,anchor)];i=original['row'];metadata=np.load(Path(row['metadata_file']),allow_pickle=False)
        if name not in captures:
            p=Path(ep['original_case'])/'RESULT.private.json';assert sha(p)==ep['case_result_SHA256']
            capture=json.loads(p.read_bytes())['detail']['capture'];manifest=Path(capture['path']);assert sha(manifest)==capture['sha256']
            labels=json.loads(manifest.read_bytes())['labels'];p=Path(labels['path']);assert sha(p)==labels['sha256']
            captures[name]=(json.loads(p.read_bytes()),sha(p))
        queries,label_sha=captures[name];query=queries[anchor]
        assert query['native_step']==row['native_step']==int(metadata['native_step'][anchor])
        assert np.array_equal(np.asarray(query['state_eef10']),metadata['state_eef10'][anchor])
        previous_command_context(query['previous_confirmed_command'])
        assert query['previous_confirmed_command']['width_m']==float(metadata['prior_actual_width_m'][anchor])
        assert abs(query['previous_confirmed_command']['query_native_s']-query['native_time_s'])<1e-7
        assert num['episode'][i]==name and np.array_equal(num['support'][i],metadata['valid'][anchor])
        item=target[i];obs,_=observation(item,original_tokenizer,drop_state=False)
        prior=dict(state=np.asarray(obs.state),tokens=np.asarray(obs.tokenized_prompt),token_mask=np.asarray(obs.tokenized_prompt_mask),
            images={k:np.asarray(v)for k,v in obs.images.items()},image_masks={k:np.asarray(v)for k,v in obs.image_masks.items()},
            image_padding_masks={k:np.asarray(v)for k,v in obs.image_padding_mask.items()},actions=item['actions'],support=num['support'][i],prompt=item['prompt'])
        assert fingerprint(prior)==original['actual_input_sha256']
        assert item['image_mask']==dict(base_0_rgb=True,left_wrist_0_rgb=True,right_wrist_0_rgb=False)
        images=[np.asarray(item['image'][n])for n in ['base_0_rgb','left_wrist_0_rgb']]
        assert all(a.dtype==np.uint8 and a.shape==(224,224,3)for a in images)
        assert all(np.asarray(item['image_padding_mask'][n]).all()for n in ['base_0_rgb','left_wrist_0_rgb'])
        actor_id=f'D8ROW{k:03d}';p=out/(actor_id+'.npz')
        with p.open('xb')as f:np.savez(f,state_eef10=np.asarray(query['state_eef10']),body_rgb=images[0],wrist_rgb=images[1],
            T_policy_from_mount=np.asarray(query['episode_fixed_T_policy_from_mount']))
        normalized=np.where(num['support'][i,:,None],pad32(action_q.normalize(num['actions7'][i])).astype(np.float32),0.)
        latent=action_q.unnormalize(normalized[:,:7])
        teacher=np.where(num['support'][i],(.002+.040*expit(latent[:,6])).astype(np.float32),0.)
        actors.append(dict(id=actor_id,file=p.name,SHA256=sha(p),prompt=item['prompt'],noise_id=940000+i,
            previous_reference=query['previous_confirmed_command'],original_input_SHA256=original['actual_input_sha256']))
        contexts.append(dict(row,actor_id=actor_id,original_combined_row=i,previous_width_m=query['previous_confirmed_command']['width_m'],
            teacher_width_m=teacher.tolist(),support_mask=num['support'][i].tolist(),original_query_labels_SHA256=label_sha,
            original_R4_corrected_action_contract=True,head_width_target_definition_matches_F4_F6=True))
        metadata.close()
    write(out/'ACTORS.json',dict(rows=actors,no_Teacher_or_phase_in_Actor=True))
    write(out/'CONTEXT.private.json',dict(rows=contexts,actor_manifest_SHA256=sha(out/'ACTORS.json')))
    actual=dict(status='V94_D8_96_LOCKED_REAL_INPUT_PACKETS_AND_R4_WIDTH_LABELS_CPU_SEALED_NOT_MODEL_CACHE',rows=96,
        reused_full98_replay_SHA256=sha(replay),actual_subset_input_fingerprints_rechecked=96,
        original8245_full_reader_not_repeated=True,original_images_no_pixel_substitution=True,
        original_Control20_statistics_not_refit_SHA256=sha(stats_path),inverse_world_transport_reapplied=False,
        no_geometry_or_speed_or_safety_change=True,roster_SHA256=sha(roster),actor_manifest_SHA256=sha(out/'ACTORS.json'),
        context_SHA256=sha(out/'CONTEXT.private.json'),new_model_calls=0,new_updates=0,new_physics_ticks=0)
    write(out/'ACTUAL.json',actual);print(json.dumps(actual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    try:run(a.root)
    except BaseException as exc:
        out=a.root/'V93/D8_PACKETS_01'
        if out.exists()and not(out/'FAILURE.json').exists():write(out/'FAILURE.json',dict(type=type(exc).__name__,error=str(exc),new_model_calls=0,new_updates=0,new_physics_ticks=0))
        raise
