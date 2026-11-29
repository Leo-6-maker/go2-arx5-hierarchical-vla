"""Full real Core target reader, TRAIN-only statistics and numeric V9 cache.

Reuses already-corrected labels; never reapplies the inverse world transport.
RGB remains in the original sealed shards, identified by full sample hashes.
"""
import argparse,hashlib,importlib,json,os,time
from collections import Counter
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha
from scripts.pi0292.durable import write
from v71_c1_combined_reader import build,fingerprint

def run(work,root):
    out=root/'P2_TARGET';out.mkdir(mode=0o700);start=time.monotonic()
    write(out/'START.json',dict(pid=os.getpid(),code_sha256=sha(Path(__file__)),optimizer_updates=0,world_reanchor_applications=0))
    target,old,c1,receiver=build(work)
    from scripts.sla.hopper_site import pinned
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer,observation
    old_stats=dict(state=pinned(pinned(receiver['input'])['target_D1']['statistics'])['state'],actions=pinned(receiver['action'])['actions'])
    quant={k:Quantiles(v['q01'],v['q99'])for k,v in old_stats.items()}
    tokenizer=Tokenizer(str(pin(receiver['tokenizer']['path'],receiver['tokenizer']['sha256'])))
    n=len(target);assert n==8245 and len(old)==8031
    states=np.empty((n,7),np.float64);actions=np.zeros((n,40,7),np.float64);support=np.empty((n,40),bool)
    episodes=[];phase=[];rows=[];clocks=[];names=[];split=[];scenes=[];cameras=None
    max_roundtrip=0.;partial=0
    with(out/'FULL_READER_ROWS.jsonl').open('x',buffering=1)as journal:
        for i in range(n):
            item=target[i];valid=np.asarray(target.support(i));ep,anchor=target.rows[i]
            assert ep['split']in('TRAIN','TRAIN_RECOVERY')and valid.dtype==bool and valid.shape==(40,)and valid[:10].all()
            a=np.asarray(item['actions']);s=np.asarray(item['state'])
            assert a.shape==(40,32)and s.shape==(32,)and np.isfinite(a).all()and np.isfinite(s).all()
            assert not a[~valid].any()and not a[:,7:].any()and not s[7:].any()
            current=dict(item['image_mask'])
            if cameras is None:cameras=current
            assert current==cameras and current==dict(base_0_rgb=True,left_wrist_0_rgb=True,right_wrist_0_rgb=False)
            assert all(np.asarray(item['image'][k]).shape==(224,224,3)for k in current)
            assert all(np.asarray(item['image_padding_mask'][k]).shape==(224,224)for k in current)
            for k,enabled in current.items():
                if enabled:assert np.asarray(item['image'][k]).any()and np.asarray(item['image_padding_mask'][k]).any()
            states[i]=quant['state'].unnormalize(s[:7]);actions[i,valid]=quant['actions'].unnormalize(a[valid,:7]);support[i]=valid
            max_roundtrip=max(max_roundtrip,float(np.max(np.abs(quant['state'].normalize(states[i])-s[:7]))),float(np.max(np.abs(quant['actions'].normalize(actions[i,valid])-a[valid,:7]))))
            obs,_=observation(item,tokenizer,drop_state=False)
            actual=dict(state=np.asarray(obs.state),tokens=np.asarray(obs.tokenized_prompt),token_mask=np.asarray(obs.tokenized_prompt_mask),
                images={k:np.asarray(v)for k,v in obs.images.items()},image_masks={k:np.asarray(v)for k,v in obs.image_masks.items()},
                image_padding_masks={k:np.asarray(v)for k,v in obs.image_padding_mask.items()},actions=a,support=valid,prompt=item['prompt'])
            stage=ep['expert_stage_audit_only'][anchor];episode=ep['id']
            row=dict(row=i,episode=episode,anchor=anchor,phase_audit_only=stage,split=ep['split'],
                task=ep.get('task',ep.get('language',item['prompt'])),support=int(valid.sum()),actual_input_sha256=fingerprint(actual),
                scene_group_sha256=ep.get('scene_sha256'),is_early214=i>=8031,is_recovery=i>=7916)
            rows.append(row);episodes.append(episode);phase.append(stage);split.append(ep['split']);scenes.append(str(ep.get('scene_sha256','MISSING')))
            partial+=not valid.all();journal.write(json.dumps(row)+'\n')
            if i%500==0:print('V9_ACTUAL_TARGET_READ',i+1,n,flush=True)
    assert len(set(episodes))==98 and support[:8031].sum()==315480
    assert max_roundtrip<1e-8
    fitted={};normal={}
    for role,values in(('state',states),('actions',actions[support])):
        q=Quantiles.fit(values);normal[role]=q
        fitted[role]=dict(q.summary(values),samples=len(values),fit_split='TRAIN_AND_TRAIN_RECOVERY_ONLY',
            old_q01=quant[role].q01.tolist(),old_q99=quant[role].q99.tolist(),
            old_discrete_clip_fraction_by_channel=(np.abs(quant[role].normalize(values))>1).mean(axis=0).tolist(),
            new_discrete_clip_fraction_by_channel=(np.abs(q.normalize(values))>1).mean(axis=0).tolist())
        rt=q.unnormalize(q.normalize(values));assert np.max(np.abs(rt-values))<1e-10
    write(out/'STATISTICS.json',dict(schema='V9_GO2_FRESH_TRAIN_QUANTILES',roles=fitted,epsilon=1e-6,
        no_normalization_clipping=True,source_existing_corrected_label_contract='R4_INVERSE_WORLD_TRANSPORT_G7_ONCE',
        inverse_world_transport_reapplied=False,fit_state_queries=n,fit_action_supported_points=int(support.sum())))
    path=out/'NUMERIC.npz'
    with path.open('xb')as f:np.savez_compressed(f,state7=states,actions7=actions,support=support,episode=np.asarray(episodes),phase=np.asarray(phase),split=np.asarray(split),scene=np.asarray(scenes))
    helpers={}
    for name in('v71_c1_combined_reader','v3_main_place_learn','v6_reanchored_teacher_labels','v63_adapt_course','v63_adapt_data','v65_recovery_data'):
        p=Path(importlib.import_module(name).__file__);helpers[name]=dict(path=str(p),sha256=sha(p))
    result=dict(status='FULL_98_8245_REAL_TARGET_READER_AND_TRAIN_STATS_COMPLETE_NOT_GPU_QUALIFIED',
        plan_sha='9df4a3a999890a02ae43fec7292b7f143c1500ef',code_sha256=sha(Path(__file__)),helpers=helpers,
        episodes=98,complete_teacher_episodes=93,recovery_suffixes=5,windows=n,
        support_points=int(support.sum()),original96_support_points=int(support[:8031].sum()),
        actual_P10_support_points=10*n,partial_windows=int(partial),phase_counts=dict(Counter(phase)),
        all_actual_rows_really_read=n,complete_read_journal_sha256=sha(out/'FULL_READER_ROWS.jsonl'),
        original_C1_order_sha256=c1['reader_order_sha256'],numeric_cache_sha256=sha(path),statistics_sha256=sha(out/'STATISTICS.json'),
        old_stats_roundtrip_max_abs=max_roundtrip,camera_mask=cameras,
        wrist_slot_semantics='EXISTING_GO2_LOGICAL_LEFT_WRIST_SLOT_IS_SINGLE_PHYSICAL_ARM_CAMERA; NO_PIXEL_REROUTE',
        clock=dict(physics_dt=.002,action_dt=.05,horizon=40,consume_prefix=10),
        corrected_labels_reexpressed_again=False,accepted_reference_is_not_claimed_controller_selected=True,
        full_physical_command_replay_98_verified=False,early214_new_GPU_assembly_qualified=False,
        model_forwards=0,optimizer_updates=0,physics_ticks=0,wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',result);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
