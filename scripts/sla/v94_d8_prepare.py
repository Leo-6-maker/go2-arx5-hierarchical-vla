"""Outcome-blind existing-TRAIN D8 episode/window/slot roster; metadata only."""
import argparse,collections,hashlib,json,os
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root):
    assert os.getuid()==2009
    source=root/'V93/D0_INVENTORY_02/ACTUAL.json';inventory=json.loads(source.read_bytes())
    extra=[x for x in inventory['rows']if x['same_M_FREE_blue_HOLD']and not x['in_current_Control20']]
    assert len(extra)==8 and collections.Counter(x['family']for x in extra)==dict(F1=1,F2=7)
    assert all(x['split']=='TRAIN'and x['physical_replay_previously_passed']for x in extra)
    rank=lambda x:hashlib.sha256(('V94-D8-HOLDOUT-01:'+x['source_scene_hash']+':'+x['episode']).encode()).digest()
    held=[]
    for x in sorted((x for x in extra if x['family']=='F2'),key=rank):
        if x['source_scene_hash']not in {y['source_scene_hash']for y in held}:held.append(x)
        if len(held)==2:break
    assert len(held)==2;held_ids={x['episode']for x in held}
    groups={'APPROACH_DESCEND':['PREGRASP','DESCEND'],'CLOSE':['CLOSE'],'LIFT':['LIFT'],'HOLD':['HOLD']}
    maxima=dict(APPROACH_DESCEND=4,CLOSE=3,LIFT=3,HOLD=2)
    records=[];episode_rows=[]
    for ep in sorted(extra,key=lambda x:x['episode']):
        p=source.parent/ep['labels_metadata_file'];assert sha(p)==ep['labels_metadata_SHA256']
        with np.load(p,allow_pickle=False)as f:a={k:f[k]for k in ['valid','phase','native_step']}
        chosen={}
        for group,phases in groups.items():
            eligible=np.flatnonzero(np.isin(a['phase'],phases)&a['valid'][:,:10].all(axis=1)).tolist()
            n=min(maxima[group],len(eligible))
            chosen[group]=[eligible[round(i*(len(eligible)-1)/(n-1))]for i in range(n)]if n>1 else eligible[:n]
            assert len(chosen[group])==len(set(chosen[group]))
        evaluation=set()
        if ep['episode']in held_ids:
            for group,n in dict(APPROACH_DESCEND=1,CLOSE=2,LIFT=2,HOLD=1).items():
                assert len(chosen[group])>=n,(ep['episode'],group,'INSUFFICIENT_PRELOCKED_P10_WINDOWS')
                candidates=sorted(chosen[group],key=lambda i:hashlib.sha256(f'V94-D8-EVAL-01:{ep["episode"]}:{i}'.encode()).digest())
                evaluation.update(candidates[:n])
            assert len(evaluation)==6
        for group,indices in chosen.items():
            for i in indices:records.append(dict(episode=ep['episode'],source_query_row=int(i),native_step=int(a['native_step'][i]),
                family=ep['family'],group=group,head_train=ep['episode']not in held_ids,extra_head_evaluation=i in evaluation,
                scene_SHA256=ep['source_scene_hash'],original_case=ep['original_case'],metadata_file=str(p),metadata_SHA256=sha(p)))
        episode_rows.append(dict(episode=ep['episode'],family=ep['family'],role='HEAD_HOLDOUT'if ep['episode']in held_ids else'HEAD_TRAIN',
            scene_SHA256=ep['source_scene_hash'],chosen_counts={k:len(v)for k,v in chosen.items()},
            historical_model_exposure=ep['old_model_exposure_beyond_current_Control'],base_Control20_member=False))
    assert len(records)<=96 and sum(x['head_train']for x in records)<=72
    assert sum(x['extra_head_evaluation']for x in records)==12
    assert not {x['scene_SHA256']for x in records if x['head_train']}&{x['scene_SHA256']for x in records if not x['head_train']}
    # Fix the one-factor replacement rule before inspecting new base/head outputs.
    # Old exact 64-row batches remain the reference. In each phase/family block,
    # replace its final two slots only when that new-data bucket is nonempty.
    supported={(x['group'],x['family'])for x in records if x['head_train']}
    slots=[]
    for block,(group,family)in enumerate((g,f)for g in groups for f in ['F1','F2']):
        if (group,family)in supported:slots.append(dict(group=group,family=family,slots=[block*8+6,block*8+7]))
    actual=dict(status='V94_D8_METADATA_ONLY_EPISODE_WINDOW_AND_BATCH_REPLACEMENT_PRELOCKED_NO_CACHE_OR_TRAINING',
        plan_SHA='a816f0a36885347155cc8283438271321ba737e9',source_inventory_SHA256=sha(source),episodes=episode_rows,rows=records,
        cache_rows=len(records),cache_component_upper_bound=2*len(records),extra_evaluation_rows=12,
        locked_evaluation_components=dict(candidate_2x90=180,old_matched_head_2x12=24,live_8x3=24,cache_max=192,total_max=420),
        replacement=dict(old_batch='Exact original F6 250 actual batches',per_supported_bucket_new_slots=2,slots=slots,
            RNG='numpy.default_rng(530608000+step), buckets in original phase/family order; choice of 2 without replacement',
            old_group_and_family_batch_counts_unchanged=True,old282_retained=True),
        label_and_RGB_new_cache_admission='PENDING_CONDITIONAL_F7_ARCHITECTURE_AND_COVERAGE_DECISION',
        extra8_are_existing_TRAIN_not_new_collection=True,head_holdout_not_full_system_unseen_claim=True,
        new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0,source_SHA256=sha(Path(__file__)))
    out=root/'V93/D8_PREP_01';assert not out.exists();out.mkdir(mode=0o700)
    (out/'ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n')
    print(json.dumps(dict(heldout=sorted(held_ids),cache_rows=len(records),new_calls=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
