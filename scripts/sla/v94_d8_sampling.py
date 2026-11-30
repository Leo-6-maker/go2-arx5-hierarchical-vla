"""Seal all 250 data-only batches against F7-B's real visits, before D8 predictions."""
import argparse,collections,hashlib,json,os
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root):
    assert os.getuid()==2009
    v93=root/'V93';old_rows_path=root/'F6/CACHE_02/ROWS.json';old=json.loads(old_rows_path.read_bytes())
    roster_path=v93/'D8_PREP_01/ACTUAL.json';roster=json.loads(roster_path.read_bytes());new=roster['rows']
    assert len(old)==360 and len(new)==96 and sum(x['head_train']for x in new)==72
    visits_path=v93/'F7_B/HEAD_STATES_01/VISITS.jsonl';visit={x['step']:x['indices']for x in map(json.loads,visits_path.read_text().splitlines())if x['role']=='FORMAL'}
    assert sorted(visit)==list(range(250))
    q=json.loads((v93/'F7_B/HEAD_STATES_01/QUALIFICATION.json').read_bytes())
    assert q['all_finite']and q['actual_restored_state_exact']and q['next_loss_abs_difference']<1e-5
    selection=json.loads((v93/'D8_ARCHITECTURE_SELECTION_CPU_REGISTRY.json').read_bytes())
    assert selection['B_scientific_outputs_seen']is False
    inventory=json.loads((v93/'D0_INVENTORY_02/ACTUAL.json').read_bytes())
    old_scene={x['source_scene_hash']for x in inventory['rows']if x['in_current_Control20']}
    held_scene={x['scene_SHA256']for x in roster['episodes']if x['role']=='HEAD_HOLDOUT'}
    assert old_scene.isdisjoint(held_scene)
    buckets={(g,f):[360+i for i,x in enumerate(new)if x['head_train']and x['group']==g and x['family']==f]
        for g in ['APPROACH_DESCEND','CLOSE','LIFT','HOLD']for f in ['F1','F2']}
    assert all(len(x)>=2 for x in buckets.values())
    batches=[];usage=collections.Counter();phase=collections.Counter();family=collections.Counter()
    for step in range(250):
        source=np.asarray(visit[step],np.int64);assert source.shape==(64,)and all(old[i]['head_train']for i in source)
        mixed=source.copy();rng=np.random.default_rng(530608000+step)
        for block,((g,f),available)in enumerate(buckets.items()):
            assert all(old[i]['group']==g and old[i]['family']==f for i in source[block*8:(block+1)*8])
            mixed[block*8+6:block*8+8]=rng.choice(available,2,replace=False)
        assert len(set(mixed.tolist()))==64
        for i in mixed:
            row=old[i]if i<360 else new[i-360];assert row['head_train']
            usage[int(i)]+=1;phase[row['group']]+=1;family[row['family']]+=1
        batches.append(mixed.tolist())
    old_count=sum(n for i,n in usage.items()if i<360);new_count=sum(n for i,n in usage.items()if i>=360)
    assert old_count==12000 and new_count==4000 and set(phase.values())=={4000}and set(family.values())=={8000}
    episode=collections.Counter()
    for i,n in usage.items():episode[(old[i]if i<360 else new[i-360])['episode']]+=n
    out=v93/'D8_SAMPLING_01';assert not out.exists();out.mkdir(mode=0o700)
    bank=out/'BATCHES.json';bank.open('x').write(json.dumps(batches)+'\n')
    actual=dict(status='V94_D8_ALL250_MATCHED_DATA_ONLY_BATCHES_AND_EXPOSURES_CPU_SEALED',selected_architecture='F7-B actual previous command',
        fresh_head_new_Adam_not_B_parameters=True,only_scientific_change='Dataset mixture in two prelocked slots per phase/family block',
        original_old360_rows_SHA256=sha(old_rows_path),new96_roster_SHA256=sha(roster_path),
        matched_original_F7_B_VISITS_SHA256=sha(visits_path),B_technical_qualification_SHA256=sha(v93/'F7_B/HEAD_STATES_01/QUALIFICATION.json'),
        BATCHES_SHA256=sha(bank),actual_formal_steps=0,planned_steps=250,batch64=True,
        old_example_visits=old_count,new_example_visits=new_count,phase_visits=dict(phase),family_visits=dict(family),episode_visits=dict(episode),
        head_train_rows=354,old_train_rows=282,new_train_rows=72,new_head_holdout_rows=24,new_scoring_holdout_rows=12,
        all_old_and_new_holdout_excluded_from_training=True,new_holdout_scenes_disjoint_original_Control20=True,
        old_extra8_historical_other_model_exposure='UNKNOWN_REPORTED_NOT_CLAIMED_SYSTEM_UNSEEN',
        actual_new_model_calls=0,actual_new_updates=0,actual_new_physics_ticks=0,source_SHA256=sha(Path(__file__)))
    (out/'ACTUAL.json').open('x').write(json.dumps(actual,indent=2)+'\n');print(json.dumps({k:actual[k]for k in ['status','old_example_visits','new_example_visits','head_train_rows']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
