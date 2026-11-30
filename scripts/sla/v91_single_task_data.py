"""Preregister a nested blue-HOLD20 from genuine original M_FREE TRAIN.

Reuse full8245 input identities. Fit subset-only statistics and replay the
actual original physical commands; never relabel mobile data as standing.
Training still requires mode selection, A0, and independent DEV/TEST locking.
"""
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from v91_runtime_audit import sha,write

INDEX_SHA='9d9396b503064b9fc94646db1e38c0c3a3ca1a1a24b254310644bd21fca43f56'
NUMERIC_SHA='ff5de3c49fb70a5538ed339e62b7f134d55314571b52e51b3ecfb6f50a369437'
REPLAY_SHA='ebc90bed8ead3e48011ee792f4b8cfb54a7b98b0ed4e2b3aa0e639e6b60ff244'

def run(root):
    import v7_physical_label_replay as replay
    from go2arx5_vla.sla_adapter.codec_v1 import Quantiles
    out=root/'A3_BLUE_HOLD20';out.mkdir(mode=0o700);start=time.monotonic()
    old=root.parent/'sla-v9-base-multisource-20261129-01'
    hub=root.parent/'slago2-embodiment-a93-r3-hub-20261127-01'
    assert sha(hub/'index.json')==INDEX_SHA and sha(old/'P2_TARGET_NUMERIC_RECOVERY/NUMERIC.npz')==NUMERIC_SHA
    assert sha(Path(replay.__file__))==REPLAY_SHA
    index=json.loads((hub/'index.json').read_bytes())
    prior={r['episode']:r for r in json.loads((old/'REPLAY_CODE/PRIOR96.json').read_bytes())['episodes']}
    inventory=[]
    for ep in index['episodes']:
        if ep['task']!='HOLD-blue':continue
        case=Path(prior[ep['episode']]['canonical_original_case']);p=case/'RESULT.private.json'
        assert sha(p)==prior[ep['episode']]['result_sha256']
        result=json.loads(p.read_bytes());detail=result['detail'];score=detail['score']
        assert ep['split']=='TRAIN' and result['completed'] and not result['technical_failure'] and not result['unsafe']
        assert detail['task_success'] and score['target_grasp'] and score['maximum_lift_m']>=.02 and score['longest_grasp_lift_hold_s']>=1.
        assert result['condition']['mode']=='M_FREE' and score['instruction']=='HOLD-blue'
        inventory.append(dict(episode=ep['episode'],family=result['condition']['family'],condition=result['condition'],
            case=str(case),result_sha256=sha(p),scene_group_sha256=ep['scene_group_sha256'],
            archive_sha256=ep['archive_sha256'],label_source_sha256=ep['label_source_sha256'],
            original_score=dict(lift_m=score['maximum_lift_m'],hold_s=score['longest_grasp_lift_hold_s'],
                directional_base_motion_m=score['base_directional_motion_m']),language=ep['language'],
            selector_sha256=hashlib.sha256(('529910|BLUE_HOLD20|'+ep['scene_group_sha256']+'|'+ep['episode']).encode()).hexdigest()))
    assert len(inventory)==28 and len({r['scene_group_sha256']for r in inventory})==28
    selected=[]
    for family in('F1','F2'):
        selected.extend(sorted([r for r in inventory if r['family']==family],key=lambda r:r['selector_sha256'])[:10])
    assert len(selected)==20 and len({r['episode']for r in selected})==20
    manifest=dict(schema='V91_SINGLE_TASK_NESTED20_PREREGISTRATION',task='HOLD-blue',
        original_mode='M_FREE',selected_training_mode='NOT_YET_ADMITTED_A2_REQUIRED',
        mode_relabelling_forbidden=True,selection='SHA256 seed529910, familyF1/F2 each first10; locked before any new candidate output',
        original_index_sha256=INDEX_SHA,inventory=inventory,selected=selected,
        remaining8='UNUSED_TRAIN; NEVER_REASSIGN_AS_INDEPENDENT_DEV_OR_TEST',
        independent_dev_test='NOT_YET_LOCKED; REQUIRED_BEFORE_TRAINING',
        data_in_new_standing_mode='MISSING; NO_NEW_COLLECTION_AUTHORIZED',
        source_strategy_diversity=len({r['condition'].get('source_reference_episode')for r in selected}),
        unique_scene_hashes_do_not_imply_independent_teacher_strategies=True)
    write(out/'MANIFEST.json',manifest) # Deliberately before numeric/outcome calculations.
    cache=np.load(old/'P2_TARGET_NUMERIC_RECOVERY/NUMERIC.npz',allow_pickle=False)
    keep=np.isin(cache['episode'],[r['episode']for r in selected]);s=cache['state7'][keep];a=cache['actions7'][keep];m=cache['support'][keep]
    assert set(cache['split'][keep])=={'TRAIN'}
    stats={}
    for role,value in [('state',s),('actions',a[m])]:
        q=Quantiles.fit(value);error=float(np.max(np.abs(q.unnormalize(q.normalize(value))-value)))
        assert error<1e-10;stats[role]=dict(q.summary(value),samples=len(value),roundtrip_max_abs=error)
    write(out/'STATISTICS.json',dict(schema='V91_BLUE_HOLD20_TRAIN_ONLY_STATISTICS',roles=stats,
        fit_split='SELECTED20_TRAIN_ONLY',manifest_sha256=sha(out/'MANIFEST.json'),inverse_world_transport_reapplied=False))
    with(out/'NUMERIC.npz').open('xb')as f:np.savez_compressed(f,state7=s,actions7=a,support=m,
        original_combined_rows=np.flatnonzero(keep),episode=cache['episode'][keep],phase=cache['phase'][keep])
    quant=Quantiles(stats['actions']['q01'],stats['actions']['q99']);eps={e['episode']:e for e in index['episodes']};checks=[]
    for row in selected:
        value=replay.replay_case(Path(row['case']),eps[row['episode']],hub,quant)
        assert np.all(np.asarray(value['max_position_mm_SO3_deg_width_mm'])<=[.001,.001,.01])
        write(out/(row['episode']+'_REPLAY.json'),value);checks.append(value)
    receipt=dict(status='BLUE_HOLD20_M_FREE_REAL_DATA_AND_SUBSET_STATS_PHYSICAL_REPLAY_PASS_A3_NOT_FULLY_ADMITTED',
        plan_sha='4f8d815afabaf3d410cea78176c5cdb53d4a11c7',code_sha256=sha(Path(__file__)),
        inventory_qualified_blue_hold=28,selected_distinct_episodes=20,distinct_scene_hashes=20,
        families=dict(Counter(r['family']for r in selected)),source_strategies=manifest['source_strategy_diversity'],
        training_mode='M_FREE_ORIGINAL_ONLY_NOT_FLOAT_STAND',windows=len(s),supported_action_points=int(m.sum()),
        partial_windows=int((~m.all(1)).sum()),original_all8245_RGB_read_reused=True,
        manifest_sha256=sha(out/'MANIFEST.json'),statistics_sha256=sha(out/'STATISTICS.json'),numeric_sha256=sha(out/'NUMERIC.npz'),
        physical_replays_pass=len(checks),max_position_mm_SO3_deg_width_mm=np.max([r['max_position_mm_SO3_deg_width_mm']for r in checks],axis=0).tolist(),
        ready_for_GPU_qualification=False,missing=['A2_SELECTED_MODE_FEASIBILITY','A0_FULL_USE_CHAIN_AND_TIMING','INDEPENDENT_DEV_TEST_LOCK'],
        optimizer_updates=0,neural_model_forwards=0,physics_ticks=0,new_teacher_episodes=0,wall_seconds=time.monotonic()-start)
    write(out/'ACTUAL.json',receipt);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
