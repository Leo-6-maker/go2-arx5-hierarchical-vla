"""Assemble immutable old/new feature views and presealed batches; no neural or optimizer call."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from f7_bounded_decoder import inverse_supported


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.open('x').write(json.dumps(v,indent=2)+'\n')


def run(root):
    assert os.getuid()==2009
    old=root/'F6/CACHE_02';new=root/'V93/D8_CACHE_02'
    original=json.loads((old/'ACTUAL.json').read_bytes());additional=json.loads((new/'ACTUAL.json').read_bytes())
    assert original['rows']==360 and original['component_COMPLETE']==672
    assert additional['rows']==96 and additional['component_START']==additional['component_COMPLETE']==192
    assert original['frozen_Control_provider_identity']==additional['frozen_Control_provider_identity']
    batches=root/'V93/D8_SAMPLING_01';sampling=json.loads((batches/'ACTUAL.json').read_bytes())
    assert sha(batches/'BATCHES.json')==sampling['BATCHES_SHA256']and sampling['new_example_visits']==4000
    source=[];members=[]
    for folder,proof in [(old,original),(new,additional)]:
        assert sha(folder/'CACHE.npz')==proof['cache_SHA256']and sha(folder/'ROWS.json')==proof['row_manifest_SHA256']
        with np.load(folder/'CACHE.npz',allow_pickle=False)as f:source.append({k:f[k]for k in ['x','base','teacher','mask','previous']})
        members.append(dict(directory=str(folder),cache_SHA256=proof['cache_SHA256'],rows_SHA256=proof['row_manifest_SHA256']))
    previous=root/'V93/F7_CPU_03/PREVIOUS_ACTUAL64.npy'
    assert sha(previous)=='1a8cfd16cd1ebcf671754070c68e4e8ae7d94cc69d1e051eff36d3283a1419fb'
    source[0]['previous']=np.load(previous,allow_pickle=False)
    arrays={k:np.concatenate([x[k]for x in source],axis=0)for k in source[0]}
    assert arrays['x'].shape==(456,2336)and arrays['x'].dtype==np.float32 and not arrays['x'][:,-1].any()
    assert arrays['base'].shape==(456,40,10)and arrays['base'].dtype==np.float64
    assert arrays['teacher'].shape==(456,40)and arrays['teacher'].dtype==np.float32
    assert arrays['previous'].shape==(456,)and arrays['previous'].dtype==np.float64
    assert arrays['mask'].dtype==bool and arrays['mask'][:,:10].all()
    for k in arrays:assert np.array_equal(arrays[k][:360],source[0][k])and np.array_equal(arrays[k][360:],source[1][k])
    inverse=inverse_supported(arrays['base'],arrays['previous'],arrays['teacher'].astype(np.float64),arrays['mask'])
    oldrows=json.loads((old/'ROWS.json').read_bytes());newrows=json.loads((new/'ROWS.json').read_bytes())
    rows=[dict(x,data_source='ORIGINAL_F7')for x in oldrows]+[dict(x,anchor=x['source_query_row'],data_source='D8_ADDED_EXISTING_TRAIN')for x in newrows]
    assert len({(x['episode'],x['anchor'])for x in rows})==456
    assert sum(x['head_train']for x in rows)==354
    bank=json.loads((batches/'BATCHES.json').read_bytes())
    assert len(bank)==250 and all(len(v)==64 and all(rows[i]['head_train']for i in v)for v in bank)
    out=root/'V93/D8_INPUTS_01';assert not out.exists();out.mkdir(mode=0o700)
    with(out/'CACHE.npz').open('xb')as f:np.savez(f,**arrays)
    write(out/'ROWS.json',rows);(out/'BATCHES.json').open('xb').write((batches/'BATCHES.json').read_bytes())
    value=dict(status='V94_D8_456_354_TRAIN_FEATURE_DATA_AND_EXACT_BATCHES_CPU_ADMITTED',rows=456,train_rows=354,
        old_rows=360,new_rows=96,old_train=282,new_train=72,old_cache_bytes_and_values_preserved=True,
        source_members=members,original_previous64_SHA256=sha(previous),
        inverse_all_supported_points_pass=True,inverse_supported_points=inverse['valid_points'],
        inverse_max_supported_error_m=inverse['maximum_supported_error_m'],
        inverse_is_admission_audit_not_new_loss_or_teacher_forced_decoder=True,
        sampler_proof_SHA256=sha(batches/'ACTUAL.json'),BATCHES_SHA256=sha(out/'BATCHES.json'),
        cache_SHA256=sha(out/'CACHE.npz'),row_manifest_SHA256=sha(out/'ROWS.json'),
        frozen_Control_provider_identity=original['frozen_Control_provider_identity'],Actor_previous_command_visible_only_in_B_worker=True,
        head_parameter_count=320808,formal_updates=0,new_model_calls=0,new_optimizer_updates=0,new_physics_ticks=0,
        new_cache_components_START=192,new_cache_components_COMPLETE=192,known_prevalidation_attempt=1,
        total_role_components_reserved=418,role_cap=420,source_SHA256=sha(Path(__file__)))
    write(out/'ACTUAL.json',value);print(json.dumps({k:value[k]for k in ['status','rows','train_rows','inverse_supported_points','inverse_max_supported_error_m']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
