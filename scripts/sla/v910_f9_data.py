"""Seal the original matched F9 reader from three safe executed D9 episodes."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.pi0292.eval_contract import matrix10
from v97_f9_dataset_contract import audit_native,validate_arrays,matched_visits,read,sha,pinned


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def ref(p):return dict(path=str(p),sha256=sha(p))


def run(root):
    out=root/'V910/F9_DATA_01';assert not out.exists()
    cases=[root/'V910/COLLECTION_ENTRY_01B/V99_D9_F1_COLLECT_ONLY_QUAL_01',
        root/'V910/COLLECTION_ENTRY_02B/V97_D9_F2_FIT_01',
        root/'V910/COLLECTION_ENTRY_03B/V97_D9_F2_HEAD_HELD_01']
    admission=audit_native(cases);assert admission['passed'],admission
    old=root/'V97/F9_OLD_READER_01';audit=read(old/'PUBLIC_ACTUAL.json')
    assert sha(old/'OLD360.npz')==audit['numeric_SHA256'] and sha(old/'ROWS.json')==audit['rows_SHA256']
    with np.load(old/'OLD360.npz',allow_pickle=False)as f:arrays={k:[f[k].copy()]for k in f.files}
    rows=[dict(r,origin='OLD')for r in read(old/'ROWS.json')]
    sources=[]
    for index,case in enumerate(cases,1):
        cache=root/f'V910/F9_CACHE_0{index}';a=read(cache/'ACTUAL.json')
        assert a['passed'] and a['component_START']==a['component_COMPLETE']
        new_rows=read(pinned(a['rows']))
        with np.load(pinned(a['cache']),allow_pickle=False)as f:v={k:f[k].copy()for k in f.files}
        assert len(new_rows)==len(v['x']) and all(r['episode']==case.name for r in new_rows)
        support=v['original_mask'];base=v['base'];target=base.copy();target[support]=v['target'][support]
        bm=np.stack([[matrix10(t)for t in r]for r in base])
        tm=np.stack([[matrix10(t)for t in r]for r in target])
        new=dict(x=v['x'],base_position=bm[...,:3,3],base_rotation=bm[...,:3,:3],
            base_width=.002+.040*base[...,9],target_position=tm[...,:3,3],target_rotation=tm[...,:3,:3],
            target_width=.002+.040*target[...,9],original_mask=support,common_fit_mask=v['common_fit_mask'],
            previous=v['previous'],original_head_train=np.zeros(len(new_rows),bool))
        assert set(new)==set(arrays)
        for k in arrays:arrays[k].append(new[k])
        rows.extend(new_rows);sources.append(ref(cache/'ACTUAL.json'))
    arrays={k:np.concatenate(v,axis=0)for k,v in arrays.items()}
    oldgroups,newgroups=validate_arrays(arrays,rows)
    visits=matched_visits(oldgroups,newgroups)
    assert visits.shape==(250,64)
    out.mkdir(mode=0o700)
    with(out/'DATA.npz').open('xb')as f:np.savez_compressed(f,**arrays)
    with(out/'VISITS.npy').open('xb')as f:np.save(f,visits,allow_pickle=False)
    write(out/'ROWS.json',rows);write(out/'NATIVE_ADMISSION_ACTUAL.json',admission)
    codes=root/'V97/CODE_PAIR_PREP_CPU_04'
    assert all((codes/n).is_file()for n in ['v97_pose_math.py','v97_f9_pair_train.py','v97_f9_dataset_contract.py'])
    version=dict(schema='V910_COLLECTION_LABEL_TRAIN_NATURAL_VERSION_TABLE',
        pinned_plan='c74b489d9057ae519a71d0b4231a2fd3b0894cbc',
        collection_runtime=[ref(c/'EXECUTION_SPEC.json')for c in cases],
        actual_consumption=[ref(c/'native-01/MOBILE_SAMPLES.private.jsonl')for c in cases],
        label_reader=ref(root/'V910/CODE_F9_CACHE_01/v910_f9_cache.py'),
        data_builder=ref(Path(__file__)),training_worker=ref(codes/'v97_f9_pair_train.py'),
        shared_motion_and_jaw_math=ref(codes/'v97_pose_math.py'),
        frozen_parent=read(root/'V97/D9_ROSTER.json')['behavior']['Control_inference'],
        collection_only_differences=['T1_TEACHER_FILTER_ESTIMATE','A2_ONLY_ON_ORIGINAL_L1_EXHAUSTION','STOP_AFTER_FIRST_STICKY_AND_REAL_TERMINAL_RGB'],
        natural_evaluation_contract='ORIGINAL_V97_M250_FULL_TASK_FIXED_FOUR_CARDS',
        natural_execution='ORIGINAL_L1_FULL_H40_P10_G40_NO_A2_NO_T1_NO_TEACHER_NO_COLLECTION_TERMINATION',
        natural_controller_and_physical_guards='SAME_FROZEN_NATIVE_FILES_IN_THE_ORIGINAL_QUALIFIED_CONTRACT',
        natural_entry_qualification_required_before_any_new_natural_card=True,
        no_silent_collection_timing_factor_in_natural_evaluation=True,
        target_domain_post_training_not_zero_shot_transfer=True)
    write(out/'VERSION_TABLE.json',version)
    binding=dict(schema='V97_MATCHED_F9_TRAINING_BINDING',formal_each=250,qualification_updates_total=4,
        actual_allocation=ref(root/'V97/USER_ALLOCATION_ACTUAL.json'),real_D9_admission=ref(out/'NATIVE_ADMISSION_ACTUAL.json'),
        dataset=ref(out/'DATA.npz'),rows=ref(out/'ROWS.json'),visits=ref(out/'VISITS.npy'),
        math_source_SHA256=sha(codes/'v97_pose_math.py'),worker_SHA256=sha(codes/'v97_f9_pair_train.py'),
        dataset_contract_SHA256=sha(codes/'v97_f9_dataset_contract.py'),
        execution_deadline_epoch=1796445712,version_table=ref(out/'VERSION_TABLE.json'),
        sampling_seed=539701,parameter_seed=539700,cache_sources=sources,
        no_new_SLA_Control_or_Adam_loaded=True,no_new_scientific_factor=True)
    write(out/'CORE_BINDING.json',binding)
    from v97_f9_dataset_contract import load_binding
    checked=load_binding(out/'CORE_BINDING.json');assert np.array_equal(checked[3],visits)
    summary=dict(schema='V910_THREE_REAL_D9_PLUS_OLD360_READER_ACTUAL',passed=True,
        total_rows=len(rows),old_rows=360,old_TRAIN=282,old_protected_other=78,
        genuine_TRAIN={ep:len(ids)for ep,ids in newgroups.items()},
        correction_heldout_rows=sum(r['origin']=='D9'and not r['head_train']for r in rows),
        sampling_each_step=dict(old_TRAIN=48,new_genuine_TRAIN=16),matched_visits_shape=list(visits.shape),
        new_label_only_real_consumed_P10=True,old360_features_reused_no_reinference=True,
        original_mask_points=int(arrays['original_mask'].sum()),common_fit_mask_points=int(arrays['common_fit_mask'].sum()),
        actual_original_reader_pass_before_JAX=True,binding=ref(out/'CORE_BINDING.json'),
        native_admission=ref(out/'NATIVE_ADMISSION_ACTUAL.json'),version_table=ref(out/'VERSION_TABLE.json'),
        physics_ticks=0,model_calls=0,optimizer_updates=0,PBS_submissions=0)
    write(out/'ACTUAL.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
