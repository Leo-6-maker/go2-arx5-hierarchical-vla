"""M4's current measured six features, using the qualified NumPy-only port."""
from pathlib import Path
import numpy as np
from v914_probe_math import base6


def current(record,tick,mean,std):
    if record['native_end_step']!=tick:raise ValueError('M4_CURRENT_OBSERVATION_TICK_REQUIRED')
    M=np.asarray(record['measured_MPC_mount'],float);v=np.asarray(record['qvel'],float)
    if M.shape!=(4,4)or v.ndim!=1 or len(v)<6 or not np.isfinite(M).all()or not np.isfinite(v).all():
        raise ValueError('M4_CURRENT_MEASUREMENT_INVALID')
    result=base6(record,tick);value=(result-np.asarray(mean))/np.asarray(std)
    if value.shape!=(6,)or not np.isfinite(value).all():raise ValueError('M4_NORMALIZED_FEATURE_INVALID')
    return result,value.astype(np.float32)


def qualify(root):
    import copy
    import inspect
    import subprocess
    import sys
    from v94_r4_experience_prepare import read,ref,write
    from v911_study import Inputs
    from v913_base6 import from_record
    out=root/'V914/M4_FEATURE_PORT_01';out.mkdir()
    prepared=root/'V913/BASE6_PREPARED_01';db=Inputs(root)
    with np.load(prepared/'BASE6.private.npz')as f:a={k:f[k].copy()for k in f.files}
    rows=[];original=[];unknown=0
    for i in range(414):
        c=read(Path(db.catalog[i]['context']['path']));sample=next(s for s in c['two_samples']if s['native_end_step']==c['native_step'])
        rows.append(dict(row=i,native_step=c['native_step'],sample=sample))
        original.append(from_record(sample,c['native_step']))
        unknown+=c['context_status']=='UNKNOWN'
    write(out/'CURRENT_SAMPLES.private.json',rows)
    with(out/'EXPECTED.private.npz').open('xb')as f:
        np.savez_compressed(f,raw414=np.stack(original),normalized414=a['all414'],mean=a['mean'],std=a['std'])
    write(out/'SOURCE_STAGE_ACTUAL.json',dict(passed=True,rows=414,missing_current_features=0,
        original_unknown_ACK_rows_preserved=unknown,original_SciPy_measurement=ref(Path(inspect.getsourcefile(from_record))),
        original_base6_bank=ref(prepared/'BASE6.private.npz'),current_source_catalog=ref(root/'V911/INPUTS_01/CATALOG.private.json'),
        source=ref(Path(__file__)),model_calls=0,physics_ticks=0,optimizer_updates=0))
    native='/var/cache/users/liuyu-nfs/Projects/go2-arx5/PI0290/runtime/venv/bin/python'
    subprocess.run([native,'-B',str(Path(__file__)),'native',str(root)],check=True)


def native(root):
    import copy,inspect,sys
    from v94_r4_experience_prepare import read,ref,write
    out=root/'V914/M4_FEATURE_PORT_01';rows=read(out/'CURRENT_SAMPLES.private.json')
    with np.load(out/'EXPECTED.private.npz')as f:a={k:f[k].copy()for k in f.files}
    raw=[];norm=[];negative=0
    for x in rows:
        r,n=current(x['sample'],x['native_step'],a['mean'],a['std']);raw.append(r);norm.append(n)
        if x['row']in [0,61,360,381,402]:
            for tick in [x['native_step']-25,x['native_step']+25]:
                try:current(x['sample'],tick,a['mean'],a['std'])
                except ValueError as e:assert str(e)=='M4_CURRENT_OBSERVATION_TICK_REQUIRED';negative+=1
                else:raise AssertionError('NONCURRENT_SAMPLE_ADMITTED')
    raw=np.stack(raw);norm=np.stack(norm)
    raw_error=float(np.abs(raw-a['raw414']).max());normalized_error=float(np.abs(norm-a['normalized414']).max())
    assert raw_error<=1e-12 and normalized_error<=1e-6
    write(out/'NATIVE_ACTUAL.json',dict(passed=True,actual_native_interpreter=sys.executable,
        real_current_boundaries=414,raw_max_error=raw_error,normalized_max_error=normalized_error,
        raw_atol=1e-12,normalized_atol=1e-6,wrong_tick_negatives=negative,
        source_stage=ref(out/'SOURCE_STAGE_ACTUAL.json'),port=ref(Path(__file__)),
        original_qualified_NumPy_definition=ref(Path(inspect.getsourcefile(base6))),
        source_fields_only=['native_end_step','measured_MPC_mount','qvel'],
        no_future_ACK_object_or_phase_read=True,no_SciPy_required_in_native_port=True,
        historical_current_observations_not_new_native_measurements=True,
        new_method_actor_and_physics_qualification_not_claimed=True,model_calls=0,physics_ticks=0,optimizer_updates=0))
    print('M4_REAL_NATIVE_FEATURE_PORT_PASS',raw_error,normalized_error,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','native']);p.add_argument('root',type=Path);a=p.parse_args()
    (qualify if a.mode=='source'else native)(a.root)
