"""V9.13 purpose/data checks before accelerator or network imports."""
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned,validate_arrays,matched_visits
from v913_motion import PLAN

DEADLINE=1796445712


def load(path,role):
    b=read(path);g=read(pinned(b['user_allocation']))
    assert b['plan_SHA']==g['plan_SHA']==PLAN and g['new_formal_cap']==9250 and g['new_fixed_cap']==10136
    assert b['original_deadline_epoch']==DEADLINE
    m=next(m for m in b['methods']if m['id']==role)
    if not m['eligible']:raise PermissionError('V913_REGISTERED_METHOD_DEPENDENCY_NOT_READY')
    if role not in ('M1','M2','M3','M5','M4','M6')or m['formal_cap']!=250 or m['fixed_cap']!=432:
        raise PermissionError('V913_REGISTERED_ROLE_REQUIRED')
    with np.load(pinned(b['original_dataset']))as f:original={k:f[k].copy()for k in f.files}
    rows=read(pinned(b['rows']));old,new=validate_arrays(original,rows);visits=np.load(pinned(b['visits']))
    assert np.array_equal(visits,matched_visits(old,new))
    with np.load(pinned(m['dataset']))as f:a={k:f[k].copy()for k in f.files}
    expectedold=np.array([r['origin']=='OLD'for r in rows],bool)
    assert np.array_equal(a['is_old'],expectedold)
    for k in original:
        if k not in ('target_position','target_rotation','x'):assert np.array_equal(a[k],original[k],equal_nan=True),k
    assert a['x'].shape==(414,m['input_dim']) and np.array_equal(a['x'][:,:2336],original['x'])
    allowed=np.array([r['head_train']and r['origin']=='D9'for r in rows])[:,None]&original['common_fit_mask']
    for k in ('target_position','target_rotation'):
        assert np.array_equal(a[k][~allowed],original[k][~allowed],equal_nan=True)
        if m['target']=='TEACHER':assert np.array_equal(a[k],original[k],equal_nan=True)
    if m['base6']:
        proof=read(pinned(b['base6_qualification']));assert proof['passed']and proof['online_causal_port_qualified']
    for name,h in b['code_hashes'].items():assert sha(Path(__file__).parent/name)==h,name
    cpu=read(pinned(b['CPU_qualification']));assert cpu['passed']and role in cpu['qualified_roles']
    return b,m,a,rows,visits
