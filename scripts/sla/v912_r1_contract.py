"""R1 purpose/real data/full-136-role admission before accelerator import."""
from pathlib import Path
import numpy as np
from v97_f9_dataset_contract import read,sha,pinned,validate_arrays,matched_visits

PLAN='324fa04ad8cdb434f6bae8b752c94e7b7275fb22'
DEADLINE=1796445712


def load(path):
    b=read(path);g=read(pinned(b['user_allocation']))
    if not(g.get('actual_grant')and g['plan_SHA']==PLAN and g['formal_R1_max']==250 and g['fixed_R1_components_max']==432):
        raise PermissionError('ACTUAL_V912_R1_SCIENTIFIC_ALLOCATION_REQUIRED_BEFORE_MODEL_IMPORT')
    if b['schema']!='V912_R1_ACTUAL_COLD_BINDING'or b['formal_steps_max']!=250 or b['engineering_updates_max']!=2:
        raise ValueError('R1_ORIGINAL_SINGLE_FACTOR_AND_QUAL2_REQUIRED')
    if b['execution_deadline_epoch']!=DEADLINE:raise ValueError('ORIGINAL_DEADLINE_CHANGED')
    a=read(pinned(b['native_data_admission']))
    if not a['passed']or len(a['episodes'])!=3:raise PermissionError('REAL_THREE_SAFE_GENUINE_EPISODES_REQUIRED')
    with np.load(pinned(b['dataset']),allow_pickle=False)as f:arrays={k:f[k].copy()for k in f.files}
    rows=read(pinned(b['rows']));old,new=validate_arrays(arrays,rows)
    visits=np.load(pinned(b['visits']),allow_pickle=False)
    if not np.array_equal(visits,matched_visits(old,new)):raise ValueError('R1_ORIGINAL250_VISITS_CHANGED')
    if any(not rows[i]['head_train']for i in visits.ravel()):raise ValueError('REGRESSION_ROW_IN_TRAINING_VISITS')
    roster=read(pinned(b['evaluation_roster']))
    if len(roster['rows'])!=136 or roster['head_calls_max']!=408 or len(roster['full_checks'])!=8:
        raise ValueError('R1_FIXED136X3_PLUS24_REQUIRED')
    if len({r['id']for r in roster['rows']})!=136:raise ValueError('DUPLICATE_EVALUATION_ID')
    for r in roster['full_checks']:
        if r['step']not in (0,100,250)or r['id']not in {x['id']for x in roster['rows']}:
            raise ValueError('FULL_CHECK_MUST_REPLACE_SAME_INPUT_ENDPOINT_HEAD_CALL')
    pinned(b['baseline_vector']);pinned(b['method']);pinned(b['original_scorer'])
    for ref in b['frozen_behavior'].values():
        if isinstance(ref,dict)and'path'in ref and'sha256'in ref:pinned(ref)
    for name,digest in b['code_hashes'].items():
        if sha(Path(__file__).parent/name)!=digest:raise ValueError('R1_COLD_CODE_CHANGED:'+name)
    return b,arrays,rows,visits,roster
