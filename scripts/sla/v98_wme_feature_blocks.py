"""Fixed, post-result mechanism diagnostic; no new formal model selection.

Reuses the original task prediction reader, masks, grouped folds and lambda.
Every added contrast has 41 input columns; withheld feature blocks are zeros.
"""
import argparse
import hashlib
import inspect
from pathlib import Path
import v98_wme_task_predict as original
from v94_r4_experience_prepare import read,ref,write


def rebound(function,changes):
    source=inspect.getsource(function)
    for a,b in changes:
        assert source.count(a)==1,a;source=source.replace(a,b)
    namespace=dict(function.__globals__);namespace['__file__']=__file__
    exec(compile(source,'<V98-matched-zero-feature-block-diagnostic>','exec'),namespace)
    return namespace[function.__name__],hashlib.sha256(source.encode()).hexdigest()


def run(root):
    path="root/'V98/WM_E_TASK_01'";target="root/'V98/WM_E_BLOCKS_01'"
    prepare,_=rebound(original.prepare,[(path,target)])
    prepare(root)
    out=root/'V98/WM_E_BLOCKS_01'
    write(out/'BLOCKS_PRESPEC_BEFORE_RESULTS.json',dict(source=ref(Path(__file__)),
        previous_all_features_result_already_seen=ref(root/'V98/WM_E_TASK_01/PUBLIC_ACTUAL.json'),
        status='POST_RESULT_FIXED_MECHANISM_DIAGNOSTIC_NOT_CONFIRMATORY_REPLICATION',
        identical_41_input_columns_all_contrasts=True,zeroed_unexposed_columns=True,
        blocks=dict(C_ZERO=[],C_BASE=[0,6],C_HISTORY=[6,20],C_TRACK=[20,26]),
        same_scenes_mask_targets_noise_free_closed_form_lambda1=True,
        no_hyperparameter_or_feature_subset_search=True,no_F10_admission_or_new_controller_changes=True))
    old="predicted=dict(B0=np.asarray([r['B0']for r,t in zip(rows,test)if t]),B1=np.asarray([r['B1']for r,t in zip(rows,test)if t]),B2=B2,B3=B3)"
    new=old+'''
            for name,indices in [('C_ZERO',[]),('C_BASE',range(0,6)),('C_HISTORY',range(6,20)),('C_TRACK',range(20,26))]:
                features=np.zeros_like(E);features[:,list(indices)]=E[:,list(indices)]
                predicted[name]=fit(np.c_[X,features],Y,train,test);fit_count+=1
            assert np.max(abs(predicted['C_ZERO']-B2))<1e-10
'''
    worker,digest=rebound(original.run,[(path,target),(old,new)])
    write(out/'REBOUND_FUNCTION_IDENTITY.json',dict(source=ref(Path(__file__)),original=ref(Path(original.__file__)),rebound_SHA256=digest))
    worker(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
