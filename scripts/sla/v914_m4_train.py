"""Original registered M4 course with an explicit zero-column initialization audit."""
import argparse
import os
from pathlib import Path
import numpy as np
from v913_contract import load,read,sha,pinned
from v97_f9_pair_train import write
import v913_train as original


def run(binding,out,role,mode):
    b,m,*_=load(binding,role)
    assert role=='M4'and m['base6']and m['precursor']=='M3'
    assert os.environ.get('PBS_JOBID')
    assert read(pinned(b['native_base6_port']))['passed']
    import v913_head_math as math
    import v97_pose_math as shared
    initialize=math.initialize
    def audited(key,base6=False):
        assert base6
        p=initialize(key,True);control=shared.initialize_head(key)
        assert np.array_equal(np.asarray(p['w1'][:2336]),np.asarray(control['w1']))
        assert not np.any(np.asarray(p['w1'][2336:]))
        assert all(np.array_equal(np.asarray(p[k]),np.asarray(control[k]))for k in p if k!='w1')
        import jax
        assert sum(v.size for v in jax.tree.leaves(p))==737560
        if out.exists()and not(out/'M4_INITIALIZATION_RULE_ACTUAL.json').exists():
            write(out/'M4_INITIALIZATION_RULE_ACTUAL.json',dict(passed=True,seed=539700,
                original2336_columns_and_other_parameters_exact=True,new_six_columns_exact_zero=True,
                parameters=737560,new_parameters=1536,no_failed_checkpoint_or_Adam_loaded=True))
        return p
    math.initialize=audited
    # Original cold exec/restore path continues through this same audited entry.
    original.__file__=__file__
    original.run(binding,out,role,mode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binding',type=Path);p.add_argument('out',type=Path);p.add_argument('role');p.add_argument('mode');a=p.parse_args()
    preexisting=a.out.exists()
    try:run(a.binding,a.out,a.role,a.mode)
    except BaseException as e:
        if a.out.exists()and(a.out/'GPU_STARTED.json').exists()and not(a.out/'FAILURE.json').exists()and not(a.mode=='qual'and preexisting):
            if read(a.out/'GPU_STARTED.json')['job']==os.environ.get('PBS_JOBID'):
                write(a.out/'FAILURE.json',dict(type=type(e).__name__,error=str(e),mode=a.mode,unknown_not_replayed=True))
        raise
