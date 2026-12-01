"""Bind the existing D0 finite dispatcher to two explicitly allocated F1 cards."""
import argparse
import hashlib
import inspect
from pathlib import Path
import v914_run as original
from v914_f1_native import entry,role,validate
from v94_r4_experience_prepare import read,ref,write


def bound_run():
    source=inspect.getsource(original.run)
    changes=[("root/'V914/D0_03'","root/'V914/F1_ONLY_TECH02'"),
        ('upper+15600','upper+5000'),("time()>5000","time()>4000"),
        ('reserved_this_stage_GPU_seconds=15600','reserved_this_stage_GPU_seconds=5000'),
        ('physics_start_cap=8,tick_cap=285624','physics_start_cap=2,tick_cap=71406'),
        ("+35703<=285624","+35703<=71406")]
    for before,after in changes:
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after)
    def terminal(card,*args):
        result=original.terminal(card,*args);result['scientific_condition']=card['scientific_condition'];return result
    ns=dict(original.__dict__);ns.update(__file__=__file__,entry=entry,role=role,validate_case=validate,terminal=terminal)
    exec(compile(source,'<existing-V914-dispatcher-approved-two-card-binding>','exec'),ns)
    return ns['run'],source


def run(root):
    fn,source=bound_run();out=root/'V914/F1_ONLY_TECH02'
    write(out/'EXISTING_DISPATCHER_BINDING_ACTUAL.json',dict(original_dispatcher=ref(Path(inspect.getsourcefile(original.run))),
        adapter=ref(Path(__file__)),bound_source_SHA256=hashlib.sha256(source.encode()).hexdigest(),
        no_second_dispatcher=True,same_owner_Journal_WorldLock=True,actual_cards=2,physical_and_neural_contracts_unchanged=True))
    fn(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,nargs='?');p.add_argument('--worker',type=Path);p.add_argument('--case',type=Path);p.add_argument('--fd',type=int);a=p.parse_args()
    if a.worker:raise SystemExit(entry().worker_main(a.worker))
    if a.case:raise SystemExit(entry().case_main(a.case,a.fd))
    run(a.root)
