"""Use the original terminal/full-state exporter for the separate M4 job."""
import argparse
import inspect
from pathlib import Path
import v913_checkpoint_transfer as original


def run(root):
    source=inspect.getsource(original.run)
    changes=[("first=root/'V913-NIGHT-FIRST4-100-01'","first=root/'V913-NIGHT-M4-100-01'"),
             ("b=root/'V913/READY_01/HOPPER_BINDING.json'","b=root/'V913/READY_M4_01/HOPPER_BINDING.json'"),
             ("['QUALIFICATION_ACTUAL.json','INITIAL.json','GPU_STARTED.json'", "['M4_INITIALIZATION_RULE_ACTUAL.json','QUALIFICATION_ACTUAL.json','INITIAL.json','GPU_STARTED.json'")]
    for before,after in changes:
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after)
    ns=dict(original.__dict__);exec(compile(source,'<existing-terminal-state-exporter-M4-members-only>','exec'),ns);ns['run'](root,'M4',100)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
