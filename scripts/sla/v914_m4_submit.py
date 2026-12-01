"""Bind one pre-registered M4 job to the original held-PBS owner/Journal entry."""
import argparse
import inspect
from pathlib import Path
import v913_submit as original


def run(root,binding,commit):
    source=inspect.getsource(original.run)
    before="str(code/'v913_train.py')"
    assert source.count(before)==1
    source=source.replace(before,"str(code/'v914_m4_train.py')")
    ns=dict(original.__dict__)
    exec(compile(source,'<existing-single-PBS-dispatcher-M4-entry-only>','exec'),ns)
    ns['run'](root,binding,commit,'V913-NIGHT-M4-100-01',['M4'],'first')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('binding',type=Path);p.add_argument('commit');a=p.parse_args();run(a.root,a.binding,a.commit)
