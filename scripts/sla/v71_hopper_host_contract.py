"""Narrow PBS placement for the observed node16 CUDA visibility interruption.

Keep the original oneH200/12CPU/225GB contract and all billing checks, adding
only the known working execution host. Never alter the assigned CUDA mask.
"""
from contextlib import contextmanager

BASE="1:ngpus=1:gpu_model=H200:ncpus=12:mem=225GB"


def selection(host):
    if host!="hopper-15":raise ValueError("Only the observed working host is registered for this repair")
    return BASE+":host="+host


@contextmanager
def selected_host_contract(host):
    import v6_dual_source_submit as submit
    import hopper_project_admission as site
    expected=selection(host)
    if submit.H200!=BASE or site.SELECT!=BASE:
        raise ValueError("Original admission contract changed before the cold placement extension")
    # These are process-local expectations used by the same original held
    # and running checks. Source files, site configuration and other jobs
    # are untouched. Restore even if admission or the billing check fails.
    submit.H200=expected;site.SELECT=expected
    try:yield expected
    finally:submit.H200=BASE;site.SELECT=BASE
