"""Release the existing F6 held job through its original admission Journal only."""
import argparse
import json
import os
import subprocess
from contextlib import closing
from pathlib import Path
from scripts.pi0292.durable import OwnerLock
from scripts.sla.hopper_parent_custody import write_once
from hopper_pbs import native, project_grant
from v91_runtime_audit import sha
import v6_dual_source_submit as admission

SELECT = '1:ngpus=1:gpu_model=H200:ncpus=4:mem=16GB'


def reconcile(root):
    assert os.getuid() == 22182
    out = root / 'F6-A-QUAL4-FORMAL250-01'
    with closing(OwnerLock(root / 'SUBMIT.lock')):
        job = json.loads((out / 'JOB.json').read_bytes())['job']
        intent = json.loads((out / 'INTENT.json').read_bytes())
        row = native(job)
        assert row['job_state'] == 'H' and row['Hold_Types'] == 'u'
        assert row['Job_Owner'].split('@')[0] == 'e1192548'
        assert row['project'] == 'CFP04-CF-007' and row['Job_Name'] == 'slaf6ahead250'
        assert row['Resource_List']['select'] == SELECT
        assert row['Resource_List']['walltime'] == '00:30:00'
        assert intent['formal_updates_max'] == 250 and intent['engineering_updates'] == 4
        assert intent['budget_seconds'] == 1800
        assert sha(out / 'job.pbs') == intent['program_sha256']
        assert sha(out / 'BINDING.json') == intent['binding_sha256']
        assert sha(out / 'INPUTS.sha256') == intent['inputs_sha256']
        assert not (out / 'RELEASE.json').exists() and not (out / 'GPU_STARTED.json').exists()
        subprocess.run(['sha256sum', '--status', '-c', str(out / 'INPUTS.sha256')], check=True)
        grant = project_grant(1800)
        write_once(out / 'F6_RESOURCE_READBACK_REPAIR.json', dict(
            job=job, status='EXISTING_HELD_JOB_RECONCILED_NOT_RESUBMITTED',
            original_helper_select=admission.H200, registered_F6_select=SELECT,
            change='Process-local resource expectation; same immutable script, intent, owner and Journal',
            live_grant=grant, optimizer_updates_before_release=0))
        # The shared helper's default belongs to the old full-model course.
        # Configure this process for the F6 registry; historical helper is untouched.
        admission.H200 = SELECT
        actual = admission.admit(out, intent, out / 'job.pbs', 'slaf6ahead250', 1800, grant)
        assert actual == job
        current = native(job)
        write_once(out / 'ACCEPTED_ACTUAL.json', dict(
            status='F6_A_CONDITIONAL_QUAL4_AND_FRESH_FORMAL250_PBS_ACCEPTED_NOT_QUALIFIED_YET',
            job=job, state=current['job_state'], formal_updates_max=250,
            engineering_updates_max=4, code_commit=intent['code_commit'],
            binding_SHA256=intent['binding_sha256'], duplicate_submission=False))
        print(json.dumps(dict(job=job, state=current['job_state'], duplicate_submission=False)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    reconcile(p.parse_args().root)
