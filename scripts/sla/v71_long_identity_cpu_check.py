"""Use real closed250 and fixed37 evidence to reject cross-endpoint/repeat use."""
import argparse,json,os
from pathlib import Path
import tempfile
from m38_gpu_preflight_v1 import sha
from v71_frozen_core_prepare import run as export
from v71_frozen_train_panel import prepare,measure

CORE="0f7869baf17d8c7e8d08d3d599abda83bcf2dccd71418e17fe5c1b5cac21f66a"
CPU="9eef9e137d463cd2c86cd242ad7baee1939ae504ba6eedca250ec99a28b240cd"

def run(work,output):
    assert os.environ["JAX_PLATFORMS"]=="cpu"and not output.exists()
    cold=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/v71-fe-step0250-cold-20261129-01')
    proof=work/'v71-fe250-prepare.oa77p9tu/CPU250/ACTUAL.json'
    parent=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v6-retention-20261126-01/R4_STEP0200_PROVIDER')
    folder=Path(tempfile.mkdtemp(prefix='negative-identities.',dir=output.parent))
    cases=[]
    operations=[('complete250_cannot_export_as_1K',lambda:export(cold,proof,CORE,parent,folder/'false1K',step=1000),AssertionError),
        ('complete250_cannot_enter_1K_panel',lambda:prepare(work,cold/'PROVIDER',folder/'false1Kpanel',step=1000,cpu_sha=CPU),ValueError),
        ('completed_actual250_panel_cannot_repeat',lambda:measure(work/'V71-FE250-FIXED37-01/REGISTRY.json',
            'e570ec01246c41e8b27f1bfef409711ac6639565d9804d8cc91c92d0525680c1'),ValueError)]
    for name,operation,error in operations:
        try:operation()
        except error as exc:cases.append(dict(case=name,rejected=True,type=type(exc).__name__,reason=str(exc)))
        else:raise AssertionError('Missing semantic identity rejection:'+name)
    assert not list(folder.iterdir())
    value=dict(status='ACTUAL_CLOSED_ENDPOINT_IDENTITY_AND_COMPLETED_FORWARD_REJECTION_CPU_PASS',
        code_sha256=sha(Path(__file__)),closed_actual250_readback_sha256=CORE,provider_cpu_sha256=CPU,cases=cases,
        candidate_destinations_created=0,model_forwards=0,optimizer_invocations=0,physics_integrations=0,
        new_long_checkpoint_or_GPU_qualification_claimed=False)
    output.open('x').write(json.dumps(value,indent=2)+'\n');print(output,sha(output),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('output',type=Path)
    run(**vars(p.parse_args()))
