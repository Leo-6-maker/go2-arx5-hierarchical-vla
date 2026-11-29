"""Seal four predeclared real actor-only packets for cold Core inference checks."""
import argparse,json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK,sha,write

def run(root):
    from v71_c1_combined_reader import build
    prior=root/'CPU_DEPLOY_INPUT24_R2/ACTUAL.json'
    assert json.loads(prior.read_bytes())['status']=='REAL24_DEPLOYMENT_INPUT_PARITY_PASS'
    context=root/'F3_DIAG24_CONTEXT_R2/CONTEXT.private.json'
    rows=json.loads(context.read_bytes())['rows'];assert len(rows)==24
    out=root/'F3_PROVIDER_ACTOR_PACKETS';out.mkdir(mode=0o700)
    target,*_=build(WORK);packets=[]
    # Indices fixed before any outputs: one from each of the four DIAG groups.
    for j in(0,6,12,18):
        row=rows[j];reader,index=target,row['original_row']
        while hasattr(reader,'member'):reader,index=reader.member(index)
        state,_,images,prompt=reader.raw(index)
        assert prompt==row['language']and np.max(np.abs(state-np.asarray(row['state_eef10'])))<1e-7
        p=out/f'actor{j:02d}.npz'
        with p.open('xb')as f:np.savez(f,state_eef10=state,body_rgb=images[0],wrist_rgb=images[1],T_policy_from_mount=np.asarray(row['T_policy_from_mount']))
        packets.append(dict(id=f'DIAG{j:02d}',file=p.name,sha256=sha(p),prompt=prompt,
            noise_id=row['fixed_noise_id'],previous_reference=row['previous_confirmed_command']))
    write(out/'MANIFEST.json',dict(schema='V92_FOUR_REAL_ACTOR_ONLY_PROVIDER_CHECK_PACKETS',packets=packets,
        selections_fixed=[0,6,12,18],context_sha256=sha(context),input_parity_sha256=sha(prior),
        no_phase_objects_teacher_future_or_labels_in_packets=True,cold_provider_calls_max=5,
        initial_STEP0000_qualification_only_not_candidate_screen=True,optimizer_updates=0,physics_ticks=0))
    write(out/'ACTUAL.json',dict(status='FOUR_REAL_ACTOR_ONLY_PACKETS_SEALED_CPU_ONLY',manifest_sha256=sha(out/'MANIFEST.json'),
        packets=len(packets),neural_model_calls=0,optimizer_updates=0,physics_ticks=0))
    print(out/'ACTUAL.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
