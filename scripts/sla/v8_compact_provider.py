"""Materialize exact Go2 FE inference IO beside protected R4 shared references.

This prepares a new representation; it deletes nothing. It cannot justify
retiring complete three-domain training checkpoints or their optimizer state.
"""
import argparse,hashlib,json,os
from pathlib import Path
import shutil,stat
from m38_gpu_preflight_v1 import pin,read,require,sha
from scripts.pi0292.durable import write

R4="e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e"
CPU={250:"9eef9e137d463cd2c86cd242ad7baee1939ae504ba6eedca250ec99a28b240cd",
 1000:"8b8d4b31c29b93d14a5b567b42a871ccea8aa485a5895cd7f283981d551d9b52",
 5000:"c3714640e50d01a253c653b060435b1ce8017914b58c58ad22fd2fbc3c78fbb5"}
PROJECT=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02')

def prepare(parent,source,step,destination):
    require(step in CPU and not destination.exists(),"Only a new registered complete FE materialization")
    require(destination.parent.resolve().is_relative_to(PROJECT.resolve()),"Project-owned new destination only")
    require(source.resolve()==(PROJECT/f'v71-fe-step{step:04d}-cold-20261129-01/PROVIDER').resolve(),"Exact known closed source")
    old=read(pin(parent/'CHECKPOINT.json',R4));proof=read(pin(source/'CPU_PROVIDER_READBACK.json',CPU[step]))
    manifest=read(pin(source/'CHECKPOINT.json',proof['provider']['sha256']))
    require(proof['step']==step and proof['serialized_shared_and_LoRA_arrays_equal_R4']==21
        and proof['provider_array_ABI_equal_R4']and manifest['fe_model_id']==f'FROZEN_EXPERT_{step}'
        and manifest['role']=='V71_FROZEN_SHARED_EXPERT',"Independent full-state/ABI source proof required")
    r4rows={r['key']:r for r in old['arrays']};require(len(manifest['arrays'])==len(r4rows)==29,"Original29 arrays")
    destination.mkdir(mode=0o700)
    files=[];shared=private=0
    for row in manifest['arrays']:
        original=r4rows[row['key']]
        require(all(row[k]==original[k]for k in('file','key','shape','dtype')),"Original provider ABI changed")
        relative=Path(row['file']);require(not relative.is_absolute()and'..'not in relative.parts,"Scoped original file path")
        src=pin(source/relative,row['sha256']);dst=destination/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        info=src.stat();shared_row=row['key'].startswith("['parameters']['shared']")
        if shared_row:
            require(row['sha256']==original['sha256'],"FE shared/LoRA is not the protectedR4 bytes")
            target=pin(parent/relative,original['sha256']).resolve();os.symlink(target,dst);shared+=1
            mode='PROTECTED_R4_REFERENCE'
        else:
            require(row['key'].startswith("['parameters']['target']"),"Unknown domain/parameter")
            shutil.copyfile(src,dst);target=dst.resolve();private+=1;mode='PRIVATE_IO_BYTE_COPY'
        pin(dst,row['sha256'])
        files.append(dict(file=str(relative),key=row['key'],sha256=row['sha256'],mode=mode,
            canonical_target=str(target),source=str(src),source_device=info.st_dev,source_inode=info.st_ino,
            source_nlink=info.st_nlink,source_allocated_bytes=info.st_blocks*512,source_is_symlink=src.is_symlink()))
    require((shared,private)==(21,8),"All original partitions must be present")
    shutil.copyfile(source/'CHECKPOINT.json',destination/'CHECKPOINT.json')
    shutil.copyfile(source/'CPU_PROVIDER_READBACK.json',destination/'CPU_PROVIDER_READBACK.json')
    require(sha(destination/'CHECKPOINT.json')==proof['provider']['sha256'],"Original model identity must remain byte exact")
    result=dict(status='GO2_PRIVATE_IO_PLUS_PROTECTED_R4_REFERENCES_MATERIALIZED_NOT_YET_INFERENCE_VERIFIED',
        code_sha256=sha(Path(__file__)),step=step,source=str(source),destination=str(destination),
        R4=dict(path=str(parent),manifest_sha256=R4),source_CPU_proof_sha256=CPU[step],
        unchanged_manifest_sha256=proof['provider']['sha256'],unchanged_checkpoint_identity=manifest['checkpoint_sha256'],
        private_arrays=private,shared_or_LoRA_references=shared,files=files,
        private_payload_allocated_bytes=sum(p.stat().st_blocks*512 for p in destination.rglob('*')if p.is_file()and not p.is_symlink()),
        exact_saved_parameter_bytes_verified=True,inference_outputs_verified=False,
        full_three_domain_checkpoint_retirement_eligible=False,source_payloads_deleted=0,
        model_forwards=0,optimizer_invocations=0,physics_integrations=0)
    write(destination/'COMPACT_MATERIALIZATION_ACTUAL.json',result)
    print(destination/'COMPACT_MATERIALIZATION_ACTUAL.json',sha(destination/'COMPACT_MATERIALIZATION_ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('source',type=Path);p.add_argument('step',type=int,choices=CPU)
    p.add_argument('destination',type=Path);prepare(**vars(p.parse_args()))
