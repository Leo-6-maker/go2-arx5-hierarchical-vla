"""Read only the proposed V65 STEP2800 three-blob retirement and its closure.

No deletion, move, model restoration, optimization or state mutation is present.
The coordinator must still independently hash the large blobs and resolve live
consumers before any separately authorized retirement.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


BASE = Path("/hpctmp/e1192548/SLA-HOPPER-ARX5-V6-20261126-01/recovery-adapt-v65-quota-20261127-01")
CAPSULE = BASE/"SLA-HOPPER-V65-RECOVERY-3K-20261127-01-from-2500"
SUCCESSOR = BASE/"SLA-HOPPER-V65-RECOVERY-3K-20261127-01-from-2800"
SEAL = "d402c4347a7ce0d0005020083d09d4646f7e8c3540d999cc9d2f0bdb9814e750"
TERMINAL = "bcfb7eec414e2027443d543307d519152057f01dbf1dcebd7c2d4b789ead0313"
SUCCESSOR_SEAL = "6def8f651196a0e5f07bb4e4f99a5c7c5edd2cd5f5f3690d7d47eb847f39dea5"
SUCCESSOR_TERMINAL = "0d704535f176756a30bd2e406d0924290a1122b343153cc1f17805b2010e838f"
FILES = {
    "ocdbt.process_0/d/eaa1958c8b5d9179ed9d11ce471895be": "86073b137c15814a4252a3ef3d5fd9863c0ddc06fa466d1d9a09eb1fffaaa6f0",
    "ocdbt.process_0/d/cc75aced992ac13083581521279e7cc7": "02ee4aac43f6281b3ee8f1cf3975a60bb1f88bb175027a43ee69ce35093ed30c",
    "ocdbt.process_0/d/dcd53749941c21030c7e5b1fb550fa61": "f5651694c433e8d64ac32798147bc0bd7c7e9ea13b626464f0fb4ccecfaddc37",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None and digest(data) != expected:
        raise ValueError(f"Original metadata identity changed: {path}")
    return dict(path=str(path), sha256=digest(data), value=json.loads(data))


def run():
    group = CAPSULE/"run/STEP2800"
    metadata = {
        "candidate_job": read(CAPSULE/"JOB.json"),
        "candidate_terminal": read(CAPSULE/"run/TERMINAL.json", TERMINAL),
        "candidate_seal": read(CAPSULE/"run/STEP2800_SEALED.json", SEAL),
        "candidate_binding": read(CAPSULE/"BINDING.json"),
        "successor_job": read(SUCCESSOR/"JOB.json"),
        "successor_terminal": read(SUCCESSOR/"run/TERMINAL.json", SUCCESSOR_TERMINAL),
        "successor_seal": read(SUCCESSOR/"run/STEP3000_SEALED.json", SUCCESSOR_SEAL),
        "successor_binding": read(SUCCESSOR/"BINDING.json"),
    }
    boundary = metadata["successor_binding"]["value"]["previous_boundary"]
    if boundary != dict(path=str(CAPSULE), seal=SEAL, step=2800, terminal=TERMINAL):
        raise ValueError("The completed successor does not use this exact retired boundary")
    if metadata["candidate_terminal"]["value"]["status"] != "MANAGED_CHECKPOINT_SEGMENT":
        raise ValueError("The intermediate source did not close at its finite boundary")
    final = metadata["successor_terminal"]["value"]
    if final["status"] != "FORMAL_V65_3K_COMPLETE" or final["formal_updates"] != 3000:
        raise ValueError("The self-contained final endpoint has not completed")
    seal = metadata["candidate_seal"]["value"]
    records = []
    for relative, original_hash in seal["files"].items():
        path = group/relative
        if not path.resolve().is_relative_to(group.resolve()) or path.is_symlink():
            raise ValueError("A sealed member escaped the exact project endpoint")
        st=path.stat()
        if st.st_uid != os.getuid():
            raise ValueError("Only this caller's exact Hopper project files are inspected")
        selected=relative in FILES
        if selected and FILES[relative] != original_hash:
            raise ValueError("The minimal blob's original SHA changed")
        if selected and (st.st_size <= 1024**2 or st.st_nlink != 1):
            raise ValueError("The minimal candidate is no longer an independent large data blob")
        if not selected and digest(path.read_bytes()) != original_hash:
            raise ValueError("Preserved metadata/small state bytes changed")
        records.append(dict(path=str(path), relative=relative, bytes=st.st_size, allocated_bytes=st.st_blocks*512,
            device=st.st_dev,inode=st.st_ino,nlink=st.st_nlink,uid=st.st_uid,
            original_expected_sha256=original_hash,proposed_large_blob_only=selected,
            bytes_rehashed_now=not selected))
    if len(records)!=14 or sum(x["proposed_large_blob_only"]for x in records)!=3:
        raise ValueError("The original exact 14-member/3-large-blob population changed")
    pbs={}
    qstat=shutil.which("qstat") or "/opt/pbs/bin/qstat"
    for job in ("737920.hopper-m-02","737978.hopper-m-02"):
        p=subprocess.run([qstat,"-xf",job],capture_output=True,text=True,timeout=20)
        pbs[job]=dict(returncode=p.returncode,lines=[x.strip()for x in p.stdout.splitlines()if any(t in x for t in (
            "Job Id:","job_state =","Exit_status =","resources_used.walltime =","stime =","obittime =","Job_Owner =","project ="))],stderr=p.stderr)
    errors=[]
    opened=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            for fd in (p/"fd").iterdir():
                try:
                    target=os.readlink(fd).removesuffix(" (deleted)")
                    if target.startswith(str(group)+"/"):opened.append(dict(pid=int(p.name),fd=str(fd),target=target))
                except FileNotFoundError:pass
        except PermissionError as exc:
            try:
                comm=(p/"comm").read_text().strip()
                fields=[x for x in (p/"status").read_text().splitlines()if x.startswith(("Name:","State:","Uid:","Gid:","TracerPid:"))]
            except OSError:comm,fields="UNREADABLE",[]
            errors.append(dict(pid=int(p.name),path=exc.filename,errno=exc.errno,error=type(exc).__name__,
                comm=comm,status_fields=fields,descriptor_coverage="UNKNOWN_NOT_PROVEN_ABSENT"))
        except (FileNotFoundError,ProcessLookupError):pass
    return dict(status="MINIMAL_STEP2800_THREE_BLOB_READ_ONLY_REVIEW_NOT_DELETION",candidate=str(group),
        metadata=metadata,all_members=records,suggested_minimal_payload=[r for r in records if r["proposed_large_blob_only"]],
        preserve_all_other_members=[r for r in records if not r["proposed_large_blob_only"]],
        PBS=pbs,current_observed_open_candidate_descriptors=opened,open_reference_errors=errors,
        proposed_allocated_bytes=sum(r["allocated_bytes"]for r in records if r["proposed_large_blob_only"]),
        complete_3000_payload_independently_rehashed_or_restored_this_entry=False,
        final_3000_successor_contract_bound=True,current_candidate_large_blob_SHA256_verified=False,
        deletion_ready=False,deleted_files=0,moved_files=0,model_calls=0,optimizer_updates=0,PBS_submissions=0)


if __name__=="__main__":print(json.dumps(run(),indent=2,allow_nan=False))
