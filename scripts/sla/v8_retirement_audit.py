"""Read-only, project-scoped checkpoint retirement inventory for V8.

This tool never deletes, moves, writes remote files, changes mounts or ownership,
loads a model, restores an optimizer, or submits work.  Its candidate list is not
permission to delete. Unknown dependencies and incomplete reconstruction remain
explicit blockers. Run via stdin if no remote code copy is desired.
"""

import argparse
from collections import Counter, defaultdict
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys


HPC_BASE = Path("/hpctmp/e1192548/SLA-HOPPER-ARX5-V6-20261126-01")
HPC_WM02 = Path("/scratch/e1192548/Projects/GR00T-WBC/runs/WM02")
CORE_BASE = Path("/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02")
CORE_R4 = Path("/var/tmp/sla-interface-v1-e0.zR0vKd/v6-retention-20261126-01/R4_STEP0200_PROVIDER")
R4_MANIFEST = "e825a48ed540b5d4d6c3623da24ac56d5aa3b51f2bf3aa488b313f21e044da5e"
PREFIXES = ("v7-", "v71-fe-", "recovery-adapt-v65", "sla-v65-", "SLA-HOPPER-V65-", "v65-")
METADATA_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".sh", ".pbs", ".py"}
PROTECTED_TOKENS = ("R4_STEP0200", "R4-200", "R5-200", "MAIN3800", "MAIN3.8K", "M1000", "assets.verified", "foundation-layout", "TRAIN-069")
CHECKPOINT = re.compile(r"^(STEP|step|phase)(\d{4,6})$")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(4*1024**2):
            h.update(block)
    return h.hexdigest()


def under(path, roots):
    return any(path.is_relative_to(root) for root in roots)


def discover(site, explicit, allow_root_owned):
    allowed = (HPC_BASE, HPC_WM02) if site == "hopper" else (CORE_BASE, CORE_R4)
    roots = []
    if explicit:
        roots = [Path(p).resolve(strict=True) for p in explicit]
    else:
        for base in allowed:
            if base == CORE_R4:
                continue
            if base.is_dir():
                roots.extend(p.resolve() for p in base.iterdir()
                             if p.is_dir() and not p.is_symlink() and p.name.startswith(PREFIXES))
        if site == "hopper":
            # V7-A and B6 names are known from pinned historical receipts.
            for name in ("v7-formal.HcqV3w", "v7-parent-anchor-formal.JidWBc", "v7-b6-continue250.kWS3eY"):
                p = HPC_BASE/name
                if p.is_dir(): roots.append(p.resolve())
    roots = sorted(set(roots))
    for p in roots:
        accepted_uid = p.stat().st_uid == os.getuid() or (allow_root_owned and explicit and p.stat().st_uid == 0)
        if not under(p, allowed) or not accepted_uid:
            raise ValueError(f"Not an explicitly scoped project-owned root: {p}")
    return roots


def own_open_references(roots):
    opened, inaccessible, processes, active_configs = defaultdict(list), [], [], []
    proc = Path("/proc")
    for p in proc.iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid != os.getuid(): continue
            argv = (p/"cmdline").read_bytes().split(b"\0")
            selected = []
            for raw in argv:
                if len(raw) < 4096:
                    s = raw.decode(errors="replace")
                    if s.startswith("/") and any(s.startswith(str(root)+"/") for root in roots): selected.append(s)
                    path=Path(s) if s.startswith("/") else None
                    if path is not None and path.suffix in (".json",".yaml",".yml",".sh",".pbs",".py"):
                        allowed_config=(s.startswith(str(HPC_BASE)+"/") or s.startswith(str(HPC_WM02)+"/")
                            or s.startswith(str(CORE_BASE)+"/") or s.startswith("/var/tmp/sla-interface-v1-e0.zR0vKd/")
                            or s.startswith("/var/tmp/sla-v6-core-uid2009-owned-20261118/"))
                        try:
                            if allowed_config and path.is_file() and path.stat().st_size <= 2*1024**2:
                                content=path.read_text(errors="replace")
                                referenced=[str(root)for root in roots if str(root) in content]
                                active_configs.append(dict(pid=int(p.name),path=str(path),sha256=sha(path),referenced_scope_roots=referenced))
                        except OSError:pass
            if selected: processes.append(dict(pid=int(p.name), referenced_project_paths=selected))
            for fd in (p/"fd").iterdir():
                try:
                    target = os.readlink(fd)
                    clean = target.removesuffix(" (deleted)")
                    if clean.startswith("/") and under(Path(clean), roots):
                        opened[clean].append(dict(pid=int(p.name), fd=fd.name, already_unlinked=target.endswith(" (deleted)")))
                except FileNotFoundError: pass
        except (PermissionError, OSError) as exc:
            inaccessible.append(dict(pid=int(p.name), reason=type(exc).__name__))
    return dict(opened), inaccessible, processes, active_configs


def scan(roots, limit, allow_root_owned):
    payloads, metadata, errors, seen_paths = [], [], [], set()
    for root in roots:
        stack = [root]
        while stack:
            directory = stack.pop()
            try:
                entries = list(os.scandir(directory))
            except OSError as exc:
                errors.append(dict(path=str(directory), error=type(exc).__name__)); continue
            for item in entries:
                p = Path(item.path)
                if str(p) in seen_paths: continue
                seen_paths.add(str(p))
                if len(seen_paths) > limit:
                    raise ValueError("Bounded project file limit exceeded; narrow the explicit root list")
                try:
                    st = item.stat(follow_symlinks=False)
                    if stat.S_ISLNK(st.st_mode):
                        errors.append(dict(path=str(p), error="SYMLINK_NOT_FOLLOWED")); continue
                    if st.st_uid != os.getuid() and not (allow_root_owned and root.stat().st_uid == 0 and st.st_uid == 0):
                        errors.append(dict(path=str(p), error="OTHER_OWNER_NOT_INSPECTED")); continue
                    if stat.S_ISDIR(st.st_mode):
                        if len(p.relative_to(root).parts) < 14: stack.append(p)
                        else: errors.append(dict(path=str(p), error="MAX_DEPTH"))
                        continue
                    if not stat.S_ISREG(st.st_mode): continue
                    parts = p.relative_to(root).parts
                    boundary = next((i for i,x in enumerate(parts[:-1]) if CHECKPOINT.match(x)), None)
                    provider = "parameters" in parts[:-1] and p.suffix in (".npy", ".pt", ".safetensors")
                    legacy = p.name in ("optimizer.pt", "target_parameters.pt")
                    if boundary is not None or provider or legacy:
                        payloads.append(dict(path=str(p), root=str(root), bytes=st.st_size,
                            allocated_bytes=st.st_blocks*512, device=st.st_dev, inode=st.st_ino,
                            nlink=st.st_nlink, uid=st.st_uid, mtime_ns=st.st_mtime_ns,
                            group=str(root.joinpath(*parts[:boundary+1])) if boundary is not None else str(p.parent),
                            payload_kind="COMPLETE_TRAINING_ENDPOINT_MEMBER" if boundary is not None else "INFERENCE_PARAMETER"))
                    elif p.suffix in METADATA_SUFFIXES and st.st_size <= 2*1024**2:
                        metadata.append(p)
                except OSError as exc:
                    errors.append(dict(path=str(p), error=type(exc).__name__))
    return payloads, metadata, errors, len(seen_paths)


def current_queue(site):
    if site != "hopper": return dict(applicable=False)
    try:
        r = subprocess.run(["qstat", "-u", "e1192548"], text=True, capture_output=True, timeout=25)
        return dict(returncode=r.returncode, stdout=r.stdout, stderr=r.stderr,
                    queue_empty=(r.returncode == 0 and not r.stdout.strip()))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(error=type(exc).__name__, queue_empty=None)


def retirement_policy(group, roots):
    path = Path(group)
    text = str(path)
    if any(t in text for t in PROTECTED_TOKENS):
        return "PERMANENTLY_PROTECTED_OR_REQUIRES_EXPLICIT_DEPENDENCY_REVIEW", ["PROTECTED_BASE_OR_COUNTERFACTUAL_IDENTITY"]
    if "partition-counterfactual" in text:
        return "NECESSARY_PARAMETER_PARTITION_COUNTERFACTUAL_PROTECTED", ["EXPERT_AND_IO_CAUSAL_PARTITION_CONTROL"]
    step = CHECKPOINT.match(path.name)
    number = int(step[2]) if step else None
    if "v71-fe" in text:
        if number in (100,250,500,1000,5000) or any(t in text for t in ("step0100", "step0250", "step1000", "step5000")):
            return "ACTIVE_OR_NECESSARY_FE_MECHANISM_ENDPOINT_PROTECTED", ["CURRENT_100_250_500_1K_5K_MECHANISM_OR_EVALUATION_CONSUMER", "NO_SELF_CONTAINED_PRIVATE_IO_PLUS_R4_RESTORE_PACKAGE_VERIFIED"]
        return "FE_RECONSTRUCTION_REQUIRED_NOT_DELETE_READY", ["NO_SELF_CONTAINED_PRIVATE_IO_PLUS_R4_RESTORE_PACKAGE_VERIFIED", "FULL_ADAM_RNG_RESUME_STATE_NOT_REPACKAGED"]
    if "SLA-HOPPER-V65" in text or "sla-v65" in text or "recovery-adapt-v65" in text:
        if number in (1000, 3000):
            return "SCIENTIFIC_NEGATIVE_ENDPOINT_RETAIN", ["V65_1K_3K_NECESSARY_NEGATIVE_CONTROL"]
        return "HISTORICAL_INTERMEDIATE_PROPOSED_ONLY", ["CURRENT_AND_FUTURE_RESTORE_REFERENCES_NOT_EXHAUSTIVELY_CLOSED", "OLD_L0_PLAN_REFERENCE_NOT_AN_ACTIVE_CONSUMER_BY_ITSELF"]
    if "v7-formal" in text or "v7-core" in text or "v7-a500" in text:
        if number == 500:
            return "SCIENTIFIC_NEGATIVE_OR_GRADIENT_ENDPOINT_RETAIN", ["V7_A_MATCHED_CONTROL_AND_CONDITION_NEGATIVE"]
        return "HISTORICAL_V7_A_INTERMEDIATE_PROPOSED_ONLY", ["CURRENT_RESTORE_REFERENCES_REQUIRE_REVIEW", "OLD_L0_PLAN_REFERENCE_NOT_AN_ACTIVE_CONSUMER_BY_ITSELF"]
    if "v7-b6" in text or "v7-parent-anchor" in text:
        if number == 250:
            return "SCIENTIFIC_COUNTERFACTUAL_ENDPOINT_RETAIN", ["B6_ZERO_DENSE_MATCHED_CONTROL_AND_PARTITION_COUNTERFACTUAL"]
        return "HISTORICAL_B6_INTERMEDIATE_PROPOSED_ONLY", ["FULL_RESTORE_LINEAGE_AND_DIAGNOSTIC_SELECTION_REVIEW_REQUIRED"]
    return "UNKNOWN_SCIENTIFIC_USE_RETAIN", ["SCIENTIFIC_AND_RESTORE_REFERENCES_UNRESOLVED"]


def provider_reconstruction(root, parent):
    p, base = root/"CHECKPOINT.json", parent/"CHECKPOINT.json"
    if not p.is_file() or not base.is_file():
        return dict(path=str(root), status="MISSING_PROVIDER_OR_PARENT_MANIFEST")
    if sha(base) != R4_MANIFEST:
        raise ValueError("Permanent R4 provider identity changed")
    original, candidate = json.loads(base.read_bytes()), json.loads(p.read_bytes())
    before, after = original.get("arrays", []), candidate.get("arrays", [])
    if len(before) != 29 or len(after) != 29:
        return dict(path=str(root), status="UNEXPECTED_ARRAY_ABI_RETAIN", R4_manifest_sha256=R4_MANIFEST)
    frozen, private, failures = [], [], []
    for a,b in zip(before, after, strict=True):
        if any(a.get(k) != b.get(k) for k in ("key", "shape", "dtype", "file")):
            failures.append("ROW_ABI");continue
        target, reference = root/b["file"], parent/a["file"]
        if not target.is_file() or sha(target) != b["sha256"]:
            failures.append(str(target));continue
        # Original inference export's array rows identify private IO explicitly
        # by their tuple key; don't infer frozen membership from numerical equality.
        key = b.get("key", b.get("path", []))
        is_target = ((isinstance(key, (tuple,list)) and len(key)>0 and key[0] == "target")
                     or (isinstance(key,str) and key.startswith("['parameters']['target']")))
        if is_target:
            private.append(dict(file=b["file"], sha256=b["sha256"], bytes=target.stat().st_size))
        else:
            if a["sha256"] != b["sha256"] or not reference.is_file() or sha(reference) != a["sha256"]:
                failures.append(str(reference));continue
            frozen.append(dict(file=b["file"], sha256=b["sha256"], bytes=target.stat().st_size,
                               allocated_bytes=target.stat().st_blocks*512, parent_file=str(reference)))
    row_identity = hashlib.sha256(json.dumps([r["sha256"] for r in after],separators=(",",":")).encode()).hexdigest()
    return dict(path=str(root), status="READ_ONLY_INFERENCE_RECONSTRUCTION_BYTE_IDENTICAL" if not failures and len(frozen)==21 and len(private)==8 else "RECONSTRUCTION_INCOMPLETE_RETAIN",
        R4_manifest_sha256=R4_MANIFEST, candidate_manifest_sha256=sha(p), all29_array_bytes_read=True,
        frozen21_equal_R4=frozen, private8_required=private, failures=failures,
        reconstructed_array_identity_sha256=row_identity, candidate_checkpoint_identity=candidate.get("checkpoint_sha256"),
        inference_identity_matches_recorded=row_identity == candidate.get("checkpoint_sha256"),
        frozen_duplicate_allocated_bytes=sum(r["allocated_bytes"] for r in frozen),
        private_IO_packaged_elsewhere=False, full_optimizer_state_reconstructed=False,
        no_model_or_optimizer_loaded=True, deletion_allowed=False)


def nearby_terminal(group, roots):
    p = Path(group)
    root = next(root for root in roots if p.is_relative_to(root))
    result = []
    for folder in (p,*p.parents):
        if not folder.is_relative_to(root):break
        for name in ("TERMINAL.json","RESULT.json","control/LEASE.json"):
            path=folder/name
            if path.is_file() and path.stat().st_size <= 2*1024**2:
                try:
                    value=json.loads(path.read_bytes())
                    result.append(dict(path=str(path),sha256=sha(path),status=value.get("status",value.get("state")),
                                       step=value.get("step",value.get("updates",value.get("end_step")))))
                except (ValueError,OSError):pass
    return result


def original_payload_seal(group, rows):
    p=Path(group)
    seal=p.with_name(p.name+"_SEALED.json") if CHECKPOINT.match(p.name) else p.parent/"CHECKPOINT.json"
    if not seal.is_file():return dict(status="MISSING_ORIGINAL_PAYLOAD_SEAL")
    try:
        value=json.loads(seal.read_bytes())
        if "files" in value:
            expected=value["files"]
            for row in rows:row["original_seal_payload_sha256"]=expected.get(str(Path(row["path"]).relative_to(p)))
        elif "arrays" in value:
            expected={r["file"]:r["sha256"] for r in value["arrays"]}
            for row in rows:row["original_seal_payload_sha256"]=expected.get(str(Path(row["path"]).relative_to(seal.parent)))
        else:return dict(status="UNRECOGNIZED_ORIGINAL_PAYLOAD_SEAL",path=str(seal),sha256=sha(seal))
        return dict(status="ORIGINAL_PAYLOAD_HASH_LIST_READ_NOT_PAYLOAD_REHASH",path=str(seal),sha256=sha(seal),
                    members_with_original_expected_hash=sum(bool(r.get("original_seal_payload_sha256")) for r in rows),
                    members=len(rows),all_payload_bytes_rehashed_now=False)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return dict(status="ORIGINAL_PAYLOAD_SEAL_UNREADABLE",path=str(seal),error=type(exc).__name__)


def audit(site, explicit, limit, reconstruct, allow_root_owned, code_sha256):
    roots = discover(site, explicit, allow_root_owned)
    payloads, metadata, errors, visited = scan(roots, limit, allow_root_owned)
    opened, open_errors, processes, active_configs = own_open_references(roots)
    by_inode = defaultdict(list)
    for row in payloads: by_inode[row["device"],row["inode"]].append(row)
    groups = defaultdict(list)
    for row in payloads: groups[row["group"]].append(row)
    # Historical metadata references are recorded separately from active refs.
    # Presence of a path string does not by itself establish an active consumer.
    references = defaultdict(list)
    for path in metadata:
        try:
            value = path.read_text(errors="replace")
            for group in groups:
                if group in value:
                    references[group].append(str(path))
        except OSError as exc:
            errors.append(dict(path=str(path), error=type(exc).__name__))
    summary = []
    for group, rows in sorted(groups.items()):
        inodes = {(r["device"],r["inode"]) for r in rows}
        allocated = sum(by_inode[k][0]["allocated_bytes"] for k in inodes)
        exclusive = sum(by_inode[k][0]["allocated_bytes"] for k in inodes
                        if by_inode[k][0]["nlink"] == len(by_inode[k]))
        active_open = [dict(path=r["path"], references=opened[r["path"]]) for r in rows if r["path"] in opened]
        policy, blockers = retirement_policy(group, roots)
        if active_open: blockers.append("OPEN_FILE_DESCRIPTOR")
        relevant_processes=[pr for pr in processes if any(Path(group).is_relative_to(Path(x)) or Path(x).is_relative_to(Path(group)) for x in pr["referenced_project_paths"])]
        if relevant_processes: blockers.append("CURRENT_PROCESS_PATH_REFERENCE")
        relevant_configs=[r for r in active_configs if any(Path(group).is_relative_to(Path(p)) for p in r["referenced_scope_roots"])]
        if relevant_configs:blockers.append("CURRENT_PROCESS_CONFIGURATION_REFERENCE")
        if any(r["uid"]!=os.getuid() for r in rows): blockers.append("OWNERSHIP_BY_PROVENANCE_REQUIRED_MOUNT_UID_IS_NOT_DECISIVE")
        if open_errors: blockers.append("INCOMPLETE_OWN_PROCESS_OPEN_REFERENCE_COVERAGE")
        if errors: blockers.append("SCOPED_SCAN_OR_LINK_COVERAGE_INCOMPLETE")
        payload_seal=original_payload_seal(group,rows)
        if payload_seal.get("members_with_original_expected_hash") != len(rows):blockers.append("ORIGINAL_PAYLOAD_HASH_LIST_INCOMPLETE")
        summary.append(dict(group=group, payload_files=len(rows), logical_bytes=sum(r["bytes"] for r in rows),
            unique_allocated_bytes=allocated, unique_allocated_GiB=allocated/2**30,
            exclusive_link_count_allocated_bytes=exclusive, open_payloads=active_open,
            historical_metadata_reference_files=references[group], policy=policy, blockers=blockers,
            nearby_original_terminal_and_lease=nearby_terminal(group,roots), current_process_references=relevant_processes,
            original_payload_seal=payload_seal,
            current_process_configuration_references=relevant_configs,
            deletion_consequence="Loss of this complete historical training restore state, unless an independently verified compact replacement exists",
            delete_ready=False))
    queue = current_queue(site)
    if queue.get("queue_empty") is False:
        for r in summary:r["blockers"].append("OWN_PBS_QUEUE_NOT_EMPTY")
    providers = []
    if site == "core" and reconstruct:
        for root in roots:
            for candidate in (root/"PROVIDER", root/"CORE-PROVIDERS/FROZEN_SHARED_EXPERT"):
                if candidate.is_dir():providers.append(provider_reconstruction(candidate, CORE_R4))
    fs = []
    for p in roots[:1]+([HPC_WM02] if site == "hopper" and HPC_WM02.exists() else []):
        try:
            r=subprocess.run(["df","-B1",str(p)],text=True,capture_output=True,timeout=10)
            fs.append(dict(path=str(p),output=r.stdout,returncode=r.returncode))
        except (OSError,subprocess.TimeoutExpired) as exc:fs.append(dict(path=str(p),error=type(exc).__name__))
    directory_facts=[]
    for p in roots:
        st=p.stat()
        fact=dict(path=str(p),uid=st.st_uid,gid=st.st_gid,mode=oct(stat.S_IMODE(st.st_mode)),
                  caller_uid=os.getuid(),readable=os.access(p,os.R_OK),searchable=os.access(p,os.X_OK),
                  directory_writable=os.access(p,os.W_OK),parent_writable=os.access(p.parent,os.W_OK),
                  ownership_proven_by_uid_alone=False if st.st_uid!=os.getuid() else True)
        try:
            r=subprocess.run(["findmnt","-n","-T",str(p),"-o","TARGET,SOURCE,FSTYPE,OPTIONS"],text=True,capture_output=True,timeout=10)
            # Never expose credential-like mount options in a published audit.
            fact["findmnt_output"]=re.sub(r"(?i)(password|passwd|credentials|token|secret)=[^,\s]+",r"\1=REDACTED",r.stdout.strip())
            fact["findmnt_returncode"]=r.returncode
        except (OSError,subprocess.TimeoutExpired) as exc:fact["findmnt_error"]=type(exc).__name__
        directory_facts.append(fact)
    return dict(status="READ_ONLY_PROJECT_CHECKPOINT_RETIREMENT_AUDIT_NOT_DELETE_APPROVAL", audit_version=5,site=site,
        coordinator_streamed_code_sha256=code_sha256, explicit_root_owned_read_only=allow_root_owned,
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hostname=socket.gethostname(),uid=os.getuid(),
        scope_roots=[str(p)for p in roots], bounded_visited_members=visited,
        payload_file_count=len(payloads),unique_payload_inodes=len(by_inode),
        total_unique_allocated_bytes=sum(v[0]["allocated_bytes"] for v in by_inode.values()),
        total_unique_allocated_GiB=sum(v[0]["allocated_bytes"] for v in by_inode.values())/2**30,
        groups=summary,payload_members=payloads,scope_scan_errors=errors,open_reference_errors=open_errors,
        own_process_path_references=processes,own_process_configuration_references=active_configs,pbs_queue=queue,filesystems=fs,provider_reconstruction=providers,
        directory_ownership_and_mount_facts=directory_facts,
        current_configuration_reference_scope="Known scoped immutable metadata plus live own argv/FDs; all future/cross-project restore references NOT proven absent",
        permanent_R4_protected=str(CORE_R4),R4_manifest_sha256=R4_MANIFEST,
        R4_recursive_pretrained_data_code_receipts_and_necessary_counterfactuals_must_be_retained=True,
        historical_R1_R2_and_262GiB_scratch_retirement_not_recounted=True,
        shared_extent_reflink_release_not_measured=True,net_freed_bytes=0,
        deletion_eligible_now=0,deleted_files=0,moved_files=0,optimizer_updates=0,model_calls=0,PBS_submissions=0,
        note="st_blocks is allocated blocks, inode dedup includes hardlinks inside scope; unknown external references/shared extents/open handles prohibit guaranteed net release")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--site",choices=("hopper","core"),required=True)
    cli.add_argument("--root",action="append",default=[])
    cli.add_argument("--member-limit",type=int,default=100000)
    cli.add_argument("--verify-provider-reconstruction",action="store_true")
    cli.add_argument("--read-root-owned-explicit",action="store_true",help="Read only root-owned files inside explicitly named project roots; never deletion authority")
    cli.add_argument("--source-code-sha256")
    args=cli.parse_args()
    print(json.dumps(audit(args.site,args.root,args.member_limit,args.verify_provider_reconstruction,args.read_root_owned_explicit,args.source_code_sha256),indent=2,allow_nan=False))


if __name__=="__main__":main()
