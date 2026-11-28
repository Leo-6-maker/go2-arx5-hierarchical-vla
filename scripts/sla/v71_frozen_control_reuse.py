"""Audit the existing Dense zero-L2SP250 reuse from real contiguous ledgers.

CPU-only: never restores a model, invokes an optimizer or submits a job.
Different floating-point losses/gradients are diagnostic, not equivalence gates.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path


SOURCE = "5624b9e1226b10389f62908d1ef7959812183895452c89ac1a95fa7952360e09"
B100 = "1a03c2dea9262a393ae59f5acd5f5ffb7c6f42a7a41f9074c5a21547b1646f53"
B250 = "f1a32d154461e24c5a2358ae2989e0a8c67b372afd48b9ad57d6d774932c25b1"
R4 = "f1f5a994005a9fc831934a156ca823d7e4b67794ce2533d72e087c2aeb29b9cb"
BANK = "a8fde923b6453be823fd8097b8440a7ad8780d6d484bc3d882df8a5b070e64ff"
BATCH = dict(target=96, robodojo=16, libero=16)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare(original, reused):
    require(len(original) == 500 and len(reused) == 250, "Incomplete original/reused ledgers")
    diagnostics=[]
    for i,(left,right) in enumerate(zip(original[:250],reused,strict=True),1):
        require(left["step"] == right["step"] == i and left["lr"] == right["lr"], "Step/LR changed")
        require(left["noise"] == right["noise"] and set(left["noise"]) == {*BATCH,"auxiliary"},
                "Actual CUDA noise/tau/auxiliary draws changed")
        require(left["go2"] == right["go2"] == dict(old=48,new=46,recovery=2), "Target sample groups changed")
        for key,size in BATCH.items():
            a,b=left["components"][key],right["components"][key]
            require(a["visits"] == b["visits"] == size and a["visit_sha256"] == b["visit_sha256"],
                    "Actual source/target sample visit changed")
        a,b=left["components"]["auxiliary"],right["components"]["auxiliary"]
        require(a["slots"] == b["slots"] == [0,1,48,49] and a["visits"] == b["visits"] == 4,
                "Auxiliary slots or visits changed")
        penalty=right["parent_anchor"]
        require(penalty["coefficient"] == penalty["weighted_loss"] == penalty["weighted_gradient_l2"] == 0,
                "Reference is not the zero regularizer control")
        diagnostics.append(abs(left["global_gradient_norm"]-right["global_gradient_norm"]))
    return dict(rows=250, actual_sample_noise_tau_aux_LR_equal=True,
                maximum_global_gradient_norm_absolute_difference=max(diagnostics),
                strict_serial_parallel_gradient_equivalence_gate=False)


def run(inputs, output):
    require(not output.exists(), "Preserve existing audit")
    source=read(inputs/"SOURCE.json")
    for name,row in source["files"].items():
        require(sha(inputs/name)==row["sha256"], "Transported actual file changed: "+name)
    bindings={tag:read(inputs/tag/"BINDING.json") for tag in ("ORIGINAL","B6_100","B6_250")}
    require([sha(inputs/tag/"BINDING.json") for tag in bindings] == [SOURCE,B100,B250], "Wrong original bindings")
    original=bindings["ORIGINAL"]
    require(original["bank"]["sha256"] == BANK and original["r4_receipt"] == R4, "Original parent/bank changed")
    for tag,end in (("B6_100",100),("B6_250",250)):
        b=bindings[tag];t=read(inputs/tag/"TERMINAL.json")
        arm=read(inputs/tag/"LAMBDA_ZERO/TERMINAL.json")
        contract=read(inputs/tag/"LAMBDA_ZERO/RUN_CONTRACT.json")
        require(b["source_pair_binding_sha256"] == SOURCE and b["end_step"] == end
                and t["scope"] == "V7_B6_SHARED_L2SP_MATCHED_V1" and t["status"] == "PAIR_COMPLETE"
                and t["end_step"] == end and arm["formal_updates"] == end and arm["updates_not_in_ledger"] == 0
                and arm["coefficient"] == 0 and contract["coefficient"] == 0
                and contract["neutral_previous_command"] and contract["seed"] == 529202611
                and contract["batch"] == BATCH and contract["micro"] == dict(target=32,robodojo=16,libero=16)
                and contract["auxiliary_weight"] == .375 and contract["data_bank_sha256"] == BANK,
                "Reused reference does not have the exact existing neutral course")
        require(sha(inputs/tag/"LAMBDA_ZERO/UPDATES.jsonl") == arm["ledger_sha256"]
                and sha(inputs/tag/"LAMBDA_ZERO/TERMINAL.json") == t["arms"]["LAMBDA_ZERO"]["terminal_sha256"],
                "Terminal does not bind the actual complete reused ledger")
    require(bindings["B6_250"]["resume"]["binding_sha256"] == B100
            and bindings["B6_250"]["resume"]["terminal_sha256"] == sha(inputs/"B6_100/TERMINAL.json")
            and bindings["B6_250"]["resume"]["step"] == 100,
            "The 100-to250 continuation is not bound to the original complete100")
    old_contract=read(inputs/"ORIGINAL/CONTROL_NEUTRAL/RUN_CONTRACT.json")
    old_terminal=read(inputs/"ORIGINAL/CONTROL_NEUTRAL/TERMINAL.json")
    require(old_contract["new_adam_from_r4"] and old_contract["parent"] == R4
            and old_contract["seed"] == 529202611 and old_contract["effective_batch"] == BATCH
            and old_contract["aux_coefficient"] == .375
            and sha(inputs/"ORIGINAL/CONTROL_NEUTRAL/UPDATES.jsonl") == old_terminal["optimizer_ledger_sha256"],
            "Original neutral reference lineage/ledger changed")
    ledgers=[]
    for tag in ("B6_100","B6_250"):
        ledgers.extend(json.loads(line) for line in (inputs/tag/"LAMBDA_ZERO/UPDATES.jsonl").read_text().splitlines())
    original_rows=[json.loads(line) for line in (inputs/"ORIGINAL/CONTROL_NEUTRAL/UPDATES.jsonl").read_text().splitlines()]
    result=compare(original_rows,ledgers)
    negatives=[]
    for label,change in [
        ("noise",lambda rows:rows[124]["noise"].update(auxiliary=["0"*64])),
        ("visit",lambda rows:rows[249]["components"]["target"].update(visit_sha256="0"*64)),
        ("nonzero_penalty",lambda rows:rows[0]["parent_anchor"].update(coefficient=.1)),
        ("broken_contiguous_clock",lambda rows:rows[100].update(step=100)),
    ]:
        changed=deepcopy(ledgers);change(changed)
        try:compare(original_rows,changed)
        except ValueError:negatives.append(label)
        else:raise AssertionError(label)
    result.update(status="ACTUAL_DENSE_CONTROL250_INPUT_LINEAGE_REUSE_VERIFIED_NOT_FE_GPU_QUALIFICATION",
        code_sha256=sha(Path(__file__)), source_sha256=sha(inputs/"SOURCE.json"),
        source_binding_sha256=SOURCE,control_250_binding_sha256=B250,
        control_250_terminal_sha256=sha(inputs/"B6_250/TERMINAL.json"),
        control_zero_terminal_sha256=sha(inputs/"B6_250/LAMBDA_ZERO/TERMINAL.json"),
        original_control500_terminal_sha256=sha(inputs/"ORIGINAL/CONTROL_NEUTRAL/TERMINAL.json"),
        actual_formal_updates_reused=250,new_training_updates=0,model_calls=0,physics_integrations=0,
        negative_checks=negatives,checkpoint_payload_restore_performed=False,
        FE_GPU_qualification=False,FE_independent_Core_restore=False,formal_FE_admitted=False)
    output.mkdir()
    p=output/"ACTUAL.json";p.write_text(json.dumps(result,indent=2)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.inputs,a.output)
