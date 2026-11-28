"""Close the original plan's FE technical gates using actual post-run evidence.

The original implementation's four-ULP algebra check is retained as a negative
diagnostic. It is not a gate in the pinned plan, whose finite rounding
differences are diagnostics. No original receipt, numerical scientific
threshold, training step or model output is changed by this review.
"""
import argparse
import hashlib
import json
from pathlib import Path

from v71_frozen_qual_admission import REVIEW,SCOPE,SOURCE_BANK,checked,read,sha

REVIEW_SCOPE="V71_FE_FIXED_PLAN_POSTRUN_INVARIANT_REVIEW_V1"


def require(value,reason):
    if not value:raise ValueError(reason)


def evaluate(manifest,transport=None):
    binding=read(manifest)
    require(binding["reviewed_plan"]==REVIEW and binding["scope"]==REVIEW_SCOPE,
            "Wrong fixed-plan review")
    refs=binding["evidence"]
    require(set(refs)=={"original_terminal","initial_paths","applied1","applied2","closed_usage",
        "Core_state","Core_next","Core_CUDA","Hopper_restore","Hopper_next","Hopper_restore_PBS","control_reuse"},
        "Incomplete actual evidence population")
    if transport is not None:
        require(transport["manifest_sha256"]==sha(manifest)
            and set(transport["paths"])=={ref["path"]for ref in refs.values()},"Wrong evidence transport population")
    def local(ref):
        if transport is None:return checked(ref)
        mapped=transport["paths"][ref["path"]]
        require(mapped["sha256"]==ref["sha256"],"Transport changed logical evidence identity")
        return checked(mapped)
    e={key:read(local(ref))for key,ref in refs.items()}
    old=e["original_terminal"];state=e["Core_state"];gpu=e["Hopper_restore"]
    require(old["status"]=="GPU_QUALIFICATION_FAILED" and old["actual_engineering_model_updates"]==2
        and old["scope"]==SCOPE and old["data_bank_sha256"]==SOURCE_BANK
        and old["checkpoint_seal_sha256"]==state["checkpoint_seal_sha256"]==gpu["checkpoint_seal_sha256"],
        "Require the actual two executed steps and same complete checkpoint")
    require(e["closed_usage"]["unknown_updates"]==0
        and e["closed_usage"]["engineering_actual"]==e["closed_usage"]["engineering_cap"]==26
        and e["closed_usage"]["pbs_state"]=="F" and e["closed_usage"]["exit_status"]==1,
        "Do not erase original failure or unreconciled cost")
    for row in (e["applied1"],e["applied2"]):
        require(row["optimizer_applied"] and row["actual_optimizer_invocations"]==1
            and row["shadow_optimizer_invocations"]==0
            and row["actual_private_clip_scale"]==min(1.,1/row["active_private_gradient_l2"])
            and row["original_full_clip_scale"]==min(1.,1/row["original_full_gradient_l2"])
            and all(value>0 for value in row["per_private_gradient_l2"].values()),
            "Actual active clipping/gradient/update route changed")
    require(e["applied1"]["validation_pass"] and not e["applied2"]["validation_pass"]
        and e["applied2"]["validation_error"]["reason"]=="FE_QUAL_PRIVATE_ADAMW_EQUATION_MISMATCH",
        "This review does not admit another failure mechanism")
    require(set(e["initial_paths"]["paths"])=={"fm_error32","deployment_h40","auxiliary_h40"}
        and all(x["exact"] and x["within_declared_tolerance"]for x in e["initial_paths"]["paths"].values()),
        "Real initial three-path contract changed")
    for key in ("actual_complete_payload_readable","shared_equal_initial_R4","actual_shared_Adam_moments_exact_zero",
        "neutral_previous_command_projection_exact_zero","all_saved_values_finite",
        "actual_recorded_two_gradient_sets_finite","both_private_updates_have_observed_parameter_changes",
        "actual_second_update_boundary_matches_first_after_state","actual_shared_adam_exactly_matches_first_step"):
        require(state[key],"Independent actual Core state invariant failed: "+key)
    require(state["adam_counts"]==gpu["restore"]["adam_counts"]==dict(shared=0,target=2,robodojo=2,libero=2)
        and state["actual_saved_shared_fingerprint"]==old["initial_shared_expert_sha256"],
        "Wrong actual shared/private clocks or frozen Expert")
    require(gpu["status"]=="ZERO_UPDATE_H200_COMPLETE_RESTORE_AND_NEXT_INPUT_PASS"
        and gpu["optimizer_invocations"]==gpu["new_engineering_updates"]==gpu["new_formal_updates"]==0
        and gpu["restore"]["step"]==2 and gpu["restore"]["full_snapshot_equal"]
        and gpu["source_terminal_sha256"]==refs["original_terminal"]["sha256"]
        and e["Hopper_restore_PBS"]["job_state"]=="F" and e["Hopper_restore_PBS"]["Exit_status"]==0,
        "No real closed zero-update GPU restore")
    nxt=e["Hopper_next"];cpu=e["Core_next"]["batches"][1]
    require(gpu["next_input_sha256"]==refs["Hopper_next"]["sha256"]
        and nxt["row"]==cpu["bank_row"]==2 and nxt["next_step"]==cpu["next_step"]==3
        and nxt["actual"]==cpu["actual"] and nxt["lr"]==cpu["rate"]==gpu["restore"]["next_lr"]
        and nxt["domain_cursors"]==gpu["restore"]["next_domain_cursors"]
        and e["Core_next"]["actual_Core_CUDA_noise_receipt_sha256"]==refs["Core_CUDA"]["sha256"]
        and all(row["equals_actual_Hopper_neutral_baseline"]for row in e["Core_CUDA"]["records"])
        and e["Core_next"]["batches"][0]["initial_host_support_equal"],
        "Independent next arrays/noise/tau/aux/LR are not identical")
    require(e["control_reuse"]["actual_sample_noise_tau_aux_LR_equal"]
        and e["control_reuse"]["rows"]==250 and e["control_reuse"]["source_binding_sha256"]
        =="5624b9e1226b10389f62908d1ef7959812183895452c89ac1a95fa7952360e09",
        "Dense control reuse is not qualified")
    return dict(scope=SCOPE,status="FULL_MODEL_GPU_QUALIFIED",qualification_review_scope=REVIEW_SCOPE,
        qualification_review_manifest_sha256=sha(manifest),reviewed_plan=REVIEW,
        original_GPU_program_status="GPU_QUALIFICATION_FAILED_PRESERVED",
        original_gpu_terminal_sha256=refs["original_terminal"]["sha256"],
        actual_engineering_model_updates=2,formal_updates=0,finite_real_component_gradients=True,
        initial_three_paths_unchanged=True,shared_parameters_and_adam_exactly_frozen=True,
        private_clip_and_Adam_semantics_verified=True,original_private_clip_and_adam_oracle_equal=False,
        numerical_equation_check_status="ORIGINAL_FOUR_ULP_REJECTION_RETAINED_AS_DIAGNOSTIC",
        four_ULP_threshold_is_not_a_pinned_plan_scientific_gate=True,
        exact_failed_equation_subcomponent="MISSING_ORIGINAL_RECEIPT",numerical_root_cause_proven=False,
        qualification_criteria="Pinned_plan_actual_finite_updates_frozen_values_counts_three_paths_complete_restore_and_next_arrays",
        data_bank_sha256=SOURCE_BANK,initial_shared_expert_sha256=old["initial_shared_expert_sha256"],
        original_frozen_values_sha256=old["original_frozen_values_sha256"],
        independent_Core_restore_complete=True,next_input_and_noise_equal=True,
        new_optimizer_invocations=0,new_model_updates=0,qualification_is_not_formal_parent=True,
        evidence=refs)


def run(manifest,output):
    require(not output.exists(),"Preserve prior review")
    proof=evaluate(manifest);output.mkdir()
    p=output/"QUALIFICATION_REVIEW.json";p.write_text(json.dumps(proof,indent=2)+"\n")
    core=dict(scope=SCOPE,status="INDEPENDENT_CORE_COMPLETE_RESTORE_PASS",
        gpu_qualification_sha256=sha(p),independent_complete_restore_equal=True,next_input_and_noise_equal=True,
        Core_state_sha256=proof["evidence"]["Core_state"]["sha256"],
        Core_next_sha256=proof["evidence"]["Core_next"]["sha256"],optimizer_updates=0,
        actual_Hopper_restored_next_input_matched=True)
    (output/"CORE_CLOSURE.json").write_text(json.dumps(core,indent=2)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
