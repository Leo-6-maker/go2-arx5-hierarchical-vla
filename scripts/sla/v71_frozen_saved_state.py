"""Independent CPU inspection of the failed FE step2; no learner/update/forward.

This preserves FAILED status.  Complete payload readability is distinct from
the missing next-batch/CUDA witness and from a passed model qualification.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np


TERMINAL = "b3231ddbf7dc3a46e496468cb0e6429996fd8c411b63d6bd00e54b0e062e85c8"
SEAL = "e9bb6e541926a61a695de1f90b089c1fbe978494e44354d5e24e701124fef181"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parameter_arrays(tree):
    from flax.traverse_util import flatten_dict
    result={}
    for key,value in flatten_dict(tree).items():
        # Orbax metadata-only restore represents nnx.VariableState as its
        # value member, rather than an nnx.State created from a model graph.
        key=key[:-1] if key[-1] == "value" else key
        require(key not in result,"Ambiguous raw parameter path")
        result[key]=np.asarray(value)
    return result


def fingerprint(values):
    digest=hashlib.sha256()
    for key,value in sorted(values.items()):
        digest.update(("/".join(key)+":"+str(value.shape)+":"+str(value.dtype)+"\n").encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def witness_digest(tree):
    """The original worker's exact structural witness, without a model graph."""
    import jax
    digest=hashlib.sha256()
    leaves,structure=jax.tree_util.tree_flatten_with_path(tree)
    digest.update(str(structure).encode())
    for key,value in leaves:
        value=np.asarray(value)
        digest.update(repr(key).encode());digest.update(str(value.dtype).encode())
        digest.update(repr(value.shape).encode());digest.update(value.tobytes())
    return digest.hexdigest()


def run(cold, output):
    import jax
    import jax.numpy as jnp
    import optax
    import orbax.checkpoint as ocp
    from optax import tree_utils as otu
    from go2arx5_vla.sla_adapter.adapt5k_training import OPTIMIZER

    require(not output.exists() and jax.default_backend()=="cpu", "Independent fresh CPU-only read required")
    require(sha(cold/"GPU-TERMINAL.json")==TERMINAL and sha(cold/"STEP0002_SEALED.json")==SEAL,
            "Wrong actual failed qualification")
    terminal,seal=read(cold/"GPU-TERMINAL.json"),read(cold/"STEP0002_SEALED.json")
    require(terminal["status"]=="GPU_QUALIFICATION_FAILED" and terminal["actual_engineering_model_updates"]==2,
            "Do not relabel the failed original terminal")
    endpoint=cold/"STEP0002"
    members={str(p.relative_to(endpoint)):sha(p)for p in endpoint.rglob("*")if p.is_file()}
    require(members==seal["files"],"Cold checkpoint members/hash changed")
    with ocp.PyTreeCheckpointer() as reader:
        metadata=reader.metadata(endpoint).tree
        args=jax.tree.map(lambda _:ocp.RestoreArgs(restore_type=np.ndarray),metadata)
        state=reader.restore(endpoint,args=ocp.args.PyTreeRestore(item=metadata,restore_args=args,transforms={}))
    require(set(state)=={"parameters","optimizer","rng","step"} and int(state["step"])==2,
            "Complete optimizer/RNG/parameter/step schema missing")
    require(set(state["parameters"])==set(state["optimizer"])=={"shared","target","robodojo","libero"},
            "Private/shared partition missing")
    require(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state)),"Nonfinite actual saved state")
    require(np.array_equal(state["rng"],np.asarray(jax.random.PRNGKey(529202611))),"Original fixed RNG lost")
    counts={name:int(value[0]["count"])for name,value in state["optimizer"].items()}
    require(counts==dict(shared=0,target=2,robodojo=2,libero=2)==seal["adam_counts"],"Wrong saved Adam clocks")
    frozen=state["optimizer"]["shared"][0]
    require(not any(np.asarray(x).any()for x in jax.tree.leaves((frozen["mu"],frozen["nu"]))),
            "Shared Adam moments are not exactly zero")
    arrays={name:parameter_arrays(part)for name,part in state["parameters"].items()}
    shared=fingerprint(arrays["shared"])
    require(shared==seal["frozen_shared_expert_sha256"]==terminal["initial_shared_expert_sha256"],
            "Actual saved shared Expert differs from initial R4")
    require(sum(x.size for x in arrays["shared"].values())==427932672
            and sum(x.size for role in ("target","robodojo","libero")for x in arrays[role].values())==6498400,
            "Actual parameter scope changed")
    projection=arrays["target"][("previous_executed_gripper_projection",)]
    require(projection.shape==(1,1024) and not projection.any(),"Neutral inherited projection changed")
    applied=[read(cold/f"UPDATE000{i}-APPLIED.json")for i in (1,2)]
    require(all(x["optimizer_applied"] and x["actual_optimizer_invocations"]==1
                and x["shadow_optimizer_invocations"]==0 for x in applied),"Actual update count ambiguous")
    require(all(np.isfinite([x["original_full_gradient_l2"],x["active_private_gradient_l2"],
                            *x["per_private_gradient_l2"].values()]).all()for x in applied),
            "Recorded actual full/private gradient nonfinite")
    from flax import nnx
    from flax.traverse_util import unflatten_dict
    def as_state(values):
        return nnx.State(unflatten_dict({k:nnx.Param(v).to_state()for k,v in values.items()}))
    actual_parameter_digests={k:witness_digest(as_state(v))for k,v in arrays.items()}
    require(applied[0]["after_parameter_sha256"]==applied[1]["before_parameter_sha256"],
            "The two actual updates do not share the recorded boundary")
    require(actual_parameter_digests["shared"]==applied[0]["before_parameter_sha256"]["shared"]
            ==applied[1]["before_parameter_sha256"]["shared"],"Shared structural witness changed")
    require(all(actual_parameter_digests[k]!=applied[1]["before_parameter_sha256"][k]
                for k in ("target","robodojo","libero")),"Actual second update did not change each private IO")
    actual_frozen_adam=witness_digest((optax.ScaleByAdamState(np.asarray(frozen["count"]),
        as_state(parameter_arrays(frozen["mu"])),as_state(parameter_arrays(frozen["nu"]))),optax.EmptyState()))
    require(actual_frozen_adam==applied[0]["shared_adam_sha256"],"Saved shared optimizer differs from actual first-step witness")
    # Inspect the two bias-correction expressions on actual saved moments.
    # This never builds a parameter proposal or invokes transform.update.
    # Original verifier uses Python beta**slot, while Optax uses a JAX count.
    math={}
    for key in ("beta1","beta2"):
        b=OPTIMIZER[key];count=jnp.asarray(2,jnp.int32)
        math[key]=dict(python_constant=float(1-b**2),
            rounded_python_constant=float(np.float32(1-b**2)),
            actual_JAX_count_expression=float(1-jnp.asarray(b,jnp.float32)**count))
    direction={}
    for role in ("target","robodojo","libero"):
        adam=state["optimizer"][role][0]
        mu,nu=parameter_arrays(adam["mu"]),parameter_arrays(adam["nu"])
        maximum=relative=0.;different=total=0
        for key in mu:
            m,v=jnp.asarray(mu[key]),jnp.asarray(nu[key])
            # Pure diagnostic directions, never applied to a model parameter.
            actual=otu.tree_bias_correction(m,OPTIMIZER["beta1"],jnp.asarray(2,jnp.int32))/(
                jnp.sqrt(otu.tree_bias_correction(v,OPTIMIZER["beta2"],jnp.asarray(2,jnp.int32)))+OPTIMIZER["eps"])
            old=(m/(1-OPTIMIZER["beta1"]**2))/(jnp.sqrt(v/(1-OPTIMIZER["beta2"]**2))+OPTIMIZER["eps"])
            actual,old=np.asarray(actual),np.asarray(old)
            delta=np.abs(actual-old);maximum=max(maximum,float(delta.max()))
            relative=max(relative,float(np.max(delta/np.maximum(np.abs(actual),np.finfo(np.float32).tiny))))
            different+=int(np.count_nonzero(actual!=old));total+=actual.size
        direction[role]=dict(elements=total,nonidentical_elements=different,
            maximum_absolute_difference=maximum,maximum_relative_difference=relative)
    result=dict(status="FAILED_FE_STEP2_COMPLETE_PAYLOAD_CPU_RESTORED_NOT_MODEL_QUALIFICATION",
        code_sha256=sha(Path(__file__)),gpu_terminal_sha256=TERMINAL,checkpoint_seal_sha256=SEAL,
        actual_complete_payload_readable=True,checkpoint_members=len(members),parameter_counts={
            role:sum(x.size for x in values.values())for role,values in arrays.items()},
        actual_saved_shared_fingerprint=shared,shared_equal_initial_R4=True,
        actual_shared_Adam_moments_exact_zero=True,adam_counts=counts,
        neutral_previous_command_projection_exact_zero=True,all_saved_values_finite=True,
        actual_recorded_two_gradient_sets_finite=True,original_step0_three_paths_exact=True,
        actual_saved_parameter_structural_witnesses=actual_parameter_digests,
        both_private_updates_have_observed_parameter_changes=True,
        actual_second_update_boundary_matches_first_after_state=True,
        actual_shared_adam_structural_witness=actual_frozen_adam,
        actual_shared_adam_exactly_matches_first_step=True,
        original_GPU_terminal_flags_are_combined_validation_flags_not_individual_drift_findings=True,
        original_failed_equation_subcomponent="MISSING_NOT_RECORDED_BEFORE_EXCEPTION",
        actual_second_step_before_state_and_gradient_vectors="NOT_SAVED_CANNOT_RETROACTIVELY_VERIFY_ORACLE",
        bias_correction_expressions=math,saved_private_moment_direction_diagnostic=direction,
        bias_correction_source_sha256=hashlib.sha256(inspect.getsource(otu.tree_bias_correction).encode()).hexdigest(),
        optax_version=optax.__version__,jax_version=jax.__version__,
        numerical_expression_difference_is_cause_proven=False,qualification_status="FAILED_UNCHANGED",
        full_model_next_input_noise_tau_aux_LR_restored=False,next_input_witness="MISSING",
        actual_model_forward_calls=0,optimizer_invocations=0,new_model_updates=0,physics_integrations=0,
        formal250_admitted=False)
    output.mkdir();p=output/"ACTUAL.json"
    p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cold",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.cold,a.output)
