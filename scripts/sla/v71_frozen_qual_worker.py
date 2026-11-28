"""Real two-update FE qualification, and a zero-update independent Core restore.

Prepared against the hash-bound B6 LongLearner ABI.  Merely importing this
module imports no model/JAX and issues no allocation.  Run requires a new,
externally allocated two-update engineering reservation, never the old24/24.
"""

import argparse
from contextlib import closing
from functools import partial
import importlib
import json
from pathlib import Path
import shutil
import signal
import time

from v71_frozen_qual_admission import (
    DEADLINE, ENGINEERING_UPDATES, OPTIMIZER_SCOPE, SCOPE, SOURCE_BANK, admit, checked, read, sha,
)


ENGINE_SHA = "bb9a12ea3d7418e166b7c6c9140ced1048fa40492f041a33098e5865b91dba91"
SNAPSHOT_SHA = "7eff2104ee0a4cdca94b8c7906962f2d5ab7f402f7dd76cd2284978daab00819"
ACTIVE = ("target", "robodojo", "libero")


def identical(a, b):
    import jax
    import numpy as np
    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        np.array_equal(np.asarray(x), np.asarray(y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def tree_digest(tree):
    import hashlib
    import jax
    import numpy as np
    digest = hashlib.sha256()
    leaves, structure = jax.tree_util.tree_flatten_with_path(tree)
    digest.update(str(structure).encode())
    for key, value in leaves:
        value = np.asarray(value)
        digest.update(repr(key).encode())
        digest.update(str(value.dtype).encode())
        digest.update(repr(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def code_identity(binding):
    pins = binding["runtime_module_sha256"]
    required = {"v4_long_engine": ENGINE_SHA, "v4_long_probe": SNAPSHOT_SHA,
        "v7_full_model_paths": pins.get("v7_full_model_paths"),
        "v7_frozen_expert_optimizer": pins.get("v7_frozen_expert_optimizer"),
        "v7_frozen_expert_checkpoint": pins.get("v7_frozen_expert_checkpoint"),
        "v65_recovery_worker": pins.get("v65_recovery_worker")}
    if set(pins) != set(required) or any(not value or pins[name] != value for name, value in required.items()):
        raise ValueError("FE_QUAL_INCOMPLETE_OR_WRONG_MODULE_ABI_PINS")
    actual = {}
    for name, expected in pins.items():
        module = importlib.import_module(name)
        digest = sha(module.__file__)
        if digest != expected:
            raise ValueError("FE_QUAL_RUNTIME_MODULE_CHANGED:"+name)
        actual[name] = dict(path=module.__file__, sha256=digest)
    return actual


def make_learner(binding):
    import jax
    import jax.numpy as jnp
    from go2arx5_vla.sla_adapter.model_v1 import frozen_fingerprint
    from v4_long_engine import LongLearner
    from v6_dual_course import reduced_fm
    from v61_source_course import corrected_parent
    from v65_recovery_course import AUX, BATCH
    from v65_recovery_worker import partitions
    from v7_full_model_qualification import load_inputs, MODEL_NOISE_SEED
    from v7_full_model_paths import extend_target_io
    from v7_frozen_expert_optimizer import make_frozen_expert_adamw

    source = Path(binding["source_pair"])
    original = read(checked(dict(path=str(source/"BINDING.json"), sha256=binding["source_pair_binding_sha256"])))
    # A separately hash-bound Core transport may rebind physical paths, but
    # not logical source manifest, bank, context or qualification input bytes.
    local = original
    if "transported_input_binding" in binding:
        local = read(checked(binding["transported_input_binding"]))
        for key in ("manifest", "bank", "context", "qualification_input"):
            if local[key]["sha256"] != original[key]["sha256"]:
                raise ValueError("FE_QUAL_TRANSPORT_CHANGED_LOGICAL_INPUT:"+key)
        allowed = {"data", "manifest", "bank", "context", "qualification_input"}
        if {k:v for k,v in local.items() if k not in allowed} != {k:v for k,v in original.items() if k not in allowed}:
            raise ValueError("FE_QUAL_TRANSPORT_CHANGED_NON_PATH_CONTRACT")
    if local["bank"]["sha256"] != SOURCE_BANK:
        raise ValueError("FE_QUAL_WRONG_ORIGINAL_BANK")
    config, datasets, tokenizer, banks, slots, rates, context = load_inputs(local)
    paths = config["parent_paths"]
    graphs, parent, backbone, ancestry = corrected_parent(Path(paths["custody"]), Path(paths["short"]), Path(paths["r4"]))
    active, frozen, _, inventory = partitions(parent, backbone)
    shared_sha = frozen_fingerprint(active["shared"])
    parameters = jax.tree.map(lambda value:jnp.array(value, copy=True), extend_target_io(active))
    if (inventory["counts"]["shared"] != 427932672
            or sum(x.size for role in ACTIVE for x in jax.tree.leaves(parameters[role])) != 6498400):
        raise ValueError("FE_QUAL_WRONG_REAL_MODEL_SCOPE")
    learner = LongLearner(graphs=graphs, parameters=parameters, frozen=frozen, datasets=datasets,
        tokenizer=tokenizer, banks=banks, auxiliary_slots=slots, auxiliary=datasets["target"].aux,
        cursors=dict.fromkeys(BATCH, 0), rates=rates, rng=jax.random.PRNGKey(MODEL_NOISE_SEED),
        batch_by_domain=BATCH, gradient_join=partial(reduced_fm,batch=BATCH,aux_weight=AUX),
        target_context=context, context_treatment=False, optimizer_factory=make_frozen_expert_adamw)
    return learner, dict(graph=graphs["target"], original_target=active["target"], inventory=inventory,
        initial_shared_sha256=shared_sha, original_binding=original, local_binding=local, ancestry=ancestry)


def initial_three_paths(learner, model):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    from go2arx5_vla.sla_adapter import batch_v2, full_h40_v6
    from openpi.models import pi0
    from scripts.sla.mfree_c20_vectorfield_v3 import extracted_fields
    from v7_full_model_paths import auxiliary_h40, conditioned_policy, deployment_h40
    from v7_full_model_qualification import aux_noise, bytes_hash

    batch = learner.prepare(0, "target")
    index = int(learner.auxiliary_slots[0][0])
    observation, action = batch_v2.device_batch(jax.tree.map(lambda x:x[index:index+1], batch.host))
    noise, tau = learner.draws["target"](learner.rng, batch.cursor)
    support = jax.device_put(batch.support[index:index+1])
    action = jnp.where(support[...,None], action, 0.)
    aux = aux_noise(learner,batch,0)[:1]
    deploy_rng = jax.random.fold_in(learner.rng,197)
    deploy_noise = jax.random.normal(deploy_rng,(1,40,32))
    condition = jnp.zeros_like(jax.device_put(batch.condition[index:index+1]))
    fields,_ = extracted_fields(batch_v2,pi0)
    original_aux = full_h40_v6.make_sampler(model["graph"],fields,precision="highest")
    candidate_aux = auxiliary_h40(model["graph"],fields)
    shared, target, frozen = learner.parameters["shared"], learner.parameters["target"], learner.frozen

    @jax.jit
    def standard(shared, private, frozen):
        with jax.default_matmul_precision("highest"):
            policy = nnx.merge(model["graph"],shared,private,frozen)
            return (batch_v2.error32(policy,observation,action,noise[index:index+1],tau[index:index+1]),
                    policy.sample_actions(deploy_rng,observation,num_steps=10,noise=deploy_noise))

    @jax.jit
    def candidate(shared,target,frozen):
        with jax.default_matmul_precision("highest"):
            policy = conditioned_policy(model["graph"],shared,target,frozen,condition)
            return (batch_v2.error32(policy,observation,action,noise[index:index+1],tau[index:index+1]),
                    deployment_h40(model["graph"],shared,target,frozen,observation,deploy_noise,condition,deploy_rng))

    old = (*standard(shared,model["original_target"],frozen),
        original_aux(nnx.State.merge(shared,model["original_target"]),frozen,observation,aux))
    new = (*candidate(shared,target,frozen),
        candidate_aux(dict(shared=shared,private=target),frozen,observation,aux,condition))
    results = {}
    for name,a,b in zip(("fm_error32","deployment_h40","auxiliary_h40"),old,new,strict=True):
        a,b = np.asarray(a),np.asarray(b)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("FE_QUAL_NONFINITE_OR_WRONG_INITIAL_PATH:"+name)
        results[name] = dict(reference_sha256=bytes_hash(a),candidate_sha256=bytes_hash(b),
            exact=bool(np.array_equal(a,b)),within_declared_tolerance=bool(np.allclose(a,b,atol=1e-6,rtol=2e-5)),
            maximum_absolute_error=float(np.max(np.abs(a-b))))
        if not results[name]["within_declared_tolerance"]:
            raise ValueError("FE_QUAL_CHANGED_INITIAL_PATH:"+name)
    return dict(paths=results,logical_index=int(batch.indices[index]),
        fm_noise_sha256=bytes_hash(noise[index:index+1]),tau_sha256=bytes_hash(tau[index:index+1]),
        deployment_noise_sha256=bytes_hash(deploy_noise),aux_noise_sha256=bytes_hash(aux),
        initial_parameter_partition_only_change=True,initialization_tolerance=dict(absolute=1e-6,relative=2e-5))


def instrument_apply(learner, capsule, guard):
    """Verify each already-applied update; never call a shadow optimizer oracle."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from go2arx5_vla.sla_adapter.adapt5k_training import OPTIMIZER
    from v7_frozen_expert_checkpoint import validate_optimizer_clock

    original = learner.apply
    effects = []
    frozen_state = tree_digest(learner.optimizer["shared"])

    def applied(parameters, state, gradient, lr):
        guard()
        slot = learner.step+1
        if slot > 2 or len(effects) != learner.step:
            raise ValueError("FE_QUAL_NO_EXTRA_OR_DUPLICATE_UPDATE")
        full = float(optax.global_norm(gradient))
        active = float(optax.global_norm({key:gradient[key] for key in ACTIVE}))
        norms = {key:float(optax.global_norm(gradient[key])) for key in ACTIVE}
        if not np.isfinite([full,active,*norms.values()]).all() or any(x <= 0 for x in norms.values()):
            raise ValueError("FE_QUAL_NONFINITE_OR_INACTIVE_REAL_PRIVATE_GRADIENT")
        scale = min(1.,OPTIMIZER["clip_norm"]/active)
        before = {key:tree_digest(parameters[key]) for key in parameters}
        from scripts.pi0292.durable import write
        write(capsule/f"UPDATE{slot:04d}-INTENT.json",dict(scope=SCOPE,engineering_update=slot,
            optimizer_applied=False,lr=lr,full_gradient_l2=full,active_gradient_l2=active,
            original_full_clip_scale=min(1.,OPTIMIZER["clip_norm"]/full),actual_active_clip_scale=scale))
        result = original(parameters,state,gradient,lr)
        jax.block_until_ready(result)
        next_parameters,next_state,norm = result
        effect = dict(engineering_update=slot,optimizer_applied=True,lr=lr,
            original_full_gradient_l2=full,active_private_gradient_l2=active,
            original_full_clip_scale=min(1.,OPTIMIZER["clip_norm"]/full),actual_private_clip_scale=scale,
            per_private_gradient_l2=norms,before_parameter_sha256=before,
            actual_optimizer_invocations=1,shadow_optimizer_invocations=0)
        # Save returned values even if later validation/logging fails; the
        # outer finally can close the known applied state without repeating it.
        effects.append(dict(record=effect,pending_result=result))
        try:
            if norm != active or tree_digest(next_state["shared"]) != frozen_state:
                raise ValueError("FE_QUAL_FROZEN_ADAM_OR_ACTIVE_CLIP_CHANGED")
            after = {key:tree_digest(next_parameters[key]) for key in parameters}
            if after["shared"] != before["shared"] or any(after[k] == before[k] for k in ACTIVE):
                raise ValueError("FE_QUAL_FROZEN_EXPERT_CHANGED_OR_PRIVATE_NOT_UPDATED")
            counts = validate_optimizer_clock(next_state,slot)
            equations = {}
            for role in ACTIVE:
                old_adam,new_adam = state[role][0],next_state[role][0]
                g = jax.tree.map(lambda value:value*scale,gradient[role])
                expected_mu = jax.tree.map(lambda m,x:OPTIMIZER["beta1"]*m+(1-OPTIMIZER["beta1"])*x,old_adam.mu,g)
                expected_nu = jax.tree.map(lambda v,x:OPTIMIZER["beta2"]*v+(1-OPTIMIZER["beta2"])*jnp.square(x),old_adam.nu,g)
                b1,b2 = OPTIMIZER["beta1"],OPTIMIZER["beta2"]
                expected_parameters = jax.tree.map(lambda p,m,v:p-lr*(
                    (m/(1-b1**slot))/(jnp.sqrt(v/(1-b2**slot))+OPTIMIZER["eps"])+OPTIMIZER["weight_decay"]*p),
                    parameters[role],new_adam.mu,new_adam.nu)
                def moments_close(a,b):
                    return jax.tree.structure(a)==jax.tree.structure(b) and all(np.allclose(
                        np.asarray(x),np.asarray(y),rtol=2e-5,atol=1e-30)
                        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True))
                def parameter_ulp(a,b):
                    if jax.tree.structure(a)!=jax.tree.structure(b):return False
                    try:
                        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
                            np.testing.assert_array_max_ulp(np.asarray(x),np.asarray(y),maxulp=4)
                    except AssertionError:return False
                    return True
                equations[role] = dict(first_moment=bool(moments_close(expected_mu,new_adam.mu)),
                    second_moment=bool(moments_close(expected_nu,new_adam.nu)),parameter_update=bool(parameter_ulp(expected_parameters,next_parameters[role])))
            if not all(all(x.values()) for x in equations.values()):
                raise ValueError("FE_QUAL_PRIVATE_ADAMW_EQUATION_MISMATCH")
            effect.update(after_parameter_sha256=after,shared_adam_sha256=frozen_state,
                adam_counts=counts,private_adamw_equation=equations,validation_pass=True,
                numerical_equation_tolerance=dict(moment_absolute=1e-30,moment_relative=2e-5,parameter_maximum_ULP=4),
                qualification_equation_replay_is_not_another_optimizer_invocation=True)
        except Exception as error:
            effect.update(validation_pass=False,validation_error=dict(type=type(error).__name__,reason=str(error)))
        write(capsule/f"UPDATE{slot:04d}-APPLIED.json",effect)
        return result

    learner.apply = applied
    return effects


def run(capsule,binding,site):
    import jax
    from scripts.pi0292.durable import write
    from v7_formal_worker import exact_noise_witness
    from v7_full_model_qualification import input_evidence,projection
    from v7_frozen_expert_checkpoint import save,validate_optimizer_clock,validate_parameters
    from v65_recovery_course import BATCH,MICRO

    code = code_identity(binding)
    learner,model = make_learner(binding)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def guard():
        if stopping or (capsule/"STOP.json").exists() or time.time() >= min(site["deadline"],DEADLINE)-900:
            raise TimeoutError("FE_QUAL_ORIGINAL_STOP_OR_SAVE_RESERVE")
    with closing(learner):
        if learner.step or learner.queued:
            raise ValueError("FE_QUAL_REQUIRES_FRESH_R4_LEARNER")
        validate_optimizer_clock(learner.optimizer,0)
        validate_parameters(learner,model["inventory"],model["initial_shared_sha256"])
        initial = input_evidence(learner,0)
        if initial != read(checked(model["local_binding"]["qualification_input"])):
            raise ValueError("FE_QUAL_INITIAL_INPUT_OR_ACTUAL_CUDA_DRAW_CHANGED")
        write(capsule/"STEP0-INPUTS.json",initial)
        write(capsule/"PARAMETERS.json",dict(model["inventory"],ancestry=model["ancestry"],runtime_code=code))
        write(capsule/"STEP0-PATHS.json",initial_three_paths(learner,model))
        witness = exact_noise_witness(learner)
        effects = instrument_apply(learner,capsule,guard)
        status,saved,error = "INTERRUPTED",None,None
        rows = []
        try:
            for index in range(2):
                guard();witness.clear()
                before = input_evidence(learner,index)
                row = learner.update(2,MICRO,4,guard)
                if row["step"] != index+1 or row["lr"] != learner.rates[index]:
                    raise ValueError("FE_QUAL_WRONG_UPDATE_OR_LR")
                for role in BATCH:
                    if ([before[role]["noise"],before[role]["tau"]] != list(witness[role])
                            or before[role]["indices"] != row["components"][role]["visit_sha256"]):
                        raise ValueError("FE_QUAL_REAL_INPUT_OR_DRAW_DIVERGED")
                if before["auxiliary"] != witness["auxiliary"][0] or not effects[-1]["record"]["validation_pass"]:
                    raise ValueError("FE_QUAL_AUX_OR_ACTUAL_ADAM_VERIFICATION_FAILED")
                validate_optimizer_clock(learner.optimizer,learner.step)
                validate_parameters(learner,model["inventory"],model["initial_shared_sha256"])
                import numpy as np
                if np.asarray(projection(learner.parameters)).any():
                    raise ValueError("FE_QUAL_NEUTRAL_INHERITED_PROJECTION_CHANGED")
                row.update(noise=dict(witness),input=before,engineering_update=True,formal_update=False)
                write(capsule/f"UPDATE{learner.step:04d}.json",row);rows.append(row)
            next_input = input_evidence(learner,2)
            write(capsule/"NEXT-INPUTS.json",dict(row=2,next_step=3,lr=float(learner.rates[2]),
                actual=next_input,domain_cursors={key:2*size for key,size in learner.batch_by_domain.items()},
                cursor_restore_rule="Immutable_zero_base_cursor_plus_saved_step_times_domain_batch"))
            status = "FULL_MODEL_GPU_QUALIFIED"
        except Exception as exc:
            error = dict(type=type(exc).__name__,reason=str(exc));status="GPU_QUALIFICATION_FAILED"
        finally:
            # An invocation which returned arrays is a real update even if
            # the caller failed before assigning them.  Close that exact state.
            if len(effects)>learner.step:
                learner.parameters,learner.optimizer,_ = effects[-1]["pending_result"]
                learner.step=len(effects)
            if learner.step:
                saved=save(learner,capsule,model["inventory"],binding["checkpoint_bytes"],model["initial_shared_sha256"])
            terminal=dict(scope=SCOPE,status=status,error=error,actual_engineering_model_updates=len(effects),
                formal_updates=0,updates_with_complete_model_receipts=len(rows),
                data_bank_sha256=SOURCE_BANK,initial_shared_expert_sha256=model["initial_shared_sha256"],
                original_frozen_values_sha256=model["inventory"]["total_frozen_sha256"],
                finite_real_component_gradients=status=="FULL_MODEL_GPU_QUALIFIED",
                initial_three_paths_unchanged=True,
                shared_parameters_and_adam_exactly_frozen=all(e["record"].get("validation_pass",False) for e in effects),
                original_private_clip_and_adam_oracle_equal=all(e["record"].get("validation_pass",False) for e in effects),
                oracle_definition="Algebraic verification of the two already-applied updates; zero extra optimizer invocations",
                checkpoint=saved,checkpoint_seal_sha256=sha(capsule/f"STEP{learner.step:04d}_SEALED.json") if saved else None,
                next_input_sha256=sha(capsule/"NEXT-INPUTS.json") if (capsule/"NEXT-INPUTS.json").exists() else None,
                binding_sha256=sha(capsule/"BINDING.json"),runtime_code=code,
                qualification_is_not_formal_parent=True,independent_core_restore_complete=False)
            write(capsule/"GPU-TERMINAL.json",terminal)
        if error:raise RuntimeError(error["reason"])


def main(capsule):
    binding,authority = admit(capsule)  # Must happen before any JAX/model import.
    if (capsule/"START.json").exists() or list(capsule.glob("UPDATE*-INTENT.json")):
        raise ValueError("FE_QUAL_EXISTING_OR_UNKNOWN_RUN_RECONCILE_DO_NOT_RESTART")
    from scripts.pi0292.durable import OwnerLock,write
    from v4_main250_hopper import allocation
    from v62_source_admission import award
    import jax
    with closing(OwnerLock(capsule/"OWNER.lock")):
        site=allocation()
        if jax.default_backend()!="gpu" or len(jax.local_devices())!=1 or "H200" not in jax.local_devices()[0].device_kind:
            raise ValueError("FE_QUAL_ONE_ACTUAL_ALLOCATED_H200_REQUIRED")
        site["project_award"]=award(binding,capsule,site)
        site["deadline"]=min(site["deadline"],authority["deadline"])
        if binding["checkpoint_bytes"] <= 0 or shutil.disk_usage(capsule).free<=3*binding["checkpoint_bytes"]:
            raise ValueError("FE_QUAL_COMPLETE_CHECKPOINT_RESERVE_MISSING")
        write(capsule/"START.json",dict(site,engineering_authority=authority))
        jax.config.update("jax_compilation_cache_dir",str(capsule/"jit-cache"))
        try:run(capsule,binding,site)
        except Exception as error:
            applied=[read(p) for p in sorted(capsule.glob("UPDATE*-APPLIED.json"))]
            intents=list(capsule.glob("UPDATE*-INTENT.json"))
            write(capsule/"FAILED.json",dict(scope=SCOPE,type=type(error).__name__,reason=str(error),
                optimizer_updates_confirmed=len(applied),optimizer_updates_uncertain=len(intents)-len(applied),
                formal_updates=0,do_not_relaunch_unknown_update=True))
            raise


def independent_restore(capsule):
    """Restore in a separate Core process, with no optimizer invocation."""
    binding=read(capsule/"BINDING.json")
    proof=read(checked(binding["gpu_qualification"]))
    if (binding["scope"]!=SCOPE or proof["scope"]!=SCOPE or proof["status"]!="FULL_MODEL_GPU_QUALIFIED"
            or proof["actual_engineering_model_updates"]!=2 or binding["optimizer_updates"]!=0
            or binding["source_binding_sha256"]!=proof["binding_sha256"]):
        raise ValueError("FE_CORE_REQUIRES_REAL_TWO_UPDATE_QUALIFICATION")
    original_binding=read(checked(binding["source_binding"]))
    if sha(checked(binding["source_binding"]))!=proof["binding_sha256"]:
        raise ValueError("FE_CORE_SOURCE_BINDING_CHANGED")
    original_binding=dict(original_binding,transported_input_binding=binding["transported_input_binding"],
        source_pair=binding["transported_source_pair"])
    if binding["runtime_module_sha256"]!=original_binding["runtime_module_sha256"]:
        raise ValueError("FE_CORE_RUNTIME_CODE_DIFFERENT_FROM_QUALIFICATION")
    runtime=read(checked(binding["runtime_spec"]))
    from m38_gpu_preflight_v1 import check_gpu
    from scripts.pi0292.durable import OwnerLock,write
    # Original site neural owner and resource preflight are mandatory; this
    # does not reuse a historical lease or start a physics actor.
    with closing(OwnerLock(Path(runtime["neural_owner_lock"]))):
        gpu=check_gpu(runtime["GPU_uuid"],runtime["allocator_limit_bytes"],runtime["minimum_host_available_bytes"])
        code_identity(original_binding)
        learner,model=make_learner(original_binding)
        from v7_frozen_expert_checkpoint import restore
        from v7_full_model_qualification import input_evidence
        try:
            seal=read(checked(binding["checkpoint_seal"]))
            if binding["checkpoint_seal"]["sha256"]!=proof["checkpoint_seal_sha256"] or seal["step"]!=2:
                raise ValueError("FE_CORE_CHECKPOINT_DOES_NOT_BELONG_TO_QUALIFICATION")
            restored=restore(learner,Path(binding["checkpoint"]),seal,model["inventory"],model["initial_shared_sha256"])
            expected=read(checked(binding["next_input"]))
            if binding["next_input"]["sha256"]!=proof["next_input_sha256"]:
                raise ValueError("FE_CORE_NEXT_INPUT_PROVENANCE_CHANGED")
            if expected["actual"]!=input_evidence(learner,2) or expected["lr"]!=float(learner.rates[2]):
                raise ValueError("FE_CORE_NEXT_INPUT_NOISE_TAU_AUX_OR_LR_CHANGED")
            write(capsule/"ACTUAL.json",dict(scope=SCOPE,status="INDEPENDENT_CORE_COMPLETE_RESTORE_PASS",
                gpu_qualification_sha256=binding["gpu_qualification"]["sha256"],independent_complete_restore_equal=True,
                next_input_and_noise_equal=True,restore=restored,site_gpu=gpu,
                complete_state_scope="Parameters_Adam_RNG_step_with_immutable_bank_and_zero_base_cursors",
                optimizer_updates=0,formal_updates=0,physics_integrations=0))
        finally:learner.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("admission-only","qualify","core-restore"))
    parser.add_argument("capsule",type=Path)
    args=parser.parse_args()
    if args.mode=="admission-only":print(json.dumps(admit(args.capsule)[1],indent=2))
    elif args.mode=="qualify":main(args.capsule)
    else:independent_restore(args.capsule)
