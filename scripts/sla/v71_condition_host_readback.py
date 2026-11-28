"""Independently verify sealed conditions and attach them to unchanged real host batches."""

import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
from m38_gpu_preflight_v1 import pin, read, sha
from v71_c1_combined_reader import build, fingerprint
from v71_condition_input import ConditionSpec, encode, prepare_go2_batch


def run(work):
    receipt=read(pin(work/"V71-CONDITION-POPULATION-01/ACTUAL.json",
        "81ea50499f7126aedf9f96bba6a327cb4b65da5f53b0af1d2bc4ab7f9ca3dd37"))
    specs=read(pin(receipt["specifications"]["path"],receipt["specifications"]["sha256"]))
    source=read(pin(receipt["scale_source"]["path"],receipt["scale_source"]["sha256"]))
    pin(receipt["source_evidence"]["path"],receipt["source_evidence"]["sha256"])
    with np.load(pin(receipt["population"]["path"],receipt["population"]["sha256"]),allow_pickle=False)as f:
        arrays={k:f[k].copy()for k in f.files}
    evidence={k.removeprefix("evidence_"):v for k,v in arrays.items()if k.startswith("evidence_")}
    assert receipt["windows"]==8245 and source["fitting_rows"]==8031 and source["excluded_new_early_rows"]==214
    context_ref=read(pin(work/"v71-c1-context-readback.vnga1s11/ACTUAL.json",
        "7926cd62ed22d154b1fda5bad1f1070dde554c21e5d6d7fba184dd2f630fa9a4"))["context"]
    with np.load(pin(context_ref["path"],context_ref["sha256"]),allow_pickle=False)as f:
        assert np.array_equal(arrays["A2_physical_values"],f["accepted_minus_actual_se3_fixed_mount"])
        assert np.array_equal(evidence["query_tick"],f["native_step"])
    condition_specs={}
    for kind in ("A2","S2"):
        row=specs["conditions"][kind];s=row["spec"]
        spec=ConditionSpec(kind,tuple(s["scale"]),tuple(s["center"]),s["source_train_sha256"])
        assert spec.sha256==row["spec_sha256"] and spec.source_train_sha256==receipt["scale_source"]["sha256"]
        x=arrays[kind+"_physical_values"]
        if kind=="A2":
            expected_scale=np.maximum(np.quantile(np.abs(x[:8031]),.95,axis=0,method="linear"),[.001]*3+[.01]*3)
            expected_center=np.zeros(6)
        else:
            expected_scale=np.maximum(np.quantile(x[:8031],.99,axis=0,method="linear")-np.quantile(x[:8031],.01,axis=0,method="linear"),[.001]*3+[.01]*3+[.001])
            expected_center=np.median(x[:8031],axis=0)
        assert np.array_equal(expected_scale,np.asarray(spec.scale))and np.array_equal(expected_center,np.asarray(spec.center))
        values=encode(x,evidence,arrays["valid"],np.ones(8245,dtype=bool),spec,units=spec.units,treatment=True)
        assert np.array_equal(values,arrays[kind+"_encoded_all_visible"])
        assert not encode(x,evidence,arrays["valid"],np.ones(8245,dtype=bool),spec,units=spec.units,treatment=False).any()
        condition_specs[kind]=spec
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    target,_,c1,receiver=build(work)
    tokenizer=Tokenizer(str(pin(receiver["tokenizer"]["path"],receiver["tokenizer"]["sha256"])))
    old_host=read(pin(work/"v71-c1-host-readback.wbemqc5d/ACTUAL.json",
        "247e1a4112e4b669e8e811e81ca6f4dedbc4da244626021a1c301b0304f621a5"))
    with np.load(pin(work/"V7-C1-PAIRED-INPUTS-01/BANK.npz",c1["bank_sha256"]),allow_pickle=False)as f:
        bank={k:f[k].copy()for k in ("control_target","treatment_target")}
    groups=[]
    for step,original in zip((0,124,249),old_host["representative_full_host_groups"],strict=True):
        for arm in ("control_target","treatment_target"):
            idx=bank[arm][step];expected_hash=original["control_host_sha256"if arm=="control_target"else"treatment_host_sha256"]
            for kind,spec in condition_specs.items():
                rows=dict(physical_values=arrays[kind+"_physical_values"][idx],valid=arrays["valid"][idx],
                    evidence={k:v[idx]for k,v in evidence.items()},units=spec.units)
                a,neutral=prepare_go2_batch(target,tokenizer,range(step*96,(step+1)*96),idx,rows,spec,treatment=False)
                b,visible=prepare_go2_batch(target,tokenizer,range(step*96,(step+1)*96),idx,rows,spec,treatment=True)
                assert fingerprint(a)==fingerprint(b)==expected_hash and not neutral.any()
                kept=arrays["C1_logical_state_kept"][step]
                assert np.array_equal(visible[:,-1].astype(bool),kept)and not visible[~kept].any()
                groups.append(dict(step=step+1,arm=arm,kind=kind,original_host_sha256=expected_hash,
                    visible_slots=int(kept.sum()),neutral_zero=True,condition_shape=list(visible.shape),
                    treatment_condition_sha256=fingerprint(visible)))
    output=Path(mkdtemp(prefix="v71-condition-host-readback.",dir=work))
    value=dict(status="REAL8245_A2_S2_ENCODING_AND_UNCHANGED_HOST_GROUPING_INDEPENDENTLY_VERIFIED",
        code_sha256=sha(Path(__file__)),population_receipt_sha256=sha(work/"V71-CONDITION-POPULATION-01/ACTUAL.json"),
        windows=8245,actual_condition_encodings_equal=True,only_original8031_scale_fit=True,
        representative_groups=groups,actual_host_input_grouping_verified=True,source_models_changed=False,
        original_tokens_RGB_actions_support_unchanged_at_checked_groups=True,
        actual_CUDA_random_array_parity_verified=False,real_model_FM_deploy_aux_qualified=False,
        deployment_expiry_and_validity_interval_qualified=False,new_model_forwards=0,
        optimizer_updates=0,physics_integrations=0,training_optimizer_visits=0)
    p=output/"ACTUAL.json";p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    print(p,sha(p),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
