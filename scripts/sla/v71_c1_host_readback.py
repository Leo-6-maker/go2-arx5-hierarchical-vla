"""Finish host-group checks after a complete immutable 7088-row CPU read journal."""

import importlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
from m38_gpu_preflight_v1 import pin, read, sha
from v71_c1_combined_reader import build, common_host_equal, fingerprint


def run(work):
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer
    from go2arx5_vla.sla_adapter.scale20k_training import prepare_host_batch
    original_code = work/"v71-c1-panel-code.jNQ1jO/v71_c1_combined_reader.py"
    pin(original_code,"dbf6cee7084b2fbb54f27c78943795414066a4fa6286060aa70d3af267860209")
    journal = pin(work/"v71-c1-combined-reader.ipidu2vq/SAMPLE_INPUT_HASHES.jsonl",
                  "23bf080c04acb9016d4d78aaf080dca473d1e9e5f46894a125c039000392d898")
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == 7088 and len({r["row"] for r in records}) == 7088
    target, old, c1, receiver = build(work)
    tokenizer = Tokenizer(str(pin(receiver["tokenizer"]["path"], receiver["tokenizer"]["sha256"])))
    with np.load(pin(work/"V7-C1-PAIRED-INPUTS-01/BANK.npz",c1["bank_sha256"]),allow_pickle=False) as f:
        banks = {key:f[key].copy() for key in f.files}
    hashes = {r["row"]:r["actual_input_sha256"] for r in records}
    required = set(map(int,np.r_[banks["control_target"].ravel(),banks["treatment_target"].ravel(),np.arange(8031,8245)]))
    for entry in c1["episodes"]:required.update((entry["offset"],entry["offset"]+entry["windows"]-1))
    assert set(hashes) == required
    for record in records:
        i = record["row"];ep,anchor=target.rows[i]
        assert (record["episode"],record["anchor"],record["phase_audit_only"]) == (ep["id"],anchor,ep["expert_stage_audit_only"][anchor])
        assert record["support"] == int(target.support(i).sum())
    assert len([r for r in records if r["row"]>=8031]) == 214
    for a,b in zip(banks["control_target"],banks["treatment_target"],strict=True):
        assert [hashes[int(i)]for i in a[:94]] == [hashes[int(i)]for i in b[:94]]
    groups=[]
    for step in (0,124,249):
        a,b=(prepare_host_batch(target,tokenizer,"target",range(step*96,(step+1)*96),banks[k][step])
             for k in ("control_target","treatment_target"))
        assert common_host_equal(a,b)
        indices=banks["control_target"][step,banks["auxiliary_slots"][step]]
        pa,wa=target.aux(indices);pb,wb=old.aux(indices)
        assert np.array_equal(pa,pb)and np.array_equal(wa,wb)and wa.shape==(4,40)
        groups.append(dict(step=step+1,control_host_sha256=fingerprint(a),treatment_host_sha256=fingerprint(b),
                           shared94_exact=True,original_aux_exact=True))
    sources={}
    for name in ("v3_main_place_learn","v6_reanchored_teacher_labels","v63_adapt_course","v63_adapt_data","v65_recovery_data","v71_c1_combined_reader"):
        p=Path(importlib.import_module(name).__file__);sources[name]=dict(path=str(p),sha256=sha(p))
    output=Path(mkdtemp(prefix="v71-c1-host-readback.",dir=work))
    value=dict(status="C1_8245_ORIGINAL_TARGET_HELPERS_COMBINED_READER_HOST_INPUT_PASS",
        code_sha256=sha(Path(__file__)),helper_sources=sources,reader_windows=8245,reader_episodes=98,
        reader_order_sha256=c1["reader_order_sha256"],paired_bank_rows=250,unique_actual_rows_read=7088,
        complete_original_read_journal=dict(path=str(journal),sha256=sha(journal)),
        original_reader_code_sha256=sha(original_code),original_sample_read_repeated=False,
        technical_correction="Host image dictionaries are recursive; preserve completed sample reads and fix only host comparison",
        all_new214_really_read=True,actual_common94_input_hashes_match_every_row=True,
        representative_full_host_groups=groups,original_aux_actual_rows_checked=12,
        all250_aux_index_rows_unchanged=True,actual_CUDA_noise_tau_dropout_aux_parity_qualified=False,
        actual_source_domain_assembly_qualified=False,full_model_training_qualified=False,
        new_model_forwards=0,optimizer_updates=0,physics_integrations=0,training_optimizer_visits=0)
    p=output/"ACTUAL.json";p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    print(p,sha(p),flush=True)


if __name__ == "__main__":run(Path(sys.argv[1]))
