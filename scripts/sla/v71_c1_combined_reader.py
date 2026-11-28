"""Read the exact old target helpers plus two cold suffixes; no model or updates."""

from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

from m38_gpu_preflight_v1 import pin, read, sha


C1 = "b0e286e212c2e5cfc2b9b65d9b4bea7fad210510c4999d502fbe89f07c43e67d"
R3 = "362c8756c7b7ea62a539a441dcfa5a6bdf175f4eb92f79088ed7a7ec7a884991"


def build(work):
    from openpi_client.image_tools import resize_with_pad
    from scripts.sla.core_hopper_native_scope import accepted
    from scripts.sla.hopper_site import pinned
    from v3_main_place_learn import data_scope
    from v6_reanchored_teacher_labels import bind_dataset
    from v63_adapt_course import Target
    from v63_adapt_data import read_added
    from v65_recovery_data import dataset

    c1 = read(pin(work/"V7-C1-PAIRED-INPUTS-01/ACTUAL.json", C1))
    spec = read(pin(work/"ADAPT0250-NATIVE-PLACE-01/worker/EXECUTION_SPEC.json",
                    "361709e35c2bf427d5644e7af37a925014ab52861c075d4782749afd371d6bfc"))
    _, _, receiver = accepted(spec)
    stats = dict(state=pinned(pinned(receiver["input"])["target_D1"]["statistics"])["state"],
                 actions=pinned(receiver["action"])["actions"])
    archive = Path("/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-core-multienv-wave-a-catalog-cutover-20261122-02/snapshots/TRAIN-069")
    commands = work.parent/"V3-MAIN-CONSUMED-DATA-02"
    corrected = work.parent/"v6-retention-20261126-01/REEXPRESSED-G7-V1"
    pin(commands/"MANIFEST.json", "ea8b99355b0a8fc2367d17b5e2f18e8a4d583c73ddb39b3848b1add25e143f96")
    pin(corrected/"MANIFEST.json", "1b57d74fd133a3acbfb57bdce10a7ac4b8d8b18fd7fad8ca72376530edcb2a21")
    original = data_scope(archive, commands, stats)
    bind_dataset(original, corrected, sha(corrected/"MANIFEST.json"), commands/"MANIFEST.json")
    assert len(original) == 4450
    aux_root = work.parent/"V4-LONG-EXACT-CONSUMED-AUX-01"
    aux_manifest = read(pin(aux_root/"MANIFEST.json", "584fe14655538cbe22509cd27f5fc432026808d5c577c84b6ab9ed81d2e7838b"))
    assert aux_manifest["command_manifest_sha256"] == sha(commands/"MANIFEST.json")
    widths = {}
    for row in aux_manifest["episodes"]:
        with np.load(pin(aux_root/row["file"], row["sha256"]), allow_pickle=False) as f:
            widths[row["episode"]] = tuple(f[k].copy() for k in ("prior_actual_width_m", "actual_width_m", "valid"))

    def original_aux(selected):
        pairs = []
        for i in selected:
            ep, anchor = original.rows[int(i)]
            previous, action, valid = widths[ep["id"]]
            assert valid[anchor].all() and np.array_equal(valid[anchor], original.support(int(i)))
            pairs.append((previous[anchor], action[anchor]))
        return tuple(np.asarray(p, dtype=np.float32) for p in zip(*pairs, strict=True))

    target, auxiliary = original, original_aux
    locations = read(work/"V7-D1-NATIVE-PREP-02/PHYSICAL-REPLAY-INC-LOCATIONS.json")
    digests = ("e3487b9322a6ce7e795a69a596c762a775e7475af3752d6d0142ae5f37d3f0fd",
               "b16f0993e88a4fa7058ed54fdac163021b45d95e46777166b88d2a245058cc1b",
               "91b2c0c2c4b4f8df887474bb74e1deabcc0559414b8220e2025220e240fff91f",
               "12af4e2db606688074e056ef0ebca5e89f3b13d0649cf1c472bcafbce627a737",
               "1069a89550ea667686a5670249f7b41aa950eb3e687b835fc5e600ca61c08773")
    for digest in digests:
        manifest_path = pin(locations[digest], digest)
        manifest = read(manifest_path)
        added = read_added(manifest_path.parent, manifest, stats, resize_with_pad)
        target = Target(target, added, auxiliary)
        auxiliary = target.aux
    assert len(target) == 7916
    r3_root = work/"V65-R3-COLD-02"
    target = Target(target, dataset(r3_root, read(pin(r3_root/"MANIFEST.json", R3)), stats, resize_with_pad), target.aux)
    assert len(target) == 8031
    old = target
    for entry in c1["episodes"][-2:]:
        root = Path(entry["source"])
        manifest = read(pin(root/"MANIFEST.json", entry["manifest_sha256"]))
        target = Target(target, dataset(root, manifest, stats, resize_with_pad), target.aux)
    assert len(target) == 8245
    from v61_source_bank import index_identity
    assert index_identity((ep["id"], anchor) for ep, anchor in target.rows) == c1["reader_order_sha256"]
    return target, old, c1, receiver


def fingerprint(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, dict):
            for k in sorted(v):
                h.update(k.encode()); visit(v[k])
        elif isinstance(v, str):
            h.update(v.encode())
        else:
            a = np.asarray(v)
            h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    visit(value)
    return h.hexdigest()


def common_host_equal(left, right, count=94):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(common_host_equal(left[k], right[k], count) for k in left)
    return np.array_equal(np.asarray(left)[:count], np.asarray(right)[:count])


def run(work):
    from go2arx5_vla.sla_adapter.model_v1 import Tokenizer, observation
    from go2arx5_vla.sla_adapter.scale20k_training import prepare_host_batch
    output = Path(mkdtemp(prefix="v71-c1-combined-reader.", dir=work))
    target, old, c1, receiver = build(work)
    tokenizer = Tokenizer(str(pin(receiver["tokenizer"]["path"], receiver["tokenizer"]["sha256"])))
    with np.load(pin(work/"V7-C1-PAIRED-INPUTS-01/BANK.npz", c1["bank_sha256"]), allow_pickle=False) as f:
        banks = {key: f[key].copy() for key in f.files}
    population = sorted(set(banks["control_target"].ravel()) | set(banks["treatment_target"].ravel()) | set(range(8031, 8245)))
    # Every episode boundary and partial tail is also read, even if not sampled.
    for entry in c1["episodes"]:
        offset, n = entry["offset"], entry["windows"]
        population.extend((offset, offset+n-1))
    population = sorted(set(map(int, population)))
    hashes, phases, early = {}, Counter(), 0
    journal = output/"SAMPLE_INPUT_HASHES.jsonl"
    with journal.open("x", buffering=1) as stream:
        for number, i in enumerate(population):
            item, support = target[i], target.support(i)
            assert item["actions"].shape == (40, 32) and item["state"].shape == (32,)
            assert np.isfinite(item["actions"]).all() and np.isfinite(item["state"]).all()
            assert item["image_mask"] == dict(base_0_rgb=True, left_wrist_0_rgb=True, right_wrist_0_rgb=False)
            assert support.dtype == bool and support[:10].all() and not item["actions"][~support].any()
            obs, _ = observation(item, tokenizer, drop_state=False)
            actual = dict(state=np.asarray(obs.state), tokens=np.asarray(obs.tokenized_prompt),
                token_mask=np.asarray(obs.tokenized_prompt_mask), images={k:np.asarray(v) for k,v in obs.images.items()},
                image_masks={k:np.asarray(v) for k,v in obs.image_masks.items()}, actions=item["actions"], support=support, prompt=item["prompt"])
            hashes[i] = fingerprint(actual)
            ep, anchor = target.rows[i]
            phase = ep["expert_stage_audit_only"][anchor]
            phases[phase] += 1; early += i >= 8031
            stream.write(json.dumps(dict(row=i, episode=ep["id"], anchor=anchor, phase_audit_only=phase,
                support=int(support.sum()), actual_input_sha256=hashes[i]))+"\n")
            if number % 500 == 0: print(json.dumps(dict(actual_reader_rows=number+1, total=len(population))), flush=True)
    assert early == 214
    for a, b in zip(banks["control_target"], banks["treatment_target"], strict=True):
        assert [hashes[int(i)] for i in a[:94]] == [hashes[int(i)] for i in b[:94]]
    groups = []
    for step in (0, 124, 249):
        a, b = (prepare_host_batch(target, tokenizer, "target", range(step*96, (step+1)*96), banks[k][step])
                for k in ("control_target", "treatment_target"))
        assert common_host_equal(a,b)
        indices = banks["control_target"][step, banks["auxiliary_slots"][step]]
        pa, wa = target.aux(indices); pb, wb = old.aux(indices)
        assert np.array_equal(pa,pb) and np.array_equal(wa,wb) and wa.shape == (4,40)
        groups.append(dict(step=step+1, control_host_sha256=fingerprint(a), treatment_host_sha256=fingerprint(b),
                           shared94_exact=True, original_aux_exact=True))
    sources = {}
    for name in ("v3_main_place_learn", "v6_reanchored_teacher_labels", "v63_adapt_course", "v63_adapt_data", "v65_recovery_data"):
        p = Path(importlib.import_module(name).__file__);sources[name] = dict(path=str(p), sha256=sha(p))
    receipt = dict(status="C1_8245_ORIGINAL_TARGET_HELPERS_COMBINED_READER_HOST_INPUT_PASS",
        code_sha256=sha(Path(__file__)), helper_sources=sources, reader_windows=len(target), reader_episodes=98,
        reader_order_sha256=c1["reader_order_sha256"], original_8031_delegated=True,
        all_new214_really_read=True, unique_actual_rows_read=len(population), phase_counts_audit_only=dict(phases),
        journal=dict(path=str(journal),sha256=sha(journal)), paired_bank_rows=250,
        actual_common94_input_hashes_match_every_row=True, representative_full_host_groups=groups,
        original_aux_slots_all_rows_unchanged=True, actual_CUDA_noise_tau_dropout_aux_parity_qualified=False,
        actual_source_domain_assembly_qualified=False, full_model_training_qualified=False,
        training_optimizer_visits=0, new_model_forwards=0, optimizer_updates=0, physics_integrations=0)
    p = output/"ACTUAL.json";p.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(p,sha(p),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
