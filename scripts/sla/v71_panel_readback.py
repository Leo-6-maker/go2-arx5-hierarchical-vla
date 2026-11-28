"""Independently verify the new CPU-sealed TRAIN panel against original archives."""

import io
import json
from pathlib import Path
import sys
import tarfile

from v71_panel_prepare import (INDEX, INPUT_FIELDS, NOISE_IDS, ORIGINAL_PANEL,
    PHASES, PROTECTED, REPLAY, choose_episodes, pin, read, sha)


def run(work, panel_path):
    import numpy as np

    panel = read(panel_path)
    assert panel["status"] == "CPU_ADDITIONAL_TRAIN_12_REAL_INPUTS_SEALED_CUDA_NOISE_AND_FORWARD_NOT_RUN"
    assert panel["source_index_sha256"] == INDEX and panel["original37_panel_sha256"] == ORIGINAL_PANEL
    assert panel["full_physical_replay_reused_sha256"] == REPLAY
    assert panel["protected_population_sha256"] == PROTECTED
    assert not panel["actual_CUDA_noise_materialized"] and panel["noise_ids"] == list(NOISE_IDS)
    assert panel["actual_model_forwards"] == panel["actual_model_loads"] == panel["optimizer_updates"] == panel["native_integrations"] == 0
    package = Path("/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/slago2-embodiment-a93-r3-hub-20261127-01")
    index = read(pin(package/"index.json", INDEX))
    lookup = {r["episode"]: r for r in index["episodes"]}
    original = read(pin(package.parent/"v7-b6-p100.NlJUH4/TRAIN-PANEL/PANEL.json", ORIGINAL_PANEL))
    old_names = {r["episode"] for r in original["frames"]}
    old_scenes = {lookup[name]["scene_group_sha256"] for name in old_names if name in lookup}
    protected = read(pin(work/"v63-place-core-code-01/PROTECTED_POPULATION.json", PROTECTED))
    blocked = {r["scene"]["sha256"] for r in protected["clusters"] if r.get("split") in ("QUAL", "DEV", "VAL", "CONF", "TEST")}
    assert panel["selected_episodes"] == choose_episodes(panel["candidate_episodes"], old_scenes)
    assert len(panel["frames"]) == 12 and len({r["id"] for r in panel["frames"]}) == 12
    assert not {r["episode"] for r in panel["frames"]}&old_names
    assert not {r["scene_group_sha256"] for r in panel["frames"]}&blocked
    audit = read(pin(panel["audit_geometry"]["path"], panel["audit_geometry"]["sha256"]))
    assert audit["model_input"] is False and len(audit["rows"]) == 12
    verified, digests = [], set()
    for selected in panel["selected_episodes"]:
        entry = lookup[selected["episode"]]
        assert entry["split"] == "TRAIN" and entry["task"].startswith("PLACE-")
        archive_path = pin(package/entry["path"], entry["archive_sha256"])
        digests.add(entry["archive_sha256"])
        with tarfile.open(archive_path, "r") as archive:
            stream = archive.extractfile("labels.npz")
            with stream, np.load(io.BytesIO(stream.read()), allow_pickle=False) as f:
                labels = {k: f[k].copy() for k in f.files}
            rows = [r for r in panel["frames"] if r["episode"] == selected["episode"]]
            assert [r["phase"] for r in rows] == list(PHASES)
            for row in rows:
                phase, anchor = row["phase"], row["zero_based_anchor"]
                pool = np.flatnonzero((labels["phase"] == phase)&labels["valid"].all(axis=1))
                assert anchor == int(pool[len(pool)//2]) and row["noise_ids"] == list(NOISE_IDS)
                assert row["native_step"] == labels["native_step"][anchor]
                assert row["actual_CUDA_noise_sha256"] is None
                with np.load(pin(row["input"]["path"], row["input"]["sha256"]), allow_pickle=False) as f:
                    assert set(f.files) == INPUT_FIELDS
                    assert np.array_equal(f["state_eef10"], labels["state_eef10"][anchor])
                    assert np.array_equal(f["physical_action7"], labels["action"][anchor])
                    assert np.array_equal(f["valid"], labels["valid"][anchor]) and f["valid"].all()
                    assert np.array_equal(f["T_policy_from_mount"], entry["T_policy_from_mount"])
                    frame_stream = archive.extractfile(f"frames-{anchor//16:03d}.npz")
                    with frame_stream, np.load(io.BytesIO(frame_stream.read()), allow_pickle=False) as images:
                        assert np.array_equal(f["body_rgb"], images["rgb"][anchor%16, 0])
                        assert np.array_equal(f["wrist_rgb"], images["rgb"][anchor%16, 1])
                previous = row["previous_command"]
                assert previous["width_m"] == float(labels["prior_actual_width_m"][anchor])
                assert abs(previous["query_native_s"]-.002*row["native_step"]) < 1e-12
                assert abs(previous["source_native_s"]-.002*(row["native_step"]-25)) < 1e-12
                verified.append(dict(frame=row["id"], input_sha256=row["input"]["sha256"],
                    full_H40=True, exact_original_RGB_state_label_prior=True))
    assert len(digests) == 4 and len(verified) == 12
    output = panel_path.parent/"READBACK.json"
    value = dict(status="CPU_ADDITIONAL_TRAIN_12_INPUTS_INDEPENDENT_ARCHIVE_READBACK_PASS",
        code_sha256=sha(Path(__file__)), panel_sha256=sha(panel_path), inputs=verified,
        original_archives_checked=4, selected_states_checked=12,
        original37_episode_overlap=0, protected_scene_overlap=0,
        actual_CUDA_noise_identity_verified=False, model_path_or_candidate_qualified=False,
        proposed_forwards=72, new_model_forwards=0, optimizer_updates=0, native_integrations=0)
    with output.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+"\n")
    print(output, sha(output), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: v71_panel_readback.py WORK_ROOT PANEL_JSON")
    run(Path(sys.argv[1]), Path(sys.argv[2]))
