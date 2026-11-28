"""Seal additional TRAIN observations before new retention-endpoint output exists.

CPU/archive preparation only.  This uses the original fixed37 six-field model
input contract; audit object geometry is stored separately and never in INPUT.
It does not instantiate a policy, generate CUDA noise, or integrate physics.
"""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


INDEX = "9d9396b503064b9fc94646db1e38c0c3a3ca1a1a24b254310644bd21fca43f56"
ORIGINAL_PANEL = "a52c72a1d0c14ac4823f084ab51f5dd0a67c5ad80fa0433285e39a3a3afb0afd"
REPLAY = "f7f332d0ec16edbd711e838064d6d4a45813260d5807caf5ba09fc13d48f6da4"
PROTECTED = "a1dfa32f329cb91d474e20488cbeeafa3dc41858f32dacd6cd593dbed61bbb26"
PHASES = ("CLOSE", "LIFT", "OPEN")
NOISE_IDS = (529710, 529711, 529712)
INPUT_FIELDS = {"body_rgb", "wrist_rgb", "state_eef10", "T_policy_from_mount", "physical_action7", "valid"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pin(path, expected):
    p = Path(path)
    if sha(p) != expected:
        raise ValueError(f"Changed immutable input: {p}")
    return p


def read(path):
    return json.loads(Path(path).read_bytes())


def choose_episodes(candidates, old_scenes, count=4):
    """Metadata-only, deterministic scene-first selection without action scores."""
    ordered = sorted(candidates, key=lambda r: (r["scene"] in old_scenes, r["scene"], r["episode"]))
    if len({r["episode"] for r in ordered}) != len(ordered):
        raise ValueError("Duplicate episode identity")
    selected, scenes = [], set()
    for row in ordered:
        if row["scene"] not in scenes:
            selected.append(row)
            scenes.add(row["scene"])
        if len(selected) == count:
            return selected
    selected_ids = {r["episode"] for r in selected}
    for row in ordered:
        if row["episode"] not in selected_ids:
            selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(ordered)} eligible complete PLACE episodes; need {count}")


def phase_anchor(phases, full, phase):
    available = [i for i, (p, valid) in enumerate(zip(phases, full, strict=True)) if p == phase and valid]
    if not available:
        raise ValueError(f"No actual complete H40 query in {phase}")
    return available[len(available)//2]


def labels_from_tar(package, entry, *, verify_archive=False):
    import numpy as np

    path = package/entry["path"]
    if path.stat().st_size != entry["archive_bytes"]:
        raise ValueError("Public archive size changed")
    if verify_archive:
        pin(path, entry["archive_sha256"])
    with tarfile.open(path, "r") as archive:
        member = archive.extractfile("labels.npz")
        if member is None:
            raise ValueError("Missing original labels.npz")
        with member, np.load(io.BytesIO(member.read()), allow_pickle=False) as f:
            return {k: f[k].copy() for k in f.files}


def prepare(work, output):
    import numpy as np

    if output.exists():
        raise ValueError("Preserve an existing or unknown panel; use a fresh output")
    package = Path("/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/slago2-embodiment-a93-r3-hub-20261127-01")
    source_panel = package.parent/"v7-b6-p100.NlJUH4/TRAIN-PANEL/PANEL.json"
    original = read(pin(source_panel, ORIGINAL_PANEL))
    index = read(pin(package/"index.json", INDEX))
    replay_path = work/"v7-full-physical-label-replay.pmt24d0m/ACTUAL.json"
    replay = read(pin(replay_path, REPLAY))
    protected_path = work/"v63-place-core-code-01/PROTECTED_POPULATION.json"
    protected = read(pin(protected_path, PROTECTED))
    excluded_scenes = {r["scene"]["sha256"] for r in protected["clusters"]
                       if r.get("split") in ("QUAL", "DEV", "VAL", "CONF", "TEST")}
    if replay["status"] != "FULL_96_PHYSICAL_LABEL_REPLAY_PASS" or replay["public_index_sha256"] != INDEX:
        raise ValueError("Use the original complete physical label population")
    by_episode = {r["episode"]: r for r in index["episodes"]}
    case_map = {r["episode"]: r for r in replay["episodes"]}
    old_episodes = {r["episode"] for r in original["frames"]}
    old_scenes = {r["scene_group_sha256"] for name, r in by_episode.items() if name in old_episodes}
    if len(case_map) != 96 or len(original["frames"]) != 37:
        raise ValueError("Original fixed populations changed")
    candidates, excluded = [], []
    cached = {}
    for entry in index["episodes"]:
        name = entry["episode"]
        reason = None
        if entry["split"] != "TRAIN" or not entry["task"].startswith("PLACE-"):
            reason = "NOT_ORDINARY_COMPLETE_PLACE_TRAIN"
        elif name in old_episodes:
            reason = "EPISODE_ALREADY_IN_ORIGINAL37"
        elif entry["scene_group_sha256"] in excluded_scenes:
            reason = "PROTECTED_SCENE"
        elif not all(entry["phases"].get(p, 0) for p in PHASES):
            reason = "MISSING_REQUIRED_TASK_PHASE"
        if reason:
            excluded.append(dict(episode=name, reason=reason))
            continue
        record = case_map[name]
        case = Path(record["canonical_original_case"])
        terminal = read(pin(case/"RESULT.private.json", record["result_sha256"]))
        lease = read(case/"control/LEASE.json")
        spec = read(pin(case/"EXECUTION_SPEC.json", lease["spec_sha256"]))
        score = terminal["detail"]["score"]
        if not (lease["status"] == "CLOSED" and terminal["completed"] and terminal["shutdown_clean"]
                and not terminal["unsafe"] and not terminal["technical_failure"]
                and score["task_success"] and score["ever_target_grasp"] and score["ever_target_lift20mm"]
                and score["inside_selected_region"] and score["released"] and score["stable_release_condition"]
                and not score["unsafe_states"] and not score["missing_native_intervals"]
                and spec["collection_split"] == "TRAIN"
                and spec["frozen_files"][spec["model_path"]] == entry["scene_group_sha256"]):
            raise ValueError(f"Admitted original episode has an inconsistent native terminal: {name}")
        data = labels_from_tar(package, entry)
        if len(data["phase"]) != entry["windows"] or Counter(data["phase"].tolist()) != entry["phases"]:
            raise ValueError("Phase/episode identity changed")
        try:
            anchors = {p: phase_anchor(data["phase"].tolist(), data["valid"].all(axis=1).tolist(), p) for p in PHASES}
        except ValueError:
            excluded.append(dict(episode=name, reason="NO_COMPLETE_H40_IN_REQUIRED_PHASE"))
            continue
        candidate = dict(episode=name, scene=entry["scene_group_sha256"], anchors=anchors,
                         native_result_sha256=record["result_sha256"], original_case=str(case))
        candidates.append(candidate)
        cached[name] = data
    selected = choose_episodes(candidates, old_scenes)
    # Verify six-field input ABI against an actually sealed original Teacher input.
    template = next(r for r in original["frames"] if r["has_real_teacher_label"])
    with np.load(pin(template["input"]["path"], template["input"]["sha256"]), allow_pickle=False) as f:
        if set(f.files) != INPUT_FIELDS:
            raise ValueError("Original six-field model-input contract changed")
        template_shapes = {k: (f[k].shape, str(f[k].dtype)) for k in f.files}
    output.mkdir(mode=0o700)
    frames, audit = [], []
    for number, selected_entry in enumerate(selected):
        name = selected_entry["episode"]
        entry, record = by_episode[name], case_map[name]
        data = labels_from_tar(package, entry, verify_archive=True)
        case = Path(selected_entry["original_case"])
        terminal = read(pin(case/"RESULT.private.json", record["result_sha256"]))
        lease = read(case/"control/LEASE.json")
        spec = read(pin(case/"EXECUTION_SPEC.json", lease["spec_sha256"]))
        cap_ref = terminal["detail"]["capture"]
        capture = read(pin(cap_ref["path"], cap_ref["sha256"]))
        query_ref = capture["labels"]
        queries = read(pin(query_ref["path"], record["original_queries_sha256"]))
        if query_ref["sha256"] != record["original_queries_sha256"] or len(queries) != entry["windows"]:
            raise ValueError("Original actual queries changed")
        wanted = {int(data["native_step"][k]) for k in selected_entry["anchors"].values()}
        samples = {}
        path = pin(case/"native-01/MOBILE_SAMPLES.private.jsonl", record["native_samples_sha256"])
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["native_end_step"] in wanted:
                    if row["native_end_step"] in samples:
                        raise ValueError("Duplicate preceding consumer interval")
                    samples[row["native_end_step"]] = row
        for phase in PHASES:
            k = selected_entry["anchors"][phase]
            tick, query = int(data["native_step"][k]), queries[k]
            recent, before = query["recent_reference"], samples[tick]
            if not (query["native_step"] == tick and query["phase"] == phase
                    and np.array_equal(query["state_eef10"], data["state_eef10"][k])
                    and before["native_start_step"] == tick-25 and before["ticks"] == 25 and before["safety_valid"]
                    and recent["native_step"] == tick and recent["exact_receiver_knot"]
                    and recent["accepted_wire_sha256"] == before["installed_reference_sha256"]
                    and abs(.044*before["installed_EEF10"][9]-data["prior_actual_width_m"][k]) < 1e-12):
                raise ValueError("Actual image/query/prior-consumption witness mismatch")
            with tarfile.open(package/entry["path"], "r") as archive:
                member = archive.extractfile(f"frames-{k//16:03d}.npz")
                if member is None:
                    raise ValueError("Selected real RGB shard missing")
                with member, np.load(io.BytesIO(member.read()), allow_pickle=False) as f:
                    slot = k % 16
                    if not (np.array_equal(f["state_eef10"][slot], data["state_eef10"][k])
                            and f["native_step"][slot] == tick):
                        raise ValueError("Actual selected RGB and state use different clocks")
                    rgb = f["rgb"][slot].copy()
            packet = output/f"ADDITIONAL-{number}-{phase}.npz"
            # Same six arrays as v7_parent_anchor_train_panel.freeze; no GT or phase.
            payload = dict(body_rgb=rgb[0], wrist_rgb=rgb[1], state_eef10=data["state_eef10"][k],
                T_policy_from_mount=np.asarray(entry["T_policy_from_mount"]),
                physical_action7=data["action"][k], valid=data["valid"][k])
            if {k: (v.shape, str(v.dtype)) for k, v in payload.items()} != template_shapes:
                raise ValueError("Additional observation differs from original input ABI")
            if not payload["valid"].all() or not np.isfinite(payload["physical_action7"]).all():
                raise ValueError("The selected phase lacks full true H40 support")
            with packet.open("xb") as stream:
                np.savez(stream, **payload)
            frame = dict(id=packet.stem, episode=name, scene_group_sha256=entry["scene_group_sha256"],
                phase=phase, query=k+1, zero_based_anchor=k, native_step=tick,
                input=dict(path=str(packet), sha256=sha(packet)), language=entry["language"],
                noise_ids=list(NOISE_IDS), actual_CUDA_noise_sha256=None, has_real_teacher_label=True,
                previous_command=dict(width_m=float(data["prior_actual_width_m"][k]),
                    query_native_s=.002*tick, source_native_s=.002*(tick-25)))
            frames.append(frame)
            audit.append(dict(frame=frame["id"], native_result_sha256=record["result_sha256"],
                original_query_sha256=query_ref["sha256"], sample_log_sha256=record["native_samples_sha256"],
                accepted_wire_sha256=recent["accepted_wire_sha256"], policy_from_world=spec["policy_from_world"],
                actual_TCP_world=query["actual_state"]["tcp"],
                target_object_world=query["actual_state"].get("object_pose"),
                all_objects_world_audit_only=query["actual_state"].get("objects"),
                object_geometry_in_student_input=False, controller_selected_reference="MISSING_NOT_DIRECTLY_MEASURED"))
    if len(frames) != 12 or len({r["episode"] for r in frames}) != 4:
        raise ValueError("The frozen additional TRAIN panel is incomplete")
    audit_path = output/"GEOMETRY_AUDIT.private.json"
    audit_path.write_text(json.dumps(dict(rows=audit, model_input=False), indent=2, allow_nan=False)+"\n")
    value = dict(status="CPU_ADDITIONAL_TRAIN_12_REAL_INPUTS_SEALED_CUDA_NOISE_AND_FORWARD_NOT_RUN",
        split="TRAIN_DIAGNOSTIC_NOT_HELDOUT_TRAINING_DATA", code_sha256=sha(Path(__file__)),
        source_index_sha256=INDEX, original37_panel_sha256=ORIGINAL_PANEL,
        full_physical_replay_reused_sha256=REPLAY, protected_population_sha256=PROTECTED,
        selection="Sort unseen-to-original37 scenes first, then scene hash and episode; first episode per scene before deterministic fallback; middle full-H40 query in each phase",
        candidate_episodes=candidates, excluded_episodes=excluded, selected_episodes=selected,
        selected_scene_count=len({r["scene"] for r in selected}),
        all_selected_scenes_absent_from_original37=not bool({r["scene"] for r in selected}&old_scenes),
        original37_episode_overlap=[], protected_scene_overlap=[], frames=frames,
        noise_ids=list(NOISE_IDS), independent_noise_draws_per_state=3,
        actual_CUDA_noise_materialized=False, actual_noise_identity_status="MISSING_NOT_CPU_SUBSTITUTED",
        proposed_models=["R4", "NEW_QUALIFIED_FROZEN_EXPERT_ENDPOINT"], maximum_proposed_model_forwards=72,
        newly_allocated_forwards=0, actual_model_forwards=0, actual_model_loads=0,
        audit_geometry=dict(path=str(audit_path), sha256=sha(audit_path), passed_to_model=False),
        original_six_field_input_ABI_verified=True,
        packet_construction_source="Same six arrays as scripts/sla/v7_parent_anchor_train_panel.py:freeze at execution07c433dd; original whole-panel function is not called because it would regenerate the old37",
        original37_forward_repeated=False,
        full96_physical_replay_repeated=False, model_candidate_outputs_used_for_selection=False,
        native_integrations=0, optimizer_updates=0, native_admission=False)
    panel = output/"PANEL.json"
    panel.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    print(panel, sha(panel), flush=True)
    return value


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: v71_panel_prepare.py WORK_ROOT FRESH_OUTPUT")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
