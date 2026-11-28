"""Compare closed D1 Teacher stages using consumed clocks and static archive geometry.

No policy call, optimizer update, simulator integration, controller intervention, or
original archive mutation is performed.  PD arrays remain in their recorded order;
the controller's internally selected reference is explicitly unavailable.
"""

from bisect import bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import mkdtemp


PHASES = ("PREGRASP", "DESCEND", "CLOSE", "LIFT")
CASES = (
    ("V7-D1-EARLY-NATIVE-01", "V7_D1_EARLY_TRAIN_15", "f165596c1c87bb62a18ea167ffa05e71da952532477e709e1ea236372deab931", 16453, 100, 1000, True),
    ("V7-D1-EARLY-NATIVE-02", "V7_D1_EARLY_TRAIN_17", "d88e246379089963f253a9d5faf31ebfb4c62c69f03eda82ffc299c2f242926c", 18203, 42, 415, False),
    ("V7-D1-EARLY-NATIVE-03", "V7_D1_EARLY_TRAIN_19", "f7884d82843070ef80204e2466de595a72932ab6f652e1935963f54015f5c435", 17703, 114, 1140, True),
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def pinned(path, expected):
    p = Path(path)
    if digest(p) != expected:
        raise ValueError(f"Source hash changed: {p}")
    return p


def journal(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def norm(values):
    return math.sqrt(sum(float(x)**2 for x in values))


def delta(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions changed")
    return [float(x)-float(y) for x, y in zip(a, b, strict=True)]


def xyz(matrix):
    return [float(matrix[i][3]) for i in range(3)]


def percentiles(values):
    values = sorted(map(float, values))
    if not values:
        return None
    answer = {}
    for name, probability in (("min", 0), ("p50", .5), ("p95", .95), ("max", 1)):
        index = probability*(len(values)-1)
        lower, upper = math.floor(index), math.ceil(index)
        answer[name] = values[lower]+(index-lower)*(values[upper]-values[lower])
    return answer


def task_phase(queries, start_tick):
    starts = [q["native_step"] for q in queries]
    index = bisect_right(starts, start_tick)-1
    if index < 0:
        raise ValueError("Do not assign student atoms to Teacher phases")
    return queries[index]["phase"]


def causal_controls(path, ticks):
    """Read one stream; preserve the last control record no later than each tick."""
    ticks = sorted(set(ticks))
    result, previous, next_index, last_time = {}, None, 0, -math.inf
    for row in journal(path):
        if "sim_time_s" not in row:
            continue
        current = float(row["sim_time_s"])
        if not math.isfinite(current) or current < last_time-1e-9:
            raise ValueError("Control simulation time must not run backwards")
        last_time = current
        while next_index < len(ticks) and .002*ticks[next_index] < current-1e-9:
            result[ticks[next_index]] = previous
            next_index += 1
        previous = row
        if next_index == len(ticks):
            break
    while next_index < len(ticks):
        result[ticks[next_index]] = previous
        next_index += 1
    for tick, row in result.items():
        if row is not None and row["sim_time_s"] > .002*tick+1e-9:
            raise ValueError("A future PD/control row was attached to a physical state")
    return result


def control_record(row, tick):
    if row is None:
        return dict(status="MISSING_NO_CAUSAL_CONTROL_ROW")
    fields = ("control_calls", "fsm", "arm_mode", "running", "q_target", "kp", "kd", "tau", "ctrl")
    result = {key: row[key] for key in fields if key in row}
    result.update(status="RECORDED_CONTROL_ROW", sim_time_s=row["sim_time_s"],
                  age_s=max(0., .002*tick-float(row["sim_time_s"])),
                  vector_order="ORIGINAL_RECORDED_ORDER_NO_UNVERIFIED_ARM_MAPPING")
    for key in ("q_target", "kp", "kd", "tau", "ctrl"):
        if key in result and (not isinstance(result[key], list) or not all(math.isfinite(float(x)) for x in result[key])):
            raise ValueError(f"Nonfinite/malformed recorded control field {key}")
    return result


def stage_summary(phase, queries, motion, snapshots, terminal_tick, unsafe):
    qrows = [q for q in queries if q["phase"] == phase]
    rows = [r for r in motion if r["phase"] == phase]
    if not qrows:
        return dict(phase=phase, status="NOT_REACHED", teacher_queries=0, full_atoms=0,
                    not_reached_is_not_a_measured_stage_failure=True)
    start = qrows[0]["native_step"]
    if not rows:
        return dict(phase=phase, status="NO_FULL_ATOM_AFTER_QUERY", teacher_queries=len(qrows), full_atoms=0,
                    first_query_tick=start, terminal_tick=terminal_tick)
    first, last = snapshots[start], rows[-1]
    actual_delta = delta(last["tcp_world_m"], first["tcp_world_m"])
    ref_delta = delta(last["accepted_world_m"], first["accepted_world_m"])
    value = dict(phase=phase, status="OBSERVED_COMPLETE_ATOMS", teacher_queries=len(qrows), full_atoms=len(rows),
        first_query_tick=start, last_full_atom_tick=last["tick"], full_consumed_duration_s=.05*len(rows),
        actual_TCP_delta_mm=[1000*x for x in actual_delta], accepted_reference_delta_mm=[1000*x for x in ref_delta],
        actual_mount_delta_mm=[1000*x for x in delta(last["mount_world_m"], first["mount_world_m"])],
        actual_root_translation_delta_mm=[1000*x for x in delta(last["base_xyz_m"], first["base_xyz_m"])],
        tracking_norm_mm=percentiles(r["tracking_norm_mm"] for r in rows),
        tracking_vertical_mm=percentiles(r["tracking_xyz_mm"][2] for r in rows),
        min_wrist_table_distance_mm=min(r["geometry"]["wrist_table_distance_mm"] for r in rows),
        min_pad_table_distance_mm=min(r["geometry"]["pad_table_distance_mm"] for r in rows),
        arm_joint_total_change_rad=delta(last["arm_qpos_rad"], first["arm_qpos_rad"]),
        arm_velocity_norm=percentiles(r["arm_qvel_norm"] for r in rows),
        max_foot_geom_center_drift_from_handoff_mm=max((r["maximum_foot_geom_center_drift_mm"] for r in rows
            if r["maximum_foot_geom_center_drift_mm"] is not None),default=None),
        recorded_foot_contact_counts=dict(Counter(str(r["geometry"]["foot_contact_count"]) for r in rows)),
        foot_contact_mapping_available=all(r["foot_geometry_available"] for r in rows),
        control_age_s=percentiles(r["control"]["age_s"] for r in rows if r["control"]["status"] == "RECORDED_CONTROL_ROW"),
        available_control_rows=sum(r["control"]["status"] == "RECORDED_CONTROL_ROW" for r in rows),
        static_state_evolution_not_causal_intervention=True,
        right_censored_by_STOP=bool(unsafe and queries[-1]["phase"] == phase),
        partial_terminal_ticks=terminal_tick-last["tick"] if queries[-1]["phase"] == phase else 0)
    selected = {}
    for elapsed in (.25, .5, 1.):
        threshold = start+round(elapsed/.002)
        candidate = next((r for r in rows if r["tick"] == threshold), None)
        if candidate is not None:
            selected[str(elapsed)] = dict(tick=candidate["tick"],
                actual_TCP_delta_mm=[1000*x for x in delta(candidate["tcp_world_m"], first["tcp_world_m"])],
                accepted_reference_delta_mm=[1000*x for x in delta(candidate["accepted_world_m"], first["accepted_world_m"])],
                actual_mount_delta_mm=[1000*x for x in delta(candidate["mount_world_m"], first["mount_world_m"])],
                pad_table_distance_mm=candidate["geometry"]["pad_table_distance_mm"],
                tracking_xyz_mm=candidate["tracking_xyz_mm"])
    value["fixed_phase_elapsed_snapshots"] = selected
    return value


def analyze(work, definition, output):
    import mujoco
    import numpy as np
    from go2arx5_vla.world_model.multitask_state_v6 import packets
    from go2arx5_vla.world_model.native_replay import forbid_integration

    root_name, name, expected, handoff, query_count, atom_count, assisted = definition
    case = work/root_name/name
    terminal = read(pinned(case/"RESULT.private.json", expected))
    assert terminal["shutdown_clean"] and not terminal["technical_failure"]
    trace = terminal["trace_audit"]
    if trace["STOP_observed"]:
        assert trace["integrations_after_first_STOP"] == 0
    else:
        assert trace["integrations_after_first_STOP"] is None and not terminal["physics_stops"]
    detail = terminal["detail"]
    if assisted:
        assert detail["recovery_task_success"] and not detail["task_success"]
    else:
        assert detail is None and terminal["unsafe"] and trace["STOP_observed"]
    for root in (case, case.parent, case.parent/"worker"):
        assert read(root/"control/LEASE.json")["status"] == "CLOSED"
    spec = read(pinned(case/"EXECUTION_SPEC.json", read(case/"control/LEASE.json")["spec_sha256"]))
    raw = case/"native-01"
    capture_ref = detail["capture"] if detail is not None else dict(
        path=str(raw/"LIVE_DATA/MANIFEST.private.json"),
        sha256="09c8f3f2d9a53e63d2bac4226ca09b087e1c19838b7bdfb88da10dbc5f5254a4")
    capture = read(pinned(capture_ref["path"], capture_ref["sha256"]))
    queries = read(pinned(capture["labels"]["path"], capture["labels"]["sha256"]))
    assert len(queries) == query_count and queries[0]["native_step"] == handoff
    assert [q["native_step"] for q in queries] == list(range(handoff, handoff+250*query_count, 250))
    all_samples = list(journal(raw/"MOBILE_SAMPLES.private.jsonl"))
    full = [s for s in all_samples if s["native_start_step"] >= handoff]
    assert len(full) == atom_count
    assert all(s["ticks"] == 25 and s["native_end_step"]-s["native_start_step"] == 25 and s["safety_valid"] for s in full)
    assert [s["native_start_step"] for s in full] == list(range(handoff, handoff+25*atom_count, 25))
    sequence = [s["gripper_command"]["sequence"] for s in full]
    assert sequence == list(range(sequence[0], sequence[0]+atom_count))
    end_tick = terminal["actual_native_integrations"]
    accepted = {}
    command_phases = Counter()
    for r in journal(raw/"COMMANDS.private.jsonl"):
        command_phases[r.get("phase", "MISSING")] += 1
        if r.get("phase") == "mobile-accepted-boundary-050":
            assert r["native_step"] not in accepted and r["exact_receiver_knot"]
            accepted[r["native_step"]] = r
    wanted = {handoff, end_tick, *(s["native_end_step"] for s in full), *(q["native_step"] for q in queries)}
    states = {p["step"]: p for p in packets(raw/"state.bin.journal") if p["step"] in wanted}
    assert set(states) == wanted
    controls = causal_controls(raw/"control.jsonl", wanted)
    model_path = pinned(spec["model_path"], spec["frozen_files"][spec["model_path"]])
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    tcp, mount = model.site("x5_ee").id, model.body("x5_base_link").id
    arm = [model.joint(f"x5_joint{i}").id for i in range(1, 7)]
    qadr, vadr = [int(model.jnt_qposadr[j]) for j in arm], [int(model.jnt_dofadr[j]) for j in arm]
    table = [i for i in range(model.ngeom) if model.geom(i).name == "task_table"]
    wrist_all = [i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name == "x5_link6"]
    def collides_with_table(i):
        return any((int(model.geom_contype[i]) & int(model.geom_conaffinity[j]))
                   or (int(model.geom_contype[j]) & int(model.geom_conaffinity[i])) for j in table)
    wrist = [i for i in wrist_all if collides_with_table(i)]
    pads = [i for i in range(model.ngeom) if model.geom(i).name in ("task_left_pad", "task_right_pad")]
    foot = [i for i in range(model.ngeom) if model.geom(i).name in ("FL", "FR", "RL", "RR")]
    assert {model.geom(i).name for i in foot} == {"FL", "FR", "RL", "RR"}
    assert table and wrist and len(pads) == 2
    root_body = int(model.jnt_bodyid[0])
    initial_foot = None

    def snapshot(tick, reference=None, source_sample=None):
        nonlocal initial_foot
        packet = states[tick]
        qpos, qvel = packet["qpos"], packet["qvel"]
        data.qpos[:] = qpos
        mujoco.mj_fwdPosition(model, data)
        tcp_xyz, mount_xyz = data.site_xpos[tcp].tolist(), data.xpos[mount].tolist()
        if source_sample is not None:
            assert max(abs(x-y) for x,y in zip(tcp_xyz, xyz(source_sample["actual_TCP"]))) < 1e-9
            assert max(abs(x-y) for x,y in zip(mount_xyz, xyz(source_sample["actual_mount"]))) < 1e-9
        current_feet = {model.geom(i).name: data.geom_xpos[i].copy() for i in foot}
        if initial_foot is None:
            initial_foot = current_feet
        drift = {name:1000*float(np.linalg.norm(pos-initial_foot[name])) for name,pos in current_feet.items()}
        contacts = []
        for contact in packet["contacts"]:
            ids = [int(contact[k]) for k in ("geom0", "geom1")]
            if any(i in foot for i in ids):
                contacts.append(dict(geoms=[model.geom(i).name for i in ids],
                    distance_m=contact["distance_m"], normal_force_N=contact["wrench"][0]))
        base_R = data.xmat[root_body].reshape(3,3)
        base_roll = math.atan2(float(base_R[2,1]),float(base_R[2,2]))
        base_pitch = math.atan2(-float(base_R[2,0]),math.hypot(float(base_R[2,1]),float(base_R[2,2])))
        value = dict(tick=tick, sim_time_s=.002*tick, tcp_world_m=tcp_xyz, mount_world_m=mount_xyz,
            base_xyz_m=list(map(float,qpos[:3])), base_roll_pitch_deg=[math.degrees(base_roll),math.degrees(base_pitch)],
            base_generalized_velocity=list(map(float,qvel[:6])),
            arm_qpos_rad=[float(qpos[i]) for i in qadr], arm_qvel_rad_s=[float(qvel[i]) for i in vadr],
            arm_qvel_norm=norm(qvel[i] for i in vadr),
            geometry=dict(wrist_table_distance_mm=1000*min(mujoco.mj_geomDistance(model,data,a,b,.25,None) for a in wrist for b in table),
                pad_table_distance_mm=1000*min(mujoco.mj_geomDistance(model,data,a,b,.25,None) for a in pads for b in table),
                foot_contacts=contacts,foot_contact_count=len(contacts) if foot else None,foot_geom_center_drift_mm=drift,
                geometry_scope="Static reconstruction; only collision-compatible wrist geoms; distance search capped at 250mm"),
            maximum_foot_geom_center_drift_mm=max(drift.values(),default=None),
            foot_geometry_available=bool(foot),
            control=control_record(controls[tick],tick))
        if reference is not None:
            assert reference["native_step"] == tick and reference["exact_receiver_knot"]
            assert reference["receiver_bound_start_s"] <= .002*tick+1e-8
            assert reference["receiver_observation_time_s"] <= .002*tick+1e-8
            accepted_xyz = list(map(float, reference["accepted_pose7"][:3]))
            value.update(accepted_world_m=accepted_xyz,
                accepted_wire_sha256=reference["accepted_wire_sha256"],
                tracking_xyz_mm=[1000*x for x in delta(tcp_xyz,accepted_xyz)],
                tracking_norm_mm=1000*norm(delta(tcp_xyz,accepted_xyz)))
        return value

    motion, query_snapshots = [], {}
    with forbid_integration(mujoco) as effects:
        snapshot(handoff)  # Establish one physical handoff origin for foot displacement.
        for q in queries:
            query_snapshots[q["native_step"]] = snapshot(q["native_step"],q["recent_reference"])
            assert max(abs(x-y) for x,y in zip(query_snapshots[q["native_step"]]["tcp_world_m"],xyz(q["actual_state"]["tcp"]))) < 1e-9
        for s in full:
            tick = s["native_end_step"]
            boundary = accepted[tick]
            assert boundary["accepted_wire_sha256"] == s["installed_reference_sha256"]
            row = snapshot(tick,boundary,s)
            row.update(phase=task_phase(queries,s["native_start_step"]), native_start_tick=s["native_start_step"],
                gripper_sequence=s["gripper_command"]["sequence"],
                installed_50ms_EEF10=s["installed_EEF10"], target_endpoint_EEF10=s["target_endpoint_EEF10"],
                arm_request_count=s["arm_requests"], base_command_count=s["base_commands"],
                controller_selected_reference_status=s["controller_selected_reference"],
                measured_MPC_mount=s["measured_MPC_mount"], solver_exact_installed_targets=s["solver_exact_installed_targets"])
            assert isinstance(row["arm_request_count"],int) and isinstance(row["base_command_count"],int)
            motion.append(row)
        final = snapshot(end_tick, accepted.get(end_tick))
    assert not effects
    path = output/f"{name}-MOTION.jsonl"
    with path.open("x") as stream:
        for row in motion:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    phases = [stage_summary(p,queries,motion,query_snapshots,end_tick,terminal["unsafe"]) for p in PHASES]
    return dict(case=name, task=spec["task_instruction_id"], reset=spec["mobile_condition"]["reset"],
        source_result_sha256=expected, source_spec_sha256=digest(case/"EXECUTION_SPEC.json"),
        source_capture_sha256=capture_ref["sha256"], source_query_sha256=capture["labels"]["sha256"],
        source_files={name:digest(raw/name) for name in ("MOBILE_SAMPLES.private.jsonl","COMMANDS.private.jsonl","state.bin.journal","control.jsonl")},
        source_model_sha256=digest(model_path), handoff_tick=handoff, terminal_tick=end_tick,
        original_teacher_queries=query_count, original_teacher_full_atoms=atom_count,
        first_teacher_sequence=sequence[0],last_teacher_sequence=sequence[-1],
        last_full_teacher_tick=motion[-1]["tick"],partial_terminal_ticks=end_tick-motion[-1]["tick"],
        teacher_assisted_success=assisted,student_autonomous_success=False,
        unsafe=terminal["unsafe"],STOP_observed=trace["STOP_observed"],
        post_STOP_integrations=trace["integrations_after_first_STOP"],
        phase_queries=dict(Counter(q["phase"] for q in queries)),phase_motion=phases,
        command_phase_counts=dict(command_phases),
        controller_selected_reference_directly_observed=False,
        controller_selected_reference_status_values=sorted({r["controller_selected_reference_status"] for r in motion}),
        arm_and_base_request_vectors="MISSING_COUNTS_ONLY_NOT_VECTORS",
        recorded_PD_arrays_available=any(all(k in r["control"] for k in ("q_target","kp","kd")) for r in motion),
        PD_axis_mapping_to_arm_and_leg="MISSING_NOT_INFERRED",
        foot_geom_names=[model.geom(i).name for i in foot],
        foot_identification="Original named FL/FR/RL/RR sphere geoms, not unnamed calf meshes",
        wrist_geom_indices=wrist, visual_or_noncolliding_wrist_geom_indices=sorted(set(wrist_all)-set(wrist)),
        motion_archive=dict(path=str(path),sha256=digest(path),rows=len(motion)),
        final_observed_state=final,
        comparisons_are_stage_aligned_different_resets_not_causal_matched_trials=True)


def run(work):
    output = Path(mkdtemp(prefix="v71-wholebody-stage-archive.",dir=work))
    cases = [analyze(work,case,output) for case in CASES]
    value = dict(status="THREE_CLOSED_D1_STAGE_ARCHIVES_READ_AND_STATICALLY_COMPARED",
        code_sha256=digest(__file__),cases=cases,attempts=3,teacher_assisted_successes=2,
        student_autonomous_successes=0,blue_failure_preserved=True,
        observed_stages=PHASES,not_reached_stages_are_missing_not_failures=True,
        scope="Observed archived dynamics plus static geometry; no controlled base/arm intervention or direct selected-policy trace",
        new_model_forwards=0,new_optimizer_updates=0,new_native_integrations=0,new_attempts=0)
    path = output/"ACTUAL.json"
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    print(path,digest(path),flush=True)


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"control.jsonl"
        path.write_text("\n".join(json.dumps(dict(sim_time_s=t,q_target=[t])) for t in (0.,.05,.1,.15))+"\n")
        result=causal_controls(path,[0,24,25,26,50,75,100])
        assert [result[t]["sim_time_s"] for t in (0,24,25,26,50,75,100)] == [0.,0.,.05,.05,.1,.15,.15]
        assert abs(control_record(result[26],26)["age_s"]-.002)<1e-12
        path.write_text(json.dumps(dict(sim_time_s=.1))+"\n"+json.dumps(dict(sim_time_s=.05))+"\n")
        try:causal_controls(path,[100])
        except ValueError:pass
        else:raise AssertionError("Backwards control clock accepted")
    qs=[dict(native_step=100,phase="PREGRASP"),dict(native_step=350,phase="DESCEND")]
    assert task_phase(qs,100)==task_phase(qs,349)=="PREGRASP" and task_phase(qs,350)=="DESCEND"
    try:task_phase(qs,99)
    except ValueError:pass
    else:raise AssertionError("Student atom assigned to Teacher")
    assert percentiles([0,1,2,3,4]) == dict(min=0.,p50=2.,p95=3.8,max=4.)
    print("SYNTHETIC_CLOCK_AND_STAGE_JOIN_TESTS_PASS_NOT_NATIVE_QUALIFICATION")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        run(Path(sys.argv[1]))
