"""Prepare a fresh, data-only C2 bank with unchanged C1 Treatment as Control.

The two resampled slots keep their original episode, phase, task, scene and full
H40 support. Quotas are checked with a small exact flow problem before any bank
is written. This is CPU input preparation, not model or training qualification.
"""

from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import random
import sys


PHASES = ("PREGRASP", "DESCEND", "CLOSE", "LIFT")
TIERS = ("HANDOFF", "EARLY_0_2S_EXCLUSIVE", "LATER_EARLY_PATH")
QUOTAS = ((13, 37, 200), (12, 38, 200))
DATA_SEED = 529112902
C1_RECEIPT_SHA = "b0e286e212c2e5cfc2b9b65d9b4bea7fad210510c4999d502fbe89f07c43e67d"
C1_BANK_SHA = "14ffa20aecb55753fc3b8c315699595f2ceeb1e931d9e01027c529ec26251a11"
C1_PRIOR_SHA = "e8937bd193216db09290ff12b9ff53f6cdd29137d456826d116e03ad94aad37a"


class QuotaInfeasible(ValueError):
    """The registered quotas cannot be placed without changing phase support."""

    def __init__(self, report):
        self.report = report
        super().__init__(json.dumps(report, sort_keys=True))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(path, expected):
    path = Path(path)
    if sha(path) != expected:
        raise ValueError(f"Immutable input changed: {path}")
    return path


def read(path, expected=None):
    return json.loads((pinned(path, expected) if expected else Path(path)).read_text())


def cold_member(root, row):
    path = root / row["file"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Cold member escapes its immutable root")
    return pinned(path, row["sha256"])


def tier_for_seconds(seconds):
    if seconds < 0:
        raise ValueError("A correction cannot precede its real handoff")
    return TIERS[0] if seconds == 0 else TIERS[1] if seconds <= 2 else TIERS[2]


def allocate_tiers(slot_phases, candidate_pools, quotas):
    """Exact 3-tier x phase capacity allocation; no silent phase relaxation."""
    counts = Counter(slot_phases)
    if not set(counts).issubset(PHASES) or len(quotas) != 3 or any(q < 0 for q in quotas):
        raise ValueError("Unexpected early phase or tier quota")
    if sum(quotas) != len(slot_phases):
        raise ValueError("Tier quotas must account for every original logical slot")
    source, sink = ("source",), ("sink",)
    graph, residual = {}, {}

    def edge(a, b, capacity):
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
        residual[a, b] = capacity
        residual[b, a] = 0

    for tier, quota in zip(TIERS, quotas, strict=True):
        edge(source, ("tier", tier), quota)
        for phase in PHASES:
            if candidate_pools.get((tier, phase)):
                edge(("tier", tier), ("phase", phase), counts[phase])
    for phase in PHASES:
        edge(("phase", phase), sink, counts[phase])
    total = 0
    while True:
        parent, queue = {source: None}, deque([source])
        while queue and sink not in parent:
            node = queue.popleft()
            for neighbour in graph[node]:
                if neighbour not in parent and residual[node, neighbour] > 0:
                    parent[neighbour] = node
                    queue.append(neighbour)
        if sink not in parent:
            break
        capacity, node = len(slot_phases), sink
        while parent[node] is not None:
            capacity = min(capacity, residual[parent[node], node])
            node = parent[node]
        node = sink
        while parent[node] is not None:
            earlier = parent[node]
            residual[earlier, node] -= capacity
            residual[node, earlier] += capacity
            node = earlier
        total += capacity
    details = dict(required=len(slot_phases), placed=total,
        original_phase_slots={p: counts[p] for p in PHASES},
        requested_tiers=dict(zip(TIERS, quotas, strict=True)),
        unmet_tiers={tier: residual[source, ("tier", tier)] for tier in TIERS},
        candidate_unique_rows={tier: {p: len(set(candidate_pools.get((tier, p), ()))) for p in PHASES}
                               for tier in TIERS})
    if total != len(slot_phases):
        raise QuotaInfeasible(details)
    flow = {(tier, phase): residual.get((("phase", phase), ("tier", tier)), 0)
            for tier in TIERS for phase in PHASES}
    return flow, details


def resample_slots(slot_phases, candidate_pools, quotas, seed):
    flow, details = allocate_tiers(slot_phases, candidate_pools, quotas)
    rng = random.Random(seed)
    selected, assigned = [None] * len(slot_phases), [None] * len(slot_phases)
    for phase in PHASES:
        positions = [i for i, value in enumerate(slot_phases) if value == phase]
        rng.shuffle(positions)
        cursor = 0
        for tier in TIERS:
            n = flow[tier, phase]
            pool = sorted(set(candidate_pools.get((tier, phase), ())))
            for pos in positions[cursor:cursor+n]:
                selected[pos] = rng.choice(pool)
                assigned[pos] = tier
            cursor += n
        assert cursor == len(positions)
    assert all(v is not None for v in selected)
    assert Counter(assigned) == Counter(dict(zip(TIERS, quotas, strict=True)))
    return selected, assigned, details


def run(work, output):
    import numpy as np

    if output.exists():
        raise ValueError("Keep prior C2 versions immutable; choose a fresh output")
    c1_root = work / "V7-C1-PAIRED-INPUTS-01"
    c1 = read(c1_root / "ACTUAL.json", C1_RECEIPT_SHA)
    if c1["bank_sha256"] != C1_BANK_SHA or c1["context_sha256"] != C1_PRIOR_SHA:
        raise ValueError("C2 must retain the original registered C1 input identity")
    with np.load(pinned(c1_root / "BANK.npz", C1_BANK_SHA), allow_pickle=False) as f:
        original = {key: f[key].copy() for key in f.files}
    with np.load(pinned(c1_root / "PREVIOUS_COMMAND.npz", C1_PRIOR_SHA), allow_pickle=False) as f:
        ticks, full = f["query_tick"].copy(), f["full_h40"].copy()
    assert original["treatment_target"].shape == original["control_target"].shape == (250, 96)
    assert np.array_equal(original["treatment_target"][:, :94], original["control_target"][:, :94])
    assert (original["auxiliary_slots"] == [0, 1, 48, 49]).all()
    early = c1["episodes"][-2:]
    assert len({e["id"] for e in early}) == len({e["reset"] for e in early}) == 2
    assert [(e["offset"], e["windows"]) for e in early] == [(8031, 100), (8131, 114)]
    assert len(ticks) == len(full) == c1["context_current_window_count"] == 8245
    selected = original["treatment_target"].copy()
    changes, episodes, infeasible = [], [], []
    metadata = {}
    for number, episode in enumerate(early):
        root = Path(episode["source"])
        manifest = read(root / "MANIFEST.json", episode["manifest_sha256"])
        reader = read(root / "READER-ACTUAL.json", episode["reader_sha256"])
        entry, = manifest["episodes"]
        assert entry["id"] == episode["id"] and entry["reset"] == episode["reset"]
        assert entry["split"] == "TRAIN_RECOVERY" and reader["manifest_sha256"] == episode["manifest_sha256"]
        assert entry["native_result_sha256"] == episode["native_result_sha256"]
        with np.load(cold_member(root, entry["labels"]), allow_pickle=False) as f:
            phase, valid, native = f["phase"].copy(), f["valid"].copy(), f["native_step"].copy()
        first, n = episode["offset"], episode["windows"]
        assert len(phase) == len(native) == n and valid.shape == (n, 40)
        assert np.array_equal(ticks[first:first+n], native)
        assert np.array_equal(full[first:first+n], valid.all(axis=1))
        assert np.array_equal(np.diff(native), np.full(n-1, 250))
        pools = {}
        for anchor in range(n):
            row = first+anchor
            elapsed = .002 * int(native[anchor]-native[0])
            tier = tier_for_seconds(elapsed)
            metadata[row] = dict(episode=entry["id"], reset=entry["reset"], phase=str(phase[anchor]),
                scene=entry["scene_sha256"], task=entry["task"], full=bool(valid[anchor].all()),
                seconds_since_handoff=elapsed, tier=tier)
            if valid[anchor].all() and phase[anchor] in PHASES:
                pools.setdefault((tier, str(phase[anchor])), []).append(row)
        slot_phases = []
        for step in range(250):
            old = int(original["treatment_target"][step, 94+number])
            assert first <= old < first+n
            value = metadata[old]
            assert value["full"] and value["phase"] == c1["contrast"][step]["phase"][number]
            assert old == c1["contrast"][step]["treatment"][number]
            slot_phases.append(value["phase"])
        try:
            rows, tiers, capacity = resample_slots(slot_phases, pools, QUOTAS[number], DATA_SEED+number)
        except QuotaInfeasible as exc:
            infeasible.append(dict(episode=entry["id"], reset=entry["reset"], details=exc.report))
            continue
        for step, (row, tier) in enumerate(zip(rows, tiers, strict=True)):
            old = int(original["treatment_target"][step, 94+number])
            a, b = metadata[old], metadata[row]
            assert all(a[k] == b[k] for k in ("episode", "reset", "phase", "scene", "task", "full"))
            assert b["full"] and b["tier"] == tier and row not in selected[step, :94]
            selected[step, 94+number] = row
            changes.append(dict(step=step+1, logical_slot=94+number, before=old, after=row,
                                phase=b["phase"], tier=tier, seconds_since_handoff=b["seconds_since_handoff"]))
        counts = Counter(rows)
        episodes.append(dict(episode=entry["id"], reset=entry["reset"], planned_visits=len(rows),
            tier_visits=dict(Counter(tiers)), unique_selected_windows=len(counts),
            maximum_single_window_repeats=max(counts.values()), capacity=capacity))
    output.mkdir(mode=0o700)
    receipt = dict(schema="V71_C2_TIME_STRATIFIED_MATCHED_BANK_CPU_V1", code_sha256=sha(Path(__file__)),
        source_c1_receipt_sha256=C1_RECEIPT_SHA, source_c1_bank_sha256=C1_BANK_SHA,
        source_c1_previous_command_sha256=C1_PRIOR_SHA, reader_order_sha256=c1["reader_order_sha256"],
        seed=DATA_SEED, sampling_algorithm="PYTHON_RANDOM_MT19937_WITH_FIXED_PHASE_MAXFLOW_ALLOCATION_V1",
        C2_control="UNCHANGED_C1_TREATMENT", original_C1_ordinary_teacher_control_not_repurposed=True,
        intended_total_tier_visits=dict(zip(TIERS, (25, 75, 400), strict=True)),
        intended_per_reset_tier_visits=[dict(zip(TIERS, q, strict=True)) for q in QUOTAS],
        episodes=episodes, infeasible=infeasible, original_c1_bank_modified=False,
        actual_training_visits=0, model_forwards=0, physics_integrations=0, optimizer_updates=0,
        combined_RGB_training_reader_or_GPU_qualified=False, formal_control_reuse_admitted=False)
    if infeasible:
        receipt.update(status="CPU_C2_QUOTA_INFEASIBLE_NO_BANK_CREATED", bank_created=False,
                       decision="Do not change phase or quotas silently; reseal any revised design before training")
    else:
        assert np.array_equal(selected[:, :94], original["treatment_target"][:, :94])
        assert all(len(np.unique(row)) == 96 for row in selected)
        assert Counter(c["tier"] for c in changes) == Counter(dict(zip(TIERS, (25, 75, 400), strict=True)))
        bank = output / "BANK.npz"
        with bank.open("xb") as stream:
            np.savez_compressed(stream, control_target=original["treatment_target"], treatment_target=selected,
                robodojo=original["robodojo"], libero=original["libero"],
                auxiliary_slots=original["auxiliary_slots"], rates=original["rates"])
        with np.load(bank, allow_pickle=False) as f:
            assert np.array_equal(f["control_target"], original["treatment_target"])
            assert np.array_equal(f["treatment_target"][:, :94], original["treatment_target"][:, :94])
            for key in ("robodojo", "libero", "auxiliary_slots", "rates"):
                assert np.array_equal(f[key], original[key])
            for arm in ("control_target", "treatment_target"):
                slots = original["auxiliary_slots"]
                assert np.array_equal(np.take_along_axis(f[arm], slots, axis=1),
                                      np.take_along_axis(original["treatment_target"], slots, axis=1))
        receipt.update(status="CPU_C2_25_75_400_EXACT_PHASE_MATCHED_BANK_PREPARED_NOT_TRAINING_ADMITTED",
            bank_created=True, bank_sha256=sha(bank), changes=changes,
            common94_exact=True, control_exact_C1_treatment=True, sources_rates_aux_exact=True,
            phase_scene_task_full_h40_preserved=True, logical_FM_noise_tau_aux_slots_unchanged=True,
            actual_CUDA_random_array_parity_qualified=False,
            planned_total_tier_visits=dict(Counter(c["tier"] for c in changes)))
    assert sha(c1_root / "BANK.npz") == C1_BANK_SHA
    assert sha(c1_root / "ACTUAL.json") == C1_RECEIPT_SHA
    assert sha(c1_root / "PREVIOUS_COMMAND.npz") == C1_PRIOR_SHA
    receipt["original_C1_inputs_rehashed_unchanged"] = True
    path = output / "ACTUAL.json"
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, sha(path), flush=True)
    return 2 if infeasible else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: v71_c2_matched_sampling.py WORK_ROOT FRESH_OUTPUT")
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
