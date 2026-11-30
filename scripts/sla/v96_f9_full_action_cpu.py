"""F9-M CPU prototype and same-observation Teacher support; no training grant."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.pi0292.eval_contract import matrix10

# Candidate residual amplitudes for CPU feasibility only, never physical gates.
POSITION_BOUND_M = .020
ROTATION_BOUND_RAD = np.deg2rad(5.)
JAW_BOUND_M = .010


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p): return dict(path=str(p), sha256=sha(p))


def vector_decode(z, bound):
    norm = float(np.linalg.norm(z))
    return np.zeros(3) if norm == 0 else bound*np.tanh(norm)*z/norm


def vector_inverse(value, bound):
    norm = float(np.linalg.norm(value))
    if norm >= bound:
        raise ValueError('OUTSIDE_FINITE_RADIAL_TANH_RESIDUAL_SUPPORT')
    return np.zeros(3) if norm == 0 else np.arctanh(norm/bound)*value/norm


def decode(base, logits):
    base = np.asarray(base, np.float64); logits = np.asarray(logits, np.float64)
    assert base.shape == (40, 10) and logits.shape == (40, 7)
    assert np.isfinite(base).all() and np.isfinite(logits).all()
    output = base.copy()
    for k, (b, z) in enumerate(zip(base, logits, strict=True)):
        if not np.any(z):
            continue  # Exact raw zero-output identity, including an illegal base.
        T = matrix10(b)
        output[k, :3] += T[:3, :3] @ vector_decode(z[:3], POSITION_BOUND_M)
        R = T[:3, :3] @ Rotation.from_rotvec(vector_decode(z[3:6], ROTATION_BOUND_RAD)).as_matrix()
        # Repository EEF10 uses the first two ROWS, not rotation columns.
        output[k, 3:9] = R[:2, :3].reshape(6)
        output[k, 9] = b[9]+JAW_BOUND_M*np.tanh(z[6])/.040
    # No stroke/speed/IK/contact clipping. Original whole-chain gate still required.
    return output


def inverse(base, teacher, mask):
    base = np.asarray(base, np.float64); teacher = np.asarray(teacher, np.float64)
    mask = np.asarray(mask, bool)
    assert base.shape == teacher.shape == (40, 10) and mask.shape == (40,)
    assert not np.any(mask[1:] & ~mask[:-1])
    z = np.zeros((40, 7), np.float64); supported = np.zeros(40, bool)
    reasons = Counter(); errors = []; amplitudes = []
    for k in np.flatnonzero(mask):
        a = matrix10(base[k]); b = matrix10(teacher[k])
        dp = a[:3, :3].T @ (b[:3, 3]-a[:3, 3])
        dr = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
        dw = .040*(teacher[k, 9]-base[k, 9])
        amplitudes.append([float(np.linalg.norm(dp)), float(np.linalg.norm(dr)), abs(float(dw))])
        violations = [name for name, value, bound in [('POSITION', np.linalg.norm(dp), POSITION_BOUND_M),
                       ('ROTATION', np.linalg.norm(dr), ROTATION_BOUND_RAD), ('JAW', abs(dw), JAW_BOUND_M)] if value >= bound]
        if violations:
            reasons.update(violations); continue
        z[k, :3] = vector_inverse(dp, POSITION_BOUND_M)
        z[k, 3:6] = vector_inverse(dr, ROTATION_BOUND_RAD)
        z[k, 6] = np.arctanh(dw/JAW_BOUND_M)
        supported[k] = True
    replay = decode(base, z)
    for k in np.flatnonzero(supported):
        a = matrix10(replay[k]); b = matrix10(teacher[k])
        errors.append([float(np.linalg.norm(a[:3, 3]-b[:3, 3])),
                       float(Rotation.from_matrix(a[:3, :3].T@b[:3, :3]).magnitude()),
                       abs(float(.040*(replay[k, 9]-teacher[k, 9])))])
    max_error = np.max(errors, axis=0) if errors else np.zeros(3)
    assert np.all(max_error < [1e-10, 1e-10, 1e-12])
    return dict(logits=z, supported=supported, candidate_bound_violations=dict(reasons),
                maximum_inverse_error_m_rad_m=max_error.tolist(), amplitudes_m_rad_m=amplitudes,
                finite_inverse_not_original_native_gate_qualification=True)


def fixtures():
    base = np.zeros((40, 10)); base[:, 3] = base[:, 7] = 1.; base[:, 9] = 1.
    assert np.array_equal(decode(base, np.zeros((40, 7))), base)
    illegal = base.copy(); illegal[:, 9] = 2.
    assert np.array_equal(decode(illegal, np.zeros((40, 7))), illegal)
    z = np.zeros((40, 7)); z[:, :3] = [.1, -.2, .3]; z[:, 3:6] = [.2, .1, -.1]; z[:, 6] = -.5
    target = decode(base, z); result = inverse(base, target, np.ones(40, bool))
    assert result['supported'].all() and np.allclose(result['logits'], z, rtol=0, atol=1e-12)
    tilted = base.copy(); R = Rotation.from_rotvec([.3, -.2, .4]).as_matrix()
    tilted[:, 3:9] = R[:2].reshape(6)
    changed = decode(tilted, z)
    expected = R @ Rotation.from_rotvec(vector_decode(z[0, 3:6], ROTATION_BOUND_RAD)).as_matrix()
    assert np.allclose(matrix10(changed[0])[:3, :3], expected, rtol=0, atol=1e-12)
    assert inverse(tilted, changed, np.ones(40, bool))['supported'].all()
    huge = np.ones((40, 7))*1e6; q = decode(base, huge)
    assert np.max(np.linalg.norm(q[:, :3]-base[:, :3], axis=1)) <= POSITION_BOUND_M+1e-15
    # Out-of-stroke proposals remain visible to the unchanged downstream gate.
    assert np.any(q[:, 9] > 1.)
    unsupported = target.copy(); unsupported[10:] = np.nan
    mask = np.arange(40) < 10
    assert inverse(base, unsupported, mask)['supported'].sum() == 10
    return dict(zero_bit_identity=True, illegal_base_not_silently_repaired=True,
                local_SO3_composition_and_inverse=True, bounded_residual_norm=True,
                unsupported_NaN_labels_not_read=True, no_post_gate_clip_or_target_projection=True)


def run(root):
    from go2arx5_vla.sla_adapter.gripper_v2 import GripLogitCodec
    from go2arx5_vla.sla_adapter.codec_v1 import pad32
    fixture_result = fixtures()
    out = root/'V96/F9_CPU_03'; assert not out.exists(); out.mkdir(mode=0o700)
    cache = root/'F6/CACHE_02'; proof = read(cache/'ACTUAL.json')
    assert sha(cache/'CACHE.npz') == proof['cache_SHA256'] and sha(cache/'ROWS.json') == proof['row_manifest_SHA256']
    contexts = read(cache/'ROWS.json'); actors = read(root/'F6/PACKETS_02/ACTORS.json')['rows']
    with np.load(cache/'CACHE.npz') as f:
        base = f['base'].copy(); width = f['teacher'].copy(); valid = f['mask'].copy()
    package = root.parent/'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    numeric = np.load(package/'NUMERIC.npz', allow_pickle=False)
    episodes = {e['episode']: e for e in read(package/'MANIFEST.json')['selected']}
    labels = {}; reports = []; targets = []; inverse_z = []; masks = []; worst_mapping = np.zeros(3)
    for i, (context, actor) in enumerate(zip(contexts, actors, strict=True)):
        assert context['actor_id'] == actor['id'] and sha(cache/context['file']) == context['SHA256']
        ep = episodes[context['episode']]
        if context['episode'] not in labels:
            result_path = Path(ep['case'])/'RESULT.private.json'; assert sha(result_path) == ep['result_sha256']
            cap = read(result_path)['detail']['capture']; cap_path = Path(cap['path']); assert sha(cap_path) == cap['sha256']
            label = read(cap_path)['labels']; label_path = Path(label['path']); assert sha(label_path) == label['sha256']
            spec = read(Path(ep['case'])/'EXECUTION_SPEC.json')
            samples = {x['native_end_step']: x for x in map(json.loads,
                (Path(ep['case'])/'native-01/MOBILE_SAMPLES.private.jsonl').read_text().splitlines())}
            boundaries = {x['native_step']: x for x in map(json.loads,
                (Path(ep['case'])/'native-01/COMMANDS.private.jsonl').read_text().splitlines())
                if x.get('phase') == 'mobile-accepted-boundary-050'}
            labels[context['episode']] = (read(label_path), label_path, np.asarray(spec['policy_from_world']), samples, boundaries)
        queries, label_path, frame, samples, boundaries = labels[context['episode']]
        assert sha(label_path) == context['original_label_SHA256']
        q = queries[context['anchor']]; packet_path = root/'F6/PACKETS_02'/actor['file']
        assert sha(packet_path) == actor['SHA256']
        with np.load(packet_path, allow_pickle=False) as f:
            state = f['state_eef10'].copy(); transform = f['T_policy_from_mount'].copy()
        assert np.array_equal(state, np.asarray(q['state_eef10']))
        assert np.array_equal(transform, np.asarray(q['episode_fixed_T_policy_from_mount']))
        assert not q['object_phase_memory_in_student_inputs']
        row = context['local_row']; mask = valid[i]
        assert np.array_equal(mask, numeric['support'][row])
        # Reuse the already-verified physical label codec; no new trajectory replan.
        teacher = GripLogitCodec(transform).decode(state, pad32(numeric['actions7'][row]))
        mapping_errors = []
        # R4 labels encode interval START commands after the original reference
        # transport, not geometric Teacher intent or interval END receiver poses.
        # Reuse v7_physical_label_replay's verified ordering and clock semantics.
        actual = np.asarray(q['actual_state']['tcp'])
        reference = np.eye(4); reference[:3, 3] = q['recent_reference']['accepted_pose7'][:3]
        reference[:3, :3] = Rotation.from_quat(q['recent_reference']['accepted_pose7'][3:7]).as_matrix()
        for k in np.flatnonzero(mask):
            tick = q['native_step']+25*(int(k)+1)
            sample, boundary = samples[tick], boundaries[tick]
            assert sample['native_start_step'] == tick-25 and sample['ticks'] == 25 and sample['safety_valid']
            assert boundary['exact_receiver_knot'] and boundary['accepted_wire_sha256'] == sample['installed_reference_sha256']
            intended = np.linalg.inv(frame)@matrix10(teacher[k])
            intended[:3, 3] += reference[:3, 3]-actual[:3, 3]
            intended[:3, :3] = reference[:3, :3]@actual[:3, :3].T@intended[:3, :3]
            consumed = matrix10(sample['installed_EEF10'])
            mapping_errors.append([np.linalg.norm(consumed[:3, 3]-intended[:3, 3]),
                                   Rotation.from_matrix(consumed[:3, :3].T@intended[:3, :3]).magnitude(),
                                   abs(.002+.040*teacher[k, 9]-.044*sample['installed_EEF10'][9])])
        error = np.max(mapping_errors, axis=0); worst_mapping = np.maximum(worst_mapping, error)
        mapping = bool(np.all(error <= [1e-6, np.deg2rad(.001), 1e-5]))
        result = inverse(base[i], teacher, mask)
        # CPU finite representation does not admit Actor labels or establish new bounds.
        reports.append(dict(actor_id=actor['id'], episode=context['episode'], local_row=row,
                            original_head_train=context['head_train'], original_split_not_changed=True,
                            original_supported_points=int(mask.sum()), residual_representable_points=int(result['supported'].sum()),
                            P10_representable_points=int(result['supported'][:10].sum()),
                            candidate_bound_violations=result['candidate_bound_violations'],
                            original_teacher_mapping_max_error_m_rad_m=error.tolist(), original_mapping_verified=mapping,
                            label_clock='ACTUAL_INTERVAL_START_NOT_RECEIVER_END_OR_NOMINAL_INTENT',
                            maximum_inverse_error_m_rad_m=result['maximum_inverse_error_m_rad_m'],
                            packet=ref(packet_path), original_label=ref(label_path), cached_base_file=ref(cache/context['file']),
                            no_student_visited_correction_or_natural_return_claim=True,
                            Actor_training_admitted=False))
        targets.append(teacher); inverse_z.append(result['logits']); masks.append(result['supported'])
    assert len(reports) == 360
    with (out/'CANDIDATE_LABELS.npz').open('xb') as f:
        np.savez_compressed(f, teacher_policy_H40=np.stack(targets), inverse_logits=np.stack(inverse_z),
                            candidate_representable=np.stack(masks), original_support=valid)
    (out/'ROWS.json').write_text(json.dumps(reports, indent=2)+'\n')
    summary = {}
    for name, use in [('ORIGINAL_TRAIN282', True), ('ORIGINAL_OTHER78', False)]:
        rows = [x for x in reports if x['original_head_train'] == use]
        summary[name] = dict(rows=len(rows), episodes=len({x['episode'] for x in rows}),
                            original_supported_points=sum(x['original_supported_points'] for x in rows),
                            residual_representable_points=sum(x['residual_representable_points'] for x in rows),
                            all_P10_representable_rows=sum(x['P10_representable_points'] == 10 for x in rows),
                            bound_violation_points={k:sum(x['candidate_bound_violations'].get(k,0) for x in rows) for k in ['POSITION','ROTATION','JAW']})
    actual = dict(schema='V96_F9_CPU_FULL_ACTION_CANDIDATE_ONLY', source=ref(Path(__file__)), fixtures=fixture_result,
                  rows=ref(out/'ROWS.json'), candidate_labels=ref(out/'CANDIDATE_LABELS.npz'),
                  cached_frozen_features_and_base=ref(cache/'ACTUAL.json'),
                  candidate_residual_amplitudes=dict(position_m=POSITION_BOUND_M, rotation_rad=float(ROTATION_BOUND_RAD), jaw_m=JAW_BOUND_M),
                  candidate_amplitudes_not_physical_gate_or_execution_authority=True,
                  original_teacher_mapping_verified_rows=sum(x['original_mapping_verified'] for x in reports),
                  original_teacher_mapping_worst_m_rad_m=worst_mapping.tolist(), groups=summary,
                  prior_CPU02_nominal_intent_comparison_retained_but_not_actual_consumption_test=True,
                  same_state_full_action_labels_available=True, new_student_visited_Teacher_corrections=0,
                  cached_2336_features_reusable_without_new_forward=True,
                  actual_base_pose_in_F6_actor_packets=False,
                  actual_base_pose_deployment_seam_requires_separate_nonprivileged_reader=True,
                  rotation_composition='R_out=R_base@Exp(local_bounded_rotvec)',
                  matched_future_roles=['FROZEN_CONTROL','ZERO_RESIDUAL','FULL_ACTION_BC','JAW_ONLY_SAME_DATA'],
                  matched_future_roles_not_formally_allocated=True,
                  unchanged_original_full_H40_P10_L1_G40_and_physical_protection_still_required=True,
                  F9_formal_authority=False, F9_native_authority=False,
                  model_calls=0, optimizer_updates=0, physics_ticks=0)
    (out/'ACTUAL.json').write_text(json.dumps(actual, indent=2)+'\n')
    print(json.dumps(dict(mapping_rows=actual['original_teacher_mapping_verified_rows'],
                         mapping_error=worst_mapping.tolist(), groups=summary, fixtures=actual['fixtures'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(p.parse_args().root)
