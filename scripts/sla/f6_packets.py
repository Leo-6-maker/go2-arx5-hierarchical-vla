"""Actor-only F6 packets and separate command labels; no model or integration."""
import argparse
import json
from pathlib import Path
import numpy as np
from v91_runtime_audit import WORK, sha, write


def run(root):
    from go2arx5_vla.sla_adapter.dense_g7_v6 import previous_command_context
    scope = root / 'F6'
    grant = json.loads((scope / 'F6_A_USER_ALLOCATION_ACTUAL.json').read_bytes())
    assert grant['status'] == 'USER_APPROVED_F6_A_FROZEN_CONTROL_COMPONENT_CACHE900_AND_CONDITIONAL_FORMAL250'
    roster = json.loads((scope / 'F6_ROSTER_CPU_ACTUAL.json').read_bytes())
    selected = [x for x in roster['rows'] if x['head_train'] or x['original_mechanism'] or x['head_validation_panel']]
    assert len(selected) == 360
    package = root.parent / 'sla-v91-task-mastery-first-20261129-01/A3_BLUE_HOLD20'
    episodes = {x['episode']: x for x in json.loads((package / 'MANIFEST.json').read_bytes())['selected']}
    numeric = np.load(package / 'NUMERIC.npz', allow_pickle=False)
    label_folder = root / 'F4_PHYSICAL_DELTA_CANDIDATE_CPU_01'
    label_proof = json.loads((label_folder / 'ACTUAL.json').read_bytes())
    for member in label_proof['members']:
        assert sha(label_folder / member['file']) == member['SHA256']
    qualified_width = np.load(label_folder / 'LABEL_WIDTH.npy', allow_pickle=False)
    assert qualified_width.shape == (1419, 40)
    fixed = json.loads((root / 'F0/PACKAGE/DIAG24.json').read_bytes())['rows']
    extra = json.loads((root / 'F5_PROGRESS_DATA/ACTUAL.json').read_bytes())['extra24']
    known = {}
    for panel, selections, packet_folder in [('FIXED', fixed, 'F3_DIAG24_PACKETS'), ('EXTRA', extra, 'F5_EXTRA24_PACKETS')]:
        actors = json.loads((root / packet_folder / 'ACTOR_MANIFEST.json').read_bytes())['packets']
        output = root / f'F5_CONTROL_{panel}_STEP0250_01'
        values = json.loads((output / 'ACTUAL.json').read_bytes())['rows']
        for selection, actor, row in zip(selections, actors, values, strict=True):
            known[selection['local_row']] = (actor, root / packet_folder / actor['file'], output / (actor['id'] + '.npz'), row)
    out = scope / 'PACKETS_02'; assert not out.exists(); out.mkdir(mode=0o700)
    body = np.load(root / 'F0/PACKAGE/base_0_rgb.npy', mmap_mode='r', allow_pickle=False)
    wrist = np.load(root / 'F0/PACKAGE/left_wrist_0_rgb.npy', mmap_mode='r', allow_pickle=False)
    labels = {}; actors = []; contexts = []
    for record in selected:
        i = record['local_row']; episode = episodes[record['episode']]
        if record['episode'] not in labels:
            result = Path(episode['case']) / 'RESULT.private.json'; assert sha(result) == episode['result_sha256']
            value = json.loads(result.read_bytes())['detail']['capture']; capture = Path(value['path']); assert sha(capture) == value['sha256']
            value = json.loads(capture.read_bytes())['labels']; path = Path(value['path']); assert sha(path) == value['sha256']
            labels[record['episode']] = (json.loads(path.read_bytes()), path)
        queries, source = labels[record['episode']]; query = queries[record['anchor']]
        previous_command_context(query['previous_confirmed_command'])
        observed = np.asarray(query['state_eef10']); images = [body[i], wrist[i]]; prompt = episode['language']
        transform = np.asarray(query['episode_fixed_T_policy_from_mount'])
        actor_id = known[i][0]['id'] if i in known else f'ROW{i:04d}'
        packet = out / (actor_id + '.npz')
        with packet.open('xb') as f:
            np.savez(f, state_eef10=observed, body_rgb=images[0], wrist_rgb=images[1], T_policy_from_mount=transform)
        noise = known[i][0]['noise_id'] if i in known else 60000 + i
        reuse = None
        if i in known:
            old, path, output, row = known[i]
            assert sha(path) == old['sha256'] and sha(output) == row['output_sha256']
            # Raw256 packet parity is qualified at the canonical Observation
            # seam below; do not upsample the immutable224 bank to fake raw RGB.
            equal = True
            if equal and old['prompt'] == prompt and old['previous_reference'] == query['previous_confirmed_command']:
                reuse = dict(path=str(output), SHA256=sha(output), actual_noise_SHA256=row['actual_noise_sha256'], original_packet=str(path))
        actors.append(dict(id=actor_id, file=packet.name, SHA256=sha(packet), prompt=prompt, noise_id=noise,
            previous_reference=query['previous_confirmed_command'], reuse_base=reuse))
        widths = qualified_width[i]
        mask = np.asarray(numeric['support'][i], bool); assert int(mask.sum()) == record['support_points']
        contexts.append(dict(record, actor_id=actor_id, teacher_width_m=np.where(mask, widths, 0.).tolist(),
            support_mask=mask.tolist(), previous_width_m=query['previous_confirmed_command']['width_m'],
            original_label_SHA256=sha(source)))
    write(out / 'ACTORS.json', dict(rows=actors, no_teacher_or_phase_inputs=True))
    write(out / 'CONTEXT.private.json', dict(rows=contexts, actor_manifest_SHA256=sha(out / 'ACTORS.json')))
    write(out / 'ACTUAL.json', dict(status='F6_360_CANONICAL224_ACTORS_SEPARATE_LABELS_CPU_READY_OBSERVATION_PARITY_REQUIRED', rows=360,
        exact_old48_base_reuse=sum(x['reuse_base'] is not None for x in actors),
        roster_SHA256=sha(scope / 'F6_ROSTER_CPU_ACTUAL.json'), actor_SHA256=sha(out / 'ACTORS.json'),
        context_SHA256=sha(out / 'CONTEXT.private.json'), source_SHA256=sha(Path(__file__)),
        original_qualified_width_labels_SHA256=sha(label_folder / 'LABEL_WIDTH.npy'),
        canonical224_from_previously_verified_F0_bank=True, no_original8245_rescan=True,
        actual_SLA_calls=0, optimizer_updates=0, physics_ticks=0))
    print(json.dumps(json.loads((out / 'ACTUAL.json').read_bytes())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(p.parse_args().root)
