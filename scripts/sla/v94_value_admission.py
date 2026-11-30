"""CPU-only value data/scene admission and preregistered forward/update arithmetic."""
from collections import Counter


def admit(episodes, roster):
    """No optimizer construction: a known closed natural diagnostic provenance is required."""
    cards = {x['id']: x for x in roster['cards']}
    seen = set()
    admitted, excluded = [], []
    for e in episodes:
        if e['id'] in seen:
            raise ValueError('DUPLICATED_EXPERIENCE_EPISODE')
        seen.add(e['id'])
        if e['id'] not in cards:
            raise ValueError('UNREGISTERED_EXPERIENCE_EPISODE')
        c = cards[e['id']]
        scene = roster['scenes'][c['scene_index']]['scene']['sha256']
        if e['scene_SHA256'] != scene or e['critic_role'] != c['critic_role']:
            raise ValueError('SCENE_OR_HOLDOUT_ROLE_CHANGED')
        valid = (e['closed'] and e['behavior'] == 'R4_200_DIAGNOSTIC' and e['natural']
                 and not e['Teacher_takeover'] and e['split'] == 'TRAIN'
                 and e['outcome'] in ['SUCCESS', 'FAILURE'] and e['terminal_and_consumption_verified'])
        if not valid:
            excluded.append(dict(id=e['id'], reason='NOT_A_VERIFIED_NATURAL_KNOWN_TRAIN_TERMINAL'))
            continue
        admitted.append(e)
    counts = {role: Counter(e['outcome'] for e in admitted if e['critic_role'] == role) for role in ['TRAIN', 'HELDOUT']}
    train_scenes = {roster['scenes'][c['scene_index']]['scene']['sha256'] for c in cards.values() if c['critic_role'] == 'TRAIN'}
    heldout_scenes = {roster['scenes'][c['scene_index']]['scene']['sha256'] for c in cards.values() if c['critic_role'] == 'HELDOUT'}
    if train_scenes & heldout_scenes:
        raise ValueError('CRITIC_SCENE_LEAKAGE')
    classes = (counts['TRAIN']['SUCCESS'] >= 6 and counts['TRAIN']['FAILURE'] >= 6
               and counts['HELDOUT']['SUCCESS'] >= 2 and counts['HELDOUT']['FAILURE'] >= 2)
    fold_support = {}
    for excluded_scene in sorted(train_scenes):
        outcomes = {e['outcome'] for e in admitted if e['critic_role'] == 'TRAIN' and e['scene_SHA256'] != excluded_scene}
        fold_support[excluded_scene] = outcomes == {'SUCCESS', 'FAILURE'}
    return dict(data_adequacy=classes, all_four_crossfit_train_sets_have_both_classes=all(fold_support.values()),
                ready=classes and all(fold_support.values()), counts={k: dict(v) for k, v in counts.items()},
                fold_support=fold_support, excluded=excluded,
                R4_behavior_not_new_SLA_autonomous=True, Teacher_or_DEV_never_reclassified=True)


def budget():
    applies = 4+4*199+200
    # Conservative state-example forward accounting, rather than batch-call accounting.
    forwards = applies*8+2*8+(24*120+24)
    assert applies == 1000 and forwards == 10920 and forwards <= 12000
    return dict(qualification_applies=4, crossfit_folds=4, applies_per_fold=199, final_fresh_applies=200,
                optimizer_applies_total=applies, batch=8, max_unique_state_predictions=2904,
                restore_diagnostic_state_forwards=16, conservative_state_forward_bound=forwards,
                role_forward_cap=12000, role_GPUh_cap=2, actual_new_applies=0, actual_new_forwards=0)


def fixtures(roster):
    empty = admit([], roster)
    assert not empty['ready'] and not empty['data_adequacy']
    simulated = []
    per_scene = Counter()
    for c in roster['cards']:
        n = per_scene[c['scene_index']]
        per_scene[c['scene_index']] += 1
        simulated.append(dict(id=c['id'], scene_SHA256=roster['scenes'][c['scene_index']]['scene']['sha256'],
                              critic_role=c['critic_role'], closed=True, behavior='R4_200_DIAGNOSTIC', natural=True,
                              Teacher_takeover=False, split='TRAIN', outcome='SUCCESS' if n % 2 else 'FAILURE',
                              terminal_and_consumption_verified=True))
    assert admit(simulated, roster)['ready']
    # Fixtures are fabricated test rows, never a record of real success/failure or training support.
    import copy
    changed = copy.deepcopy(simulated)
    for e in changed:
        if e['critic_role'] == 'HELDOUT':
            e['outcome'] = 'CENSORED'
    assert not admit(changed, roster)['ready']
    changed = copy.deepcopy(simulated)
    changed[0]['split'] = 'DEV'
    assert any(x['id'] == changed[0]['id'] for x in admit(changed, roster)['excluded'])
    changed = copy.deepcopy(simulated)
    changed[0]['scene_SHA256'] = 'wrong'
    try:
        admit(changed, roster)
    except ValueError:
        pass
    else:
        raise AssertionError('SCENE_IDENTITY_TAMPER_ACCEPTED')
    return dict(empty_actual_data_not_ready=True, synthetic_only_balanced_fixture_admits=True,
                censoring_does_not_manufacture_failure=True, DEV_excluded=True, scene_tamper_rejected=True,
                fixture_rows_never_counted_as_real_experience=True, budget=budget())
