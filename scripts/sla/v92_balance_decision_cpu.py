"""Verify candidate path adapter against old completed decisions, never new model output."""
import argparse, json, shutil
from pathlib import Path
from v91_runtime_audit import sha, write
from v92_balance_decision import run as decide


def run(root):
    fixture = root / 'F5_BALANCE_DECISION_CPU_01'; fixture.mkdir(mode=0o700)
    write(fixture / 'FIXTURE_NOT_BALANCE_MODEL.json', dict(existing_F5_lambda1_results_only=True, model_calls=0))
    source_hashes = {}
    for step in [100, 250]:
        for panel in ['FIXED', 'EXTRA']:
            for role in ['F5', 'CONTROL']:
                original = root / f'F5_{role}_{panel}_STEP{step:04d}_01/ACTUAL.json'
                target = fixture / f'F5_{"BALANCE" if role == "F5" else role}_{panel}_STEP{step:04d}_01/ACTUAL.json'
                target.parent.mkdir(mode=0o700); shutil.copyfile(original, target)
                assert sha(original) == sha(target); source_hashes[str(original.relative_to(root))] = sha(original)
        for panel in ['FIXED', 'EXTRA']:
            original = root / f'F5_R4_{panel}_STEP0250_01/ACTUAL.json'
            target = fixture / f'F5_R4_{panel}_STEP0250_01/ACTUAL.json'
            if not target.exists(): target.parent.mkdir(mode=0o700); shutil.copyfile(original, target)
        shutil.copyfile(root / 'F5_PROGRESS_NONINFERIORITY_REGISTRY_ACTUAL.json', fixture / 'F5_PROGRESS_NONINFERIORITY_REGISTRY_ACTUAL.json')
        decide(fixture, step)
        new = json.loads((fixture / f'F5_BALANCE_STEP{step:04d}_DECISION_ACTUAL.json').read_bytes())
        old = json.loads((root / f'F5_MATCHED_STEP{step:04d}_DECISION_ACTUAL.json').read_bytes())
        expected = dict(old['necessary_tests'])
        expected['original_Control250_absolute_MAE'] = expected.pop('native_promotion_original_Control250_absolute_MAE')
        assert new['necessary_tests'] == expected and new['all_necessary_pass'] == old['all_necessary_pass']
    write(root / 'F5_BALANCE_DECISION_CPU_ACTUAL.json', dict(
        status='BALANCE_NEW_PATH_ADAPTER_MATCHES_ALL8_OLD_GATES_AT100_AND250_CPU_FIXTURE_PASS',
        old_actual_F5_values_used_only_as_private_fixture=True,
        no_new_balance_model_result_or_promotion=True, checked_gate_comparisons=16,
        original_source_receipts_SHA256=source_hashes, source_SHA256=sha(Path(__file__)),
        decision_source_SHA256=sha(Path(__import__('v92_balance_decision').__file__)),
        model_calls=0, optimizer_updates=0, physics_ticks=0))
    print('BALANCE_DECISION_ADAPTER16_GATES_CPU_PASS_NOT_NEW_MODEL_RESULT', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(**vars(p.parse_args()))
