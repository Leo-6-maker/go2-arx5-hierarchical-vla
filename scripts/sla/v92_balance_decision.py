"""Apply the original preregistered F5 gates to the new named candidate only."""
import argparse, json
from pathlib import Path
from v91_runtime_audit import sha, write
from v92_progress_compare import load, panel_pair


def run(root, step):
    target = root / f'F5_BALANCE_STEP{step:04d}_DECISION_ACTUAL.json'; assert not target.exists()
    panels = {}; sources = {}
    for panel in ['FIXED', 'EXTRA']:
        path = root / f'F5_BALANCE_{panel}_STEP{step:04d}_01/ACTUAL.json'
        candidate = json.loads(path.read_bytes())['rows']; assert len(candidate) == 24
        control, csource = load(root, 'CONTROL', panel, step); r4, rsource = load(root, 'R4', panel, 250)
        panels[panel] = panel_pair(candidate, control, r4)
        sources[panel] = dict(candidate_SHA256=sha(path), Control=csource, R4=rsource)
    fixed, extra = panels['FIXED'], panels['EXTRA']
    locked = json.loads((root / 'F5_PROGRESS_NONINFERIORITY_REGISTRY_ACTUAL.json').read_bytes())
    gates = dict(matched_CLOSE_MAE_reduction25percent=fixed['CLOSE_relative_error'] <= .75,
        original_Control250_absolute_MAE=fixed['candidate']['CLOSE_MAE_mm'] <= locked['F5_CLOSE_MAE_max_mm'],
        all_expected_CLOSE_directions=fixed['all_expected_CLOSE_directions'] and extra['all_expected_CLOSE_directions'],
        DIAG06_and11_both_improve=len(fixed['key_errors']) == 2 and all(x['improved'] and x['correct_close'] for x in fixed['key_errors']),
        no_new_nonjaw_illegal=fixed['no_new_nonjaw_illegal'] and extra['no_new_nonjaw_illegal'],
        approach_lift_noninferiority=fixed['no_approach_lift_regression'] and extra['no_approach_lift_regression'],
        HOLD6_fixed_and_extra=fixed['HOLD6'] and extra['HOLD6'], extra_CLOSE_MAE_improves=extra['CLOSE_relative_error'] < 1.)
    write(target, dict(status='BALANCE_TRAIN_MECHANISM_GATES_PASS_STILL_NO_NATIVE_ALLOCATION' if all(gates.values())
                      else 'BALANCE_TRAIN_MECHANISM_NEGATIVE_NO_AUTO_CONTINUATION',
                      step=step, sources=sources, panels=panels, necessary_tests=gates, all_necessary_pass=all(gates.values()),
                      original_F5_lambda1_negative_preserved=True, one_TRAIN_seed_not_independent_test=True,
                      source_SHA256=sha(Path(__file__)), native_admitted=False, automatic_training_extension=False,
                      new_model_calls=0, optimizer_updates=0, physics_ticks=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('step', type=int, choices=[100, 250]); run(**vars(p.parse_args()))
