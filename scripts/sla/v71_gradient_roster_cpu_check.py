"""Synthetic, standard-library-only negative checks for L0 archived-row admission."""

from copy import deepcopy
import json

from v71_gradient_roster import DOMAINS, GROUPS, adjacent_update


def fixture():
    return dict(step=251, go2=GROUPS, lr=1e-7,
        noise={key: ["a"*64]*(1 if key == "auxiliary" else 2) for key in (*DOMAINS, "auxiliary")},
        components={key: dict(visits=n, loss=.1, gradient_l2=.2, visit_sha256="b"*64,
                             **({"slots": [0, 1, 48, 49]} if key == "auxiliary" else {}))
                    for key, n in {**DOMAINS, "auxiliary": 4}.items()})


def run():
    original = fixture()
    assert adjacent_update([original], 250) is original
    rejected = []
    cases = {
        "wrong_adjacent_step": lambda r: r.update(step=252),
        "missing_actual_tau": lambda r: r["noise"].update(target=["a"*64]),
        "seed_only_noise": lambda r: r["noise"].update(target=[529202611, 529202611]),
        "wrong_aux_source_slots": lambda r: r["components"]["auxiliary"].update(slots=[0, 1, 94, 95]),
        "wrong_actual_population": lambda r: r.update(go2=dict(old=48, new=44, recovery=4)),
        "nonfinite_loss": lambda r: r["components"]["target"].update(loss=float("nan")),
        "missing_index_identity": lambda r: r["components"]["target"].pop("visit_sha256"),
    }
    for name, mutation in cases.items():
        row = deepcopy(original)
        mutation(row)
        try:
            adjacent_update([row], 250)
        except (ValueError, KeyError):
            rejected.append(name)
        else:
            raise AssertionError(name)
    row = deepcopy(original)
    row.pop("noise")
    try:
        adjacent_update([row], 250)
    except ValueError:
        rejected.append("missing_noise_is_not_exact_replay")
    else:
        raise AssertionError("Missing historical noise was silently accepted")
    assert "noise" not in adjacent_update([row], 250, allow_missing_noise=True)
    try:
        adjacent_update([dict(original, step=250), dict(original, step=252)], 250)
    except ValueError:
        rejected.append("noncontiguous_archive_interval")
    else:
        raise AssertionError("Skipped actual updates were accepted")
    print(json.dumps(dict(status="SYNTHETIC_ARCHIVED_ROW_CHECKS_PASS_NOT_REAL_GRADIENT_OR_TRAINING",
        negative_cases=rejected, model_calls=0, optimizer_evaluations=0, optimizer_updates=0, physics_integrations=0)))


if __name__ == "__main__":
    run()
