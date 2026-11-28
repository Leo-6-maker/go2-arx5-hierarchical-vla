"""Small synthetic CPU checks of deterministic, metadata-only panel selection."""

import json

from v71_panel_prepare import choose_episodes, phase_anchor


def run():
    candidates = [dict(episode=name, scene=scene) for name, scene in
        (("A", "old"), ("B", "b"), ("C", "b"), ("D", "d"), ("E", "e"), ("F", "f"))]
    selection = choose_episodes(candidates, {"old"})
    assert [r["episode"] for r in selection] == ["B", "D", "E", "F"]
    assert choose_episodes(list(reversed(candidates)), {"old"}) == selection
    fallback = choose_episodes(candidates[:4], {"old"})
    assert len(fallback) == 4 and len({r["episode"] for r in fallback}) == 4
    assert phase_anchor(["CLOSE"]*4, [True, False, True, True], "CLOSE") == 2
    rejected = 0
    for callback in (lambda: choose_episodes(candidates[:3], set()),
                     lambda: choose_episodes(candidates+[candidates[0]], set()),
                     lambda: phase_anchor(["OPEN"], [False], "OPEN")):
        try:
            callback()
        except ValueError:
            rejected += 1
    assert rejected == 3
    print(json.dumps(dict(status="SYNTHETIC_CPU_PANEL_SELECTION_PASS", negative_cases=rejected,
        exact_real_inputs_verified=False, CUDA_noise_or_model_qualified=False,
        new_model_forwards=0, optimizer_updates=0, native_integrations=0)))


if __name__ == "__main__":
    run()
