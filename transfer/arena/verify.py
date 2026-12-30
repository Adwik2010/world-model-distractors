"""Verify the branch bank using raw states, command schedules, and RGB identity."""
from pathlib import Path
import numpy as np

from build import Arena, designs, N, PROGRAM, ROOT


def verify(path: Path):
    with np.load(path, allow_pickle=False) as raw:
        bank = {key: raw[key] for key in raw.files}
    rgb = bank['target']
    states = bank['state']
    controls = bank['commands']
    cls = bank['rgb_class']
    assert np.array_equal(PROGRAM, bank['program'])
    assert rgb.shape == (N, 2, 10, 224, 224, 3) and rgb.dtype == np.uint8
    assert np.array_equal(np.linalg.norm(controls[:, 0], axis=-1) > 0,
                          np.broadcast_to([[ch == '1' for ch in code] for code in PROGRAM],
                                          (N, 10, 5)))
    np.testing.assert_allclose(np.linalg.norm(controls, axis=-1).sum(-1), 1.)
    # Independently integrate all 480 kinematic actuator paths in vector form.
    start = bank['context_state'][:, 2]
    pos = np.broadcast_to(start[:, None, None, :2], states[..., :2].shape).copy()
    vel = np.broadcast_to(start[:, None, None, -2:], pos.shape).copy()
    for i in range(5):
        target = pos + 100 * controls[..., i, :]
        for _ in range(10):
            vel += .01 * (100 * (target - pos) - 20 * vel)
            pos += .01 * vel
    np.testing.assert_allclose(pos, states[..., :2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(vel, states[..., -2:], rtol=0, atol=1e-10)
    # Replay in a different order from the builder.
    verified = 0
    for i, (init, hist, cmds) in enumerate(designs()):
        np.testing.assert_array_equal(hist, bank['history'][i])
        np.testing.assert_array_equal(cmds, controls[i])
        for arm in (1, 0):
            first = {}
            for j in range(10):
                assert cls[i, arm, j] == first.setdefault(rgb[i, arm, j].tobytes(), j)
            for j in (9, 3, 0):
                trial = Arena()
                trial.reset(*init)
                trial.execute(hist.reshape(-1, 2))
                if arm == 0 and j == 0:
                    np.testing.assert_array_equal(trial.rgb(), bank['context'][i, -1])
                endpoint = trial.execute(cmds[arm, j])
                np.testing.assert_array_equal(endpoint, states[i, arm, j])
                np.testing.assert_array_equal(trial.rgb(), rgb[i, arm, j])
                verified += 1
    print(f'All {N * 20} actuator trajectories and RGB labels verified. '
          f'{verified} independent branch replays match in state and RGB.')


if __name__ == '__main__':
    verify(ROOT / 'scenes.npz')
