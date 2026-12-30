"""Optional simulator replay of geometry.csv, no checkpoints or scoring."""
import argparse
import math
import sys
from pathlib import Path
import numpy as np

from audit import HERE, SEEDS, read, write


def extract(p, seed):
    from arena.build import Arena, designs, rotate

    class Meter(Arena):
        # Only observe the contact callback. Preserve the existing counter.
        def _touch(self, arbiter, space, data):
            if self.contacts == 0 and any(s.body is self.agent for s in arbiter.shapes):
                a, b = arbiter.shapes
                pt = arbiter.contact_point_set.points[0]
                assert a.body is self.block or b.body is self.block
                local = self.block.world_to_local(pt.point_a if a.body is self.block else pt.point_b)
                assert abs(local.y) < 1e-6
                self.at_contact = local.x
            super()._touch(arbiter, space, data)

    for i, (init, history, plans) in enumerate(designs(n=128, seed=seed)):
        start, center, angle = init
        offset = rotate(start-center, -angle)[0]
        dx, dy = rotate(plans[0, 0, 0], -angle)
        heading = math.degrees(math.atan2(dx, dy))
        points, loc, rotations = [], [], []
        for future in plans[0]:
            arena = Meter()
            arena.reset(*init)
            arena.execute(history.reshape(10, 2))
            assert arena.contacts == 0
            arena.execute(future)
            assert arena.contacts > 0
            points.append(arena.contacts)
            loc.append(arena.at_contact)
            rotations.append(math.degrees(math.remainder(arena.block.angle-angle, 2*math.pi)))
        assert np.ptp(rotations) < 180
        yield dict(panel=p, scene=i, seed=seed, offset=round(offset, 6),
                   heading_deg=round(heading, 6), contact_x=round(np.mean(loc), 6),
                   contact_points=round(np.mean(points), 2),
                   angle_span_deg=round(np.ptp(rotations), 6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--out', type=Path, default=HERE/'geometry.csv')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    rows = [r for p, seed in enumerate(SEEDS, 1) for r in extract(p, seed)]
    ref = read(args.root/'confirmed'/'scene_hashes.csv')
    assert all(r['contact_points'] == np.mean(list(map(int, s['contacts'].split(','))))
               for r, s in zip(rows[:128], ref, strict=True))
    write(args.out, rows)
