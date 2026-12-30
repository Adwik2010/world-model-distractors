"""Build the fixed PushT branch bank. No model calls, fitting, or task scoring.

Independent narrow adaptation of GalilAI-group/stable-worldmodel, commit
21446f1ede6d5284e981bd7b47f432b994e6d812 (MIT, see LICENSE.swm.txt).
References: stable_worldmodel/envs/pusht/env.py and stable_worldmodel/envs/utils.py.
"""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
if (ROOT.parents[1] / 'runtime').is_dir():
    sys.path.insert(0, str(ROOT.parents[1] / 'runtime'))
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
import cv2
import pygame
import pymunk as pm
from pymunk import Vec2d

cv2.setNumThreads(1)
N = 24
SEED = 261229
DT = 0.01
PULSE = 0.50
BAR = ((-60, 30), (60, 30), (60, 0), (-60, 0))
STEM = ((-15, 30), (-15, 120), (15, 120), (15, 30))
WALLS = (((5, 506), (5, 5)), ((5, 5), (506, 5)),
         ((506, 5), (506, 506)), ((5, 506), (506, 506)))
PROGRAM = np.array([''.join('1' if k in pair else '0' for k in range(5))
                    for pair in itertools.combinations(range(5), 2)])


def as_pixel(pt):
    return round(pt[0]), round(pt[1])


def highlight(color):
    return tuple(int(v) for v in np.minimum(255, np.rint(np.float32(color) * 1.2)))


class Painter(pm.SpaceDebugDrawOptions):
    """Match the reference's rounded screen coordinates and two-tone fills."""
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas

    def draw_circle(self, pos, angle, radius, outline_color, fill_color):
        center, ink = as_pixel(pos), fill_color.as_int()
        pygame.draw.circle(self.canvas, ink, center, round(radius))
        pygame.draw.circle(self.canvas, highlight(ink), center, round(radius - 4))

    def draw_polygon(self, verts, radius, outline_color, fill_color):
        vertices = [as_pixel(p) for p in verts]
        vertices.append(vertices[0])
        ink = fill_color.as_int()
        pygame.draw.polygon(self.canvas, highlight(ink), vertices)
        for a, b in itertools.pairwise(vertices):
            self.line(a, b, ink, 2)

    def draw_fat_segment(self, a, b, radius, outline_color, fill_color):
        self.line(as_pixel(a), as_pixel(b), fill_color.as_int(), radius)

    def line(self, a, b, ink, radius):
        pygame.draw.lines(self.canvas, ink, False, [a, b], round(2 * radius))
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if not (dx or dy):
            return
        # Deliberately preserve unsigned offsets of the source renderer.
        f = radius / (dx * dx + dy * dy) ** 0.5
        x, y = round(dy * f), round(dx * f)
        corners = [(a[0]-x, a[1]-y), (a[0]+x, a[1]+y),
                   (b[0]+x, b[1]+y), (b[0]-x, b[1]-y)]
        pygame.draw.polygon(self.canvas, ink, corners)
        for p in (a, b):
            pygame.draw.circle(self.canvas, ink, p, round(radius))

    def draw_dot(self, size, pos, color):
        pygame.draw.circle(self.canvas, color.as_int(), as_pixel(pos), round(size))

    def draw_segment(self, a, b, color):
        pygame.draw.aalines(self.canvas, color.as_int(), False, [as_pixel(a), as_pixel(b)])


class Arena:
    """Fixed T, relative PD control, kinematic pusher and dynamic object."""
    def reset(self, xy, block_xy, theta, vel=(0., 0.)):
        space = self.space = pm.Space()
        space.gravity = (0., 0.)
        space.damping = 0.
        for start, end in WALLS:
            wall = pm.Segment(space.static_body, start, end, 2.)
            wall.color = pygame.Color('LightGray')
            space.add(wall)
        a = self.agent = pm.Body(body_type=pm.Body.KINEMATIC)
        a.position = tuple(xy)
        a.velocity = tuple(vel)
        puck = pm.Circle(a, 15.)
        puck.color = pygame.Color('RoyalBlue')
        space.add(a, puck)
        # Like upstream: its second inertia term also uses the bar vertices.
        b = self.block = pm.Body(1., 2. * pm.moment_for_poly(1., BAR))
        self.polys = top, base = pm.Poly(b, BAR), pm.Poly(b, STEM)
        b.center_of_gravity = (top.center_of_gravity + base.center_of_gravity) * .5
        for shape in self.polys:
            shape.color = pygame.Color('LightSlateGray')
        # In the reference, attributes named friction are set on bodies only.
        # The actual shape friction stays at the Pymunk default of zero.
        b.angle = float(theta)
        b.position = tuple(block_xy)
        space.add(b, top, base)
        self.contacts = 0
        if hasattr(space, 'on_collision'):
            space.on_collision(0, 0, post_solve=self._touch)
        else:
            space.add_collision_handler(0, 0).post_solve = self._touch
        space.step(DT)
        return self.state()

    def _touch(self, arbiter, space, data):
        if any(s.body is self.agent for s in arbiter.shapes):
            self.contacts += len(arbiter.contact_point_set.points)

    def state(self):
        return np.asarray([*self.agent.position, *self.block.position,
                           self.block.angle % math.tau, *self.agent.velocity], np.float64)

    def step(self, dxdy):
        a = self.agent
        goal = a.position + Vec2d(*map(float, dxdy)) * 100.
        for _ in range(10):
            accel = 100. * (goal - a.position) - 20. * a.velocity
            a.velocity += DT * accel
            self.space.step(DT)
        return self.state()

    def execute(self, sequence):
        for dxdy in sequence:
            self.step(dxdy)
        return self.state()

    def rgb(self):
        canvas = pygame.Surface((512, 512))
        canvas.fill('white')
        for shape in self.polys:
            pts = [as_pixel(Vec2d(256, 256) + p.rotated(math.pi/4))
                   for p in shape.get_vertices()]
            pygame.draw.polygon(canvas, pygame.Color('LightGreen'), pts + pts[:1])
        self.space.debug_draw(Painter(canvas))
        image = pygame.surfarray.array3d(canvas).transpose(1, 0, 2)
        return cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)


def rotate(xy, theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.asarray(xy, dtype=np.float64) @ np.array([[c, s], [-s, c]])


def designs(n=N, seed=SEED):
    """Generate all designs a priori, without simulator/image/model feedback."""
    rng = np.random.default_rng(seed)
    mask = np.array([[float(ch) for ch in p] for p in PROGRAM])
    for _ in range(n):
        angle = rng.uniform(-math.pi, math.pi)
        origin = rng.uniform(176., 336., size=2)
        side = rng.choice([-1, 1])
        offset = side * rng.uniform(12., 48.)
        # Approach across two blocks. Start 78 canvas px from the T's top edge.
        # The kinematic pusher ends its history just short of contact.
        pusher = origin + rotate([offset, -78.], angle)
        drift = rng.uniform(-.025, .025)
        history = rotate([[drift, .125]] * 5 + [[-drift, .145]] * 5, angle).reshape(2, 5, 2)
        # Small obliquity plus off-center contact permits object rotation.
        heading = angle + rng.uniform(-.27, .27)
        pulse = rotate([0., PULSE], heading)
        ordered = mask[:, :, None] * pulse
        # Same sum of command lengths, varied absolute directions in screen space.
        headings = np.arange(10) * math.tau / 10.
        axes = np.stack([np.cos(headings), np.sin(headings)], axis=1)
        control = np.repeat((axes * (2. * PULSE / 5.))[:, None, :], 5, axis=1)
        yield (pusher, origin, angle), history, np.stack([ordered, control])


def run():
    start = time.process_time()
    bank = list(designs())
    context = np.empty((N, 3, 224, 224, 3), np.uint8)
    target = np.empty((N, 2, 10, 224, 224, 3), np.uint8)
    context_state = np.empty((N, 3, 7), np.float64)
    state = np.empty((N, 2, 10, 7), np.float64)
    contacts = np.empty((N, 2, 10), np.int32)
    rgb_class = np.empty_like(contacts)
    for i, (init, hist, cmds) in enumerate(bank):
        ref = Arena()
        context_state[i, 0] = ref.reset(*init)
        context[i, 0] = ref.rgb()
        for k, h in enumerate(hist, start=1):
            context_state[i, k] = ref.execute(h)
            context[i, k] = ref.rgb()
        assert ref.contacts == 0
        for arm in range(2):
            first = {}
            for j, command in enumerate(cmds[arm]):
                env = Arena()
                env.reset(*init)
                env.execute(hist.reshape(-1, 2))
                assert np.array_equal(env.state(), context_state[i, -1])
                assert env.contacts == 0
                state[i, arm, j] = env.execute(command)
                frame = target[i, arm, j] = env.rgb()
                contacts[i, arm, j] = env.contacts
                rgb_class[i, arm, j] = first.setdefault(frame.tobytes(), j)
    counts = (rgb_class == np.arange(10)).sum(axis=2)
    history = np.stack([h for _, h, _ in bank])
    commands = np.stack([c for _, _, c in bank])
    assert np.max(abs(commands)) <= PULSE
    np.testing.assert_allclose(np.linalg.norm(commands, axis=-1).sum(-1), 2. * PULSE)
    np.testing.assert_allclose(np.diff(commands[:, 0].sum(2), axis=1), 0., atol=1e-14)
    assert np.all(counts[:, 1] == 10)
    assert np.all(contacts[:, 0] > 0)
    save = ROOT / 'scenes.npz'
    values = dict(context=context, history=history, commands=commands, target=target,
                  state=state, context_state=context_state, program=PROGRAM,
                  control_program=np.array([f'{i*36:03d}deg' for i in range(10)]),
                  rgb_class=rgb_class, contacts=contacts)
    np.savez_compressed(save, **values)
    with np.load(save, allow_pickle=False) as check:
        for key, array in values.items():
            assert np.array_equal(check[key], array)
    report = dict(seed=SEED, n=N, sha256=hashlib.sha256(save.read_bytes()).hexdigest(),
                  sizes={k:list(v.shape) for k, v in values.items()},
                  versions=dict(pymunk=pm.version, chipmunk=pm.chipmunk_version,
                                pygame=pygame.version.ver, numpy=np.__version__, cv2=cv2.__version__),
                  distinct_rgb=counts.T.tolist(),
                  branches_with_contacts=(contacts>0).sum(axis=(0, 2)).tolist(),
                  bytes=save.stat().st_size, cpu_seconds=time.process_time()-start)
    (ROOT / 'manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    run()
