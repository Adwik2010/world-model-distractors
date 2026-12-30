"""Recreate the finite Pendulum-v1 grid. No network, no stochastic starts."""
import csv
from itertools import combinations
from math import atan2, pi, tau
from pathlib import Path
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent
PLANS = sorted("".join("1" if i in on else "0" for i in range(10))
               for on in combinations(range(10),5))
TORQUE = {key: np.array([u],dtype=np.float32) for key,u in zip("0-1",(-2,0,2))}


def grid(g, steps, filename):
    env = gym.make("Pendulum-v1",g=g)
    engine = env.unwrapped
    assert (engine.g,engine.m,engine.l,engine.dt,engine.max_speed,engine.max_torque) == (g,1,1,.05,8,2)
    histories, rows, clipped = [], [], 0
    for j in range(-7,8,2):
        env.reset(seed=0)
        rate = j/9
        prev = -.05*rate
        vprev = rate - (1.5*g*np.sin(prev))*.05
        assert abs(vprev)<1
        engine.state = np.array([prev,vprev])
        before = engine._get_obs()
        now = env.step(TORQUE["-"])[0]
        assert tuple(engine.state)==(0.,rate), (j,engine.state)
        assert tuple(now)==(1.,0.,np.float32(rate))
        histories.append((j,*before[:2],*now[:2],now[2]))
        initial = engine.state.copy()
        for p in PLANS:
            # Branch after the verified warm-up step. Only state affects dynamics.
            engine.state = initial.copy()
            hit = False
            for bit in p:
                for _ in range(steps):
                    obs,_,done,trunc,_ = engine.step(TORQUE[bit])
                    assert not done and not trunc
                    hit |= abs(engine.state[1])==8
            clipped += int(hit)
            angle = atan2(obs[1],obs[0])
            rows.append((j,p,angle,int((angle%tau)/(pi/2))))
    env.close()
    assert len(set(h[1:3] for h in histories))==8 and len(set(h[3:5] for h in histories))==1
    assert len(rows)==2016 and (g or clipped==0)
    print(filename,len(rows),"trajectories,",clipped,"touch the speed bound")
    with (ROOT/filename).open("w",newline="") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(["ninths","plan","angle","quadrant"])
        out.writerows(rows)
    if g==10 and steps==4:
        with (ROOT/"history.csv").open("w",newline="") as f:
            out = csv.writer(f,lineterminator="\n")
            out.writerow(["ninths","prev_cos","prev_sin","cos","sin","rate"])
            out.writerows(histories)


if __name__=="__main__":
    print("Gymnasium",gym.__version__,"NumPy",np.__version__)
    for repeat in (4,1,2):
        grid(10.,repeat,"native"+("" if repeat==4 else str(repeat))+".csv")
    grid(0.,4,"zero.csv")
