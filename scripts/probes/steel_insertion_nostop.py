"""Probe: Steel insertion with the overload stop disabled; does the peg insert after the spike?

uv run --locked --project envs/newton-steel python scripts/probes/steel_insertion_nostop.py c250-offset
uv run --locked --project envs/newton python scripts/probes/steel_insertion_nostop.py c250-offset newton
"""
import sys

import numpy as np

import simbench.scenes.insertion as ins
from simbench.plans import PLANS
from simbench.run import simulate
from simbench.scenes import make

ins.F_STOP, ins.M_STOP = 1e9, 1e9
tag = sys.argv[1]
route = sys.argv[2] if len(sys.argv) > 2 else "newton-steel"
run = next(r for r in PLANS["phase6"] if r.scene == "insertion" and r.tag == tag)
scene = make(run.scene, **run.overrides)
tr = simulate(route, scene, seed=0, tag=run.tag, sim_kwargs=run.sim)
a = tr.arrays
names = tr.meta["contact_names"]
peg = names.index("peg")
p = tr.meta["bodies"].index("peg")
s = (a["c_a"] == peg) | (a["c_b"] == peg)
F = np.zeros(len(a["t"]))
np.add.at(F, a["c_frame"][s], np.linalg.norm(a["c_force"][s], axis=1))
z = a["pos"][:, p, 2]
print(f"{route} {tag}: status {tr.meta['status']}, frames {len(z)}, peg z drop "
      f"{(z[0] - z[-1]) * 1e3:.2f} mm, frames >40N {int((F > 40).sum())}, "
      f">20N {int((F > 20).sum())}, >5N {int((F > 5).sum())}, "
      f"peak {F.max():.1f} N at t={a['t'][F.argmax()]:.3f}")
k = int(F.argmax())
print("  peg vz [mm/s] around peak:", np.round(a["linvel"][k - 1:k + 4, p, 2] * 1e3, 2).tolist())
print("  |F| around peak:", np.round(F[k - 2:k + 6], 1).tolist())
