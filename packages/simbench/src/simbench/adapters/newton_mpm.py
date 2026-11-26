"""Newton route on a particle bed: SolverMuJoCo robot + SolverImplicitMPM particles.

Coupling is one way, as in Newton's ``mpm_anymal`` example: the robot's foot and shin
shapes are kinematic colliders for the particles (zero effective mass), the particles never
push back, and the robot stands on the rigid floor under the bed. The particles live in
their own State, stepped every ``mpm_every`` robot steps with the robot's current pose.
"""

import time
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM

from simbench import granular
from simbench.adapters import newton_mjwarp as base


class Sim(base.Sim):
    def __init__(self, scene, seed: int = 0, voxel_size: float = 0.03, mpm_every: int = 10,
                 tolerance: float = 1e-6, max_iterations: int = 50, **kwargs):
        self.material = scene.params["granular"]
        self.seed = seed
        super().__init__(scene, seed=seed, **kwargs)
        m = self.model
        for key, value in granular.MATERIALS[self.material]["newton"].items():
            getattr(m.mpm, key).fill_(value)
        # mpm_anymal's settings.
        self.mpm_config = {"voxel_size": voxel_size, "tolerance": tolerance,
                           "max_iterations": max_iterations, "transfer_scheme": "pic",
                           "grid_type": "sparse", "strain_basis": "P0",
                           "critical_fraction": 0.0, "air_drag": 1.0,
                           "collider_velocity_mode": "backward"}
        cfg = SolverImplicitMPM.Config()
        for key, value in self.mpm_config.items():
            setattr(cfg, key, value)
        self.mpm = SolverImplicitMPM(m, config=cfg)
        self.ps = m.state()
        self._sync_bodies()
        self.mpm.setup_collider(body_mass=wp.zeros_like(m.body_mass), body_q=self.ps.body_q)
        self.mpm_every = mpm_every
        self._k = 0
        self._mpm_s = 0.0
        self.rec = granular.Recorder(self.ps.particle_q.numpy(), scene.dt, seed)

    def _build_model(self, path: Path, hydro: dict | None) -> newton.Model:
        builder = newton.ModelBuilder(gravity=base._mjcf_gravity(path))
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(path))
        SolverImplicitMPM.register_custom_attributes(builder)
        flags = newton.ShapeFlags
        keep = set(granular.COLLIDE_LINKS)
        for s, body in enumerate(builder.shape_body):
            if body < 0:
                continue  # the floor stays a particle collider
            if (base._short(builder.body_label[body]) not in keep
                    or not builder.shape_flags[s] & flags.COLLIDE_SHAPES):
                builder.shape_flags[s] &= ~flags.COLLIDE_PARTICLES
        pos = granular.spawn(self.seed)
        n = len(pos)
        builder.add_particles(pos=pos.tolist(), vel=np.zeros_like(pos).tolist(),
                              mass=[granular.particle_mass(self.material)] * n,
                              radius=[0.5 * granular.SPACING] * n)
        return builder.finalize()

    def _sync_bodies(self) -> None:
        wp.copy(self.ps.body_q, self.s0.body_q)
        wp.copy(self.ps.body_qd, self.s0.body_qd)

    def settings(self) -> dict:
        return {**super().settings(), "granular": self.material,
                "particles": int(self.model.particle_count),
                "coupling": "one-way (robot feet/shins are kinematic MPM colliders)",
                "mpm": {**self.mpm_config, "dt": self.mpm_every * self.dt},
                "material": granular.MATERIALS[self.material]["newton"]}

    def step(self, tau: np.ndarray) -> None:
        super().step(tau)
        self._k += 1
        if self._k % self.mpm_every == 0:
            start = time.perf_counter()
            self._sync_bodies()
            self.mpm.step(self.ps, self.ps, None, None, self.mpm_every * self.dt)
            wp.synchronize()
            self._mpm_s += time.perf_counter() - start

    def snapshot(self, k: int, t: float) -> None:
        if self.rec.due(k):
            self.rec.record(t, self.ps.particle_q.numpy())

    def extra_arrays(self) -> dict:
        return self.rec.arrays()

    def finish(self) -> dict:
        return {**self.rec.report(self.ps.particle_q.numpy()), "mpm_s": self._mpm_s}
