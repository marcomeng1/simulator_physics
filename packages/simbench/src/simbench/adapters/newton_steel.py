"""Route newton-steel: the same Newton model as route newton, stepped by SolverSteel.

Steel solves Newton's own contacts (CollisionPipeline, point contacts) with projected
Gauss-Seidel on reduced coordinates. Settings start from Skild's tuning guide for articulated
robots (serial sweep, immediate contact response, authored joint limits and friction on) and
row capacities are sized from measured watermarks; any dropped row ends the run as an error.
Skild's own examples (pen-cup, cloth-hammock) run through `simbench.shelf`, not this adapter.
"""

import newton
import numpy as np
import warp as wp

from simbench.adapters.newton_mjwarp import (
    _quat_xyzw_to_wxyz,
    _rotate_xyzw,
    _short,
    build,
    readback,  # noqa: F401 - same model as route newton
)

STEEL_DEFAULTS = {
    "solve_mode": "serial", "articulated_contact_response": "immediate", "iterations": 12,
    "enable_joint_limits": True, "friction_anchor_beta": 0.0, "row_watermark": True,
    "articulation_constraint_max": 512, "free_body_constraint_max": 1024,
}
# (articulation, free-body) row capacities, >= 1.3x the requested high-water marks measured over
# the full task with generous capacities: push 70/126, sweep 259/2169, insertion 5151/0 (the
# peg-bore contacts, ~1700 of them, all land on the arm's articulation).
CAPACITY = {"push": (128, 256), "sweep": (384, 3072), "insertion": (7168, 64)}
# Skild's compliant-contact preset for a Panda with hydroelastic contacts (shelf
# robot_panda_hydro, preset "steel"): hydroelastic contacts become implicit spring-damper rows.
STEEL_COMPLIANT = {
    "solve_mode": "matrix_free", "articulated_contact_response": "propagation_colored",
    "contact_compliance": True, "enable_restitution": False, "iterations": 16,
}


class Sim:
    def __init__(self, scene, seed: int = 0, rigid_contact_max: int = 4096,
                 contacts: str = "point", kh: float = 1e11, sdf_resolution: int = 64,
                 compliant: bool = False, **steel_options):
        """`contacts`: "point" (Newton's pipeline) or "hydroelastic" (SDF pressure patches, as
        route newton's hydro runs). `compliant` applies STEEL_COMPLIANT, which needs hydroelastic
        contacts: point contacts carry no stiffness and would stay rigid."""
        self.scene = scene
        hydro = {"kh": kh, "sdf_resolution": sdf_resolution} if contacts == "hydroelastic" else None
        if compliant and not hydro:
            raise ValueError("compliant Steel contacts need contacts='hydroelastic'")
        self.model = m = build(scene.mjcf_path(), hydro)
        m.rigid_contact_max = rigid_contact_max  # Steel sizes its scratch from the model
        caps = CAPACITY.get(scene.name)
        sized = ({"articulation_constraint_max": caps[0], "free_body_constraint_max": caps[1]}
                 if caps else {})
        opts = STEEL_DEFAULTS | (STEEL_COMPLIANT if compliant else {}) | sized | steel_options
        if np.any(m.joint_friction.numpy() > 0):
            opts.setdefault("enable_joint_friction", True)
        self.options = opts
        self.contact_mode = contacts
        self.solver = newton.solvers.SolverSteel(m, **opts)
        # After the solver: it registers the per-contact material arrays the buffer must carry.
        self.pipeline = newton.CollisionPipeline(
            m, rigid_contact_max=rigid_contact_max, reduce_contacts=bool(hydro),
            sdf_hydroelastic_config=newton.geometry.HydroelasticSDF.Config() if hydro else None)
        self.newton_contacts = self.pipeline.contacts()
        kind = newton.solvers.SolverBase.ObservableKind.CONTACT_F
        self.observables = self.solver.observables([kind], contacts=self.newton_contacts)
        self.dt = scene.dt

        body_index = {_short(label): b for b, label in enumerate(m.body_label)}
        self.body_ids = np.array([body_index[n] for n in scene.bodies])
        jtype, q_start, qd_start = (m.joint_type.numpy(), m.joint_q_start.numpy(),
                                    m.joint_qd_start.numpy())
        joint_index = {_short(label): j for j, label in enumerate(m.joint_label)}
        self.q_idx = np.array([q_start[joint_index[n]] for n in scene.joints], dtype=int)
        self.qd_idx = np.array([qd_start[joint_index[n]] for n in scene.joints], dtype=int)
        self.body_com = m.body_com.numpy().astype(float)

        q, qd = m.joint_q.numpy().copy(), m.joint_qd.numpy().copy()
        for name, value in scene.joint_init.items():
            q[q_start[joint_index[name]]] = value
        free_joint_of = {int(m.joint_child.numpy()[j]): j for j in range(m.joint_count)
                         if int(jtype[j]) == int(newton.JointType.FREE)}
        for name, init in scene.free_init.items():
            start = qd_start[free_joint_of[body_index[name]]]
            qd[start:start + 3] = init.linear
            qd[start + 3:start + 6] = init.angular
        self.s0, self.s1, self.control = m.state(), m.state(), m.control()
        self.s0.joint_q.assign(q)
        self.s0.joint_qd.assign(qd)
        newton.eval_fk(m, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.solver.reset(self.s0)
        self._joint_f = np.zeros(m.joint_dof_count, dtype=np.float32)

        # Contact body indices are Newton body ids + 1, with 0 = world (static shapes).
        self.contact_names = ["world", *[_short(label) for label in m.body_label]]
        self.track = {int(b) + 1: i for i, b in enumerate(self.body_ids)}
        self.shape_body = m.shape_body.numpy()
        self.notes = [f"SolverSteel options: {opts}"]

    def settings(self) -> dict:
        return {"engine": "newton", "solver": "steel", "version": newton.__version__,
                "warp": wp.__version__, "precision": "float32", "device": str(wp.get_device()),
                "contacts": "newton" if self.contact_mode == "point" else self.contact_mode,
                "steel": self.options}

    def effective_model(self) -> dict:
        mass, inertia = self.model.body_mass.numpy(), self.model.body_inertia.numpy()
        return {n: {"mass": float(mass[b]), "inertia": inertia[b].astype(float).tolist()}
                for n, b in zip(self.scene.bodies, self.body_ids, strict=True)}

    def state(self) -> dict:
        ids = self.body_ids
        body_q = self.s0.body_q.numpy()[ids].astype(float)
        body_qd = self.s0.body_qd.numpy()[ids].astype(float)
        pos, quat_xyzw = body_q[:, :3], body_q[:, 3:]
        com = pos + np.array([_rotate_xyzw(q, c) for q, c in
                              zip(quat_xyzw, self.body_com[ids], strict=True)])
        q, qd = self.s0.joint_q.numpy(), self.s0.joint_qd.numpy()
        return {"pos": pos, "com": com,
                "quat": np.array([_quat_xyzw_to_wxyz(x) for x in quat_xyzw]),
                "linvel": body_qd[:, :3], "angvel": body_qd[:, 3:],
                "q": q[self.q_idx].astype(float), "qd": qd[self.qd_idx].astype(float)}

    def step(self, tau: np.ndarray) -> None:
        self._joint_f[:] = 0
        self._joint_f[self.qd_idx] = tau
        self.control.joint_f.assign(self._joint_f)
        self.pipeline.collide(self.s0, self.newton_contacts)
        self.solver.step(self.s0, self.s1, self.control, self.newton_contacts, self.dt,
                         observables=self.observables)
        self.s0, self.s1 = self.s1, self.s0

    def finish(self) -> dict:
        """Row watermarks over the run; raises like Skild's check when any row was dropped."""
        marks = self.solver.constraint_row_watermarks()
        self.solver.check_constraint_capacity()
        return marks

    def contacts(self) -> dict:
        c = self.newton_contacts
        n = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
        net = np.zeros((len(self.body_ids), 3))
        if n == 0:
            e = np.zeros(0, int)
            return {"a": e, "b": e, "pos": np.zeros((0, 3)), "force": np.zeros((0, 3)),
                    "dist": np.zeros(0), "net": net}
        s0, s1 = c.rigid_contact_shape0.numpy()[:n], c.rigid_contact_shape1.numpy()[:n]
        a, b = self.shape_body[s0] + 1, self.shape_body[s1] + 1
        body_q = self.s0.body_q.numpy()
        p0 = c.rigid_contact_point0.numpy()[:n].astype(float)
        p1 = c.rigid_contact_point1.numpy()[:n].astype(float)
        w0 = np.array([p if ba == 0 else body_q[ba - 1][:3] + _rotate_xyzw(body_q[ba - 1][3:], p)
                       for p, ba in zip(p0, a, strict=True)])
        w1 = np.array([p if bb == 0 else body_q[bb - 1][:3] + _rotate_xyzw(body_q[bb - 1][3:], p)
                       for p, bb in zip(p1, b, strict=True)])
        normal = c.rigid_contact_normal.numpy()[:n].astype(float)
        dist = np.einsum("ij,ij->i", w1 - w0, normal)
        # CONTACT_F is the force on shape 0's body; the trace stores the force on body b.
        force = -self.observables.contact_f.numpy()[:n, :3].astype(float)
        for i in range(n):
            if b[i] in self.track:
                net[self.track[b[i]]] += force[i]
            if a[i] in self.track:
                net[self.track[a[i]]] -= force[i]
        return {"a": a, "b": b, "pos": 0.5 * (w0 + w1), "force": force, "dist": dist, "net": net}
