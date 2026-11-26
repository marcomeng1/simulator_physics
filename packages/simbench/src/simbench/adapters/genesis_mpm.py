"""Genesis route on a particle bed: rigid G1 + MPM particles, coupled one way.

Genesis's MPM-rigid coupler is always two-way (each grid collision pushes the geom's link).
To match the one-way coupling of the Newton route, the robot does not couple
(``needs_coup=False``) and a ghost entity does: free bodies carrying copies of the foot and
shin collision geoms, heavy and gravity-compensated, filtered out of rigid collisions, and
set to the real links' pose and velocity before every step. The MPM domain boundary (slip)
is the floor and the sandbox walls of the bed. Hybrid scenes run in float32 with
``substeps`` MPM/rigid substeps per step.
"""

import xml.etree.ElementTree as ET

import genesis as gs
import numpy as np

from simbench import granular
from simbench.adapters import genesis_rigid as base
from simbench.adapters.genesis_rigid import apply_mjcf_dof_properties, ensure_init
from simbench.readback import quat_to_mat
from simbench.scene import SCENE_DIR, fmt

GHOST_PREFIX = "ghost_"


def _ghost_mjcf(path) -> str:
    """Free bodies with the compiled collision geoms of granular.COLLIDE_LINKS."""
    import mujoco

    from simbench.adapters.mujoco_cpu import load_model

    m = load_model(path)
    kinds = {int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule", int(mujoco.mjtGeom.mjGEOM_BOX): "box",
             int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder"}
    root = ET.Element("mujoco", model="g1_ghost")
    ET.SubElement(root, "option", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    for i, link in enumerate(granular.COLLIDE_LINKS):
        b = m.body(link).id
        body = ET.SubElement(world, "body", name=GHOST_PREFIX + link, pos=f"{i} 0 -2")
        ET.SubElement(body, "freejoint", name=f"{GHOST_PREFIX}{link}_free")
        # Heavy, so particle impulses cannot change its velocity between pose syncs.
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1e5", diaginertia="1e3 1e3 1e3")
        for g in np.flatnonzero(m.geom_bodyid == b):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            kind = kinds[int(m.geom_type[g])]
            size = m.geom_size[g][:{"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3}[kind]]
            ET.SubElement(body, "geom", type=kind, size=fmt(size), pos=fmt(m.geom_pos[g]),
                          quat=fmt(m.geom_quat[g]), contype="2", conaffinity="0")
    return ET.tostring(root, encoding="unicode")


class Sim(base.Sim):
    def __new__(cls, scene, **kwargs):
        return object.__new__(cls)

    def __init__(self, scene, seed: int = 0, substeps: int = 10, grid_density: float = 50.0,
                 coup_friction: float = 1.0, rigid_mpm: bool = True, **_ignored):
        """`rigid_mpm=False` disables the particle coupling (to check the robot is unaffected)."""
        import torch

        self.torch = torch
        ensure_init("32")
        self.scene = scene
        self.material = mat = scene.params["granular"]
        path = scene.mjcf_path()
        opts = base.rigid_options(path, scene.dt)
        self.rigid_opts = {k: str(v) for k, v in opts.items()}
        gravity = opts.pop("gravity", (0.0, 0.0, -9.81))
        opts.pop("dt")
        dx = 1.0 / grid_density
        lo, hi = np.asarray(granular.BED_LO), np.asarray(granular.BED_HI)
        # The domain boundary sits 3 cells inside the grid bounds: put it on the floor and
        # on the sandbox walls.
        lower = (*(lo[:2] - 3 * dx), -3 * dx)
        upper = (*(hi[:2] + 3 * dx), 0.6)
        self.mpm_opts = {"substeps": substeps, "grid_density": grid_density,
                         "particle_size": granular.SPACING, "lower_bound": lower,
                         "upper_bound": upper, "coup_friction": coup_friction,
                         "rigid_mpm": rigid_mpm}
        self.gs_scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=scene.dt, substeps=substeps, gravity=gravity),
            rigid_options=gs.options.RigidOptions(**opts),
            mpm_options=gs.options.MPMOptions(lower_bound=lower, upper_bound=upper,
                                              grid_density=grid_density,
                                              particle_size=granular.SPACING),
            coupler_options=gs.options.LegacyCouplerOptions(rigid_mpm=rigid_mpm),
            show_viewer=False,
        )
        self.entity = e = self.gs_scene.add_entity(
            gs.morphs.MJCF(file=str(path)), material=gs.materials.Rigid(needs_coup=False))
        ghost_path = SCENE_DIR / f"{path.stem}-ghost.xml"
        ghost_path.write_text(_ghost_mjcf(path))
        self.ghost = self.gs_scene.add_entity(
            gs.morphs.MJCF(file=str(ghost_path)),
            material=gs.materials.Rigid(needs_coup=True, coup_friction=coup_friction,
                                        gravity_compensation=1.0))
        # Genesis applies MJCF contype/conaffinity within an entity only; make both masks
        # global so the ghost (contype 2, conaffinity 0) never touches the robot or floor.
        for entity in (e, self.ghost):
            entity._is_local_collision_mask = False
        spec = granular.MATERIALS[mat]["genesis"]
        params = {k: v for k, v in spec.items() if k != "model"}
        cls = {"MPM.Sand": gs.materials.MPM.Sand,
               "MPM.ElastoPlastic": gs.materials.MPM.ElastoPlastic}[spec["model"]]
        self.bed = self.gs_scene.add_entity(
            material=cls(rho=granular.DENSITY[mat], sampler="regular", **params),
            morph=gs.morphs.Box(lower=tuple(lo), upper=tuple(hi)),
            surface=gs.surfaces.Default(vis_mode="particle"))
        self.gs_scene.build()
        self.notes = apply_mjcf_dof_properties(path, e)

        links = {link.name: link for link in e.links}
        self.links = [links[n] for n in scene.bodies]
        joints = {j.name: j for j in e.joints}
        self.dofs = [joints[n].dofs_idx_local[0] for n in scene.joints]
        self.qs = [joints[n].qs_idx_local[0] for n in scene.joints]
        self.link_global = [link.idx for link in self.links]
        self.contact_names = [link.name for link in e.solver.links]
        self.track = {g: i for i, g in enumerate(self.link_global)}
        self.collide_local = [links[n].idx_local for n in granular.COLLIDE_LINKS]

        q = base._np(e.get_qpos())
        for name, value in scene.joint_init.items():
            q[joints[name].qs_idx_local[0]] = value
        e.set_qpos(q)
        vel = base._np(e.get_dofs_velocity())
        for name, init in scene.free_init.items():
            link = links[name]
            joint = next(j for j in link.joints if j.type == gs.JOINT_TYPE.FREE)
            start = joint.dofs_idx_local[0]
            rot = quat_to_mat(base._np(link.get_quat()))
            vel[start:start + 3] = init.linear
            vel[start + 3:start + 6] = rot.T @ np.asarray(init.angular)
        e.set_dofs_velocity(vel)
        self._tau = torch.zeros(e.n_dofs, dtype=gs.tc_float, device=gs.device)
        self._sync_ghost()
        self.rec = granular.Recorder(self._particles(), scene.dt, seed)

    def _particles(self) -> np.ndarray:
        return self.bed.get_particles_pos().detach().cpu().numpy().reshape(-1, 3)

    def _sync_ghost(self) -> None:
        e, idx = self.entity, self.collide_local
        pos, quat = e.get_links_pos(idx), e.get_links_quat(idx)
        lin = e.get_links_vel(idx, ref=gs.link_ref_frame.link_origin)
        ang = e.get_links_ang(idx)
        torch = self.torch
        rot = torch.stack([torch.as_tensor(quat_to_mat(q), dtype=ang.dtype, device=ang.device)
                           for q in base._np(quat)])
        ang_body = torch.einsum("nji,nj->ni", rot, ang)
        self.ghost.set_qpos(torch.cat([pos, quat], dim=1).reshape(-1))
        self.ghost.set_dofs_velocity(torch.cat([lin, ang_body], dim=1).reshape(-1))

    def settings(self) -> dict:
        return {"engine": "genesis", "version": gs.__version__, "precision": "float32",
                "device": str(gs.device), **self.rigid_opts, "granular": self.material,
                "particles": int(self.bed.n_particles),
                "coupling": "one-way (ghost foot/shin colliders track the robot)",
                "mpm": {k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in self.mpm_opts.items()},
                "material": granular.MATERIALS[self.material]["genesis"]}

    def step(self, tau: np.ndarray) -> None:
        self._sync_ghost()
        super().step(tau)

    def snapshot(self, k: int, t: float) -> None:
        if self.rec.due(k):
            self.rec.record(t, self._particles())

    def extra_arrays(self) -> dict:
        return self.rec.arrays()

    def finish(self) -> dict:
        return self.rec.report(self._particles())
