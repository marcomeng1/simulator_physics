"""Skild's Steel examples ("shelf") run unchanged under their own presets, recorded as traces.

Route newton-steel only. Each run executes the example's ``example.py`` exactly as
``python -m shelf check`` does (``--viewer null --test`` plus the preset's check arguments),
with Skild's episode probe replacing Newton's run loop. The trace keeps every body of world 0
(cloth particles appended as point bodies ``cloth_<i>``), the rigid contacts with the solver's
``CONTACT_F`` forces, Skild's episode facts and the example's own ``test_final`` verdict. The
visible shapes of the Newton model go into ``meta["geometry"]`` (meshes as ``mesh_<k>_v`` /
``mesh_<k>_f`` arrays), so the site replays the run like the MJCF scenes.

    python -m simbench.shelf <example> <preset> <out-stem> [example args...]
"""

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simbench.envinfo import environment
from simbench.paths import RAW
from simbench.trace import Trace

ROUTE = "newton-steel"


@dataclass(frozen=True)
class ShelfRun:
    scene: str            # our scene name, e.g. "pen-cup"
    example: str          # shelf example name
    preset: str           # preset table in the example's presets.toml
    args: tuple = field(default_factory=tuple)

    @property
    def stem(self):
        return RAW / self.scene / self.preset / f"{ROUTE}-seed0"


class _Episode:
    """Replacement for ``newton.examples.run``: every frame under Skild's probe, then test_final."""

    def __init__(self):
        self.result: dict = {}

    def __call__(self, example, args) -> None:
        from common.advisor.episode import EpisodeProbe, time_step

        model = example.model
        substeps = int(example.sim_substeps)
        substep_dt = float(example.frame_dt) / substeps
        world = (model.body_world.numpy() if model.body_world is not None
                 else np.zeros(model.body_count))
        bodies = np.flatnonzero(world <= 0)
        labels = _unique([model.body_label[i].rsplit("/", 1)[-1] for i in bodies])
        has_particles = bool(model.particle_count)
        n_particles = int(model.particle_count)
        geometry, mesh_arrays = _geometry(model, bodies)
        if has_particles:
            geometry["flex"] = {
                "bodies": list(range(len(labels), len(labels) + n_particles)),
                "faces": model.tri_indices.numpy().astype(int).tolist(),
                "rgba": [0.86, 0.84, 0.78, 1.0]}
        body_com = model.body_com.numpy()[bodies].astype(float)
        contacts = _ContactRecorder(example, model, bodies)

        try:
            probe = EpisodeProbe(model, example.solver, substep_dt, substep_dt, None)
            probe.observe_initial(example.state_0)
        except Exception as exc:  # noqa: BLE001 - a solver the probe cannot read is recorded, not fatal
            probe, probe_error = None, f"{type(exc).__name__}: {exc}"[:300]
        else:
            probe_error = None

        frames = int(args.num_frames)
        t, pos, quat, com, linvel, angvel = [], [], [], [], [], []
        frame_ms: list[float] = []
        status, error = "ok", None

        def record():
            bq = example.state_0.body_q.numpy()[bodies].astype(float)
            bqd = example.state_0.body_qd.numpy()[bodies].astype(float)
            p, q, v, w = bq[:, :3], bq[:, [6, 3, 4, 5]], bqd[:, :3], bqd[:, 3:]  # quat wxyz
            c = p + _rotate(bq[:, 3:], body_com)
            if has_particles:
                pq = example.state_0.particle_q.numpy().astype(float)
                pqd = example.state_0.particle_qd.numpy().astype(float)
                ident = np.tile([1.0, 0.0, 0.0, 0.0], (n_particles, 1))
                p, c = np.vstack([p, pq]), np.vstack([c, pq])
                q, v, w = np.vstack([q, ident]), np.vstack([v, pqd]), np.vstack([w, 0 * pqd])
            t.append(example.sim_time)
            pos.append(p)
            quat.append(q)
            com.append(c)
            linvel.append(v)
            angvel.append(w)
            contacts.record(len(t) - 1, example.state_0)

        record()
        start = time.perf_counter()
        for _ in range(frames):
            try:
                ms = time_step(example.step)
            except Exception as exc:  # noqa: BLE001 - a step failure is a result
                status = "error"
                error = f"{type(exc).__name__} at t={example.sim_time:.3f}s: {exc}"[:500]
                break
            frame_ms.append(ms)
            if probe is not None:
                probe.update(example.state_0, getattr(example, "contacts", None), ms)
            record()
            if not np.isfinite(pos[-1]).all():
                status, error = "nonfinite", f"non-finite state at t={example.sim_time:.3f}s"
                break
        loop_s = time.perf_counter() - start

        try:
            facts = _task_facts(example) if status == "ok" else {}
        except AttributeError:  # a shortened episode never reaches the task's phases
            facts = {}
        test, test_error = None, None
        if status == "ok" and hasattr(example, "test_final"):
            try:
                example.test_final()
                test = True
            except AssertionError as exc:
                test, test_error = False, str(exc)[:500]

        episode = probe.finish() if probe is not None else None
        capacity_error = None
        check = getattr(example.solver, "check_constraint_capacity", None)
        if check is not None:
            try:
                check()
            except RuntimeError as exc:
                capacity_error = str(exc)[:300]

        ft = np.array(frame_ms[5:] if len(frame_ms) > 10 else frame_ms or [0.0])
        all_labels = labels + [f"cloth_{i}" for i in range(n_particles)] if has_particles \
            else labels
        self.result = {
            "arrays": {
                "t": np.array(t), "pos": np.array(pos), "quat": np.array(quat),
                "com": np.array(com), "linvel": np.array(linvel), "angvel": np.array(angvel),
                **contacts.arrays(len(t), len(all_labels)), **mesh_arrays,
            },
            "meta": {
                "bodies": all_labels, "joints": [], "contact_names": ["world", *labels],
                "contact_forces": contacts.note, "geometry": geometry,
                "status": status, "error": error,
                "frames": len(t), "frame_dt": float(example.frame_dt), "substeps": substeps,
                "solver": type(example.solver).__name__,
                "test_final": test, "test_error": test_error, "task": facts,
                "capacity_error": capacity_error,
                "episode": _jsonable(episode), "probe_error": probe_error,
                "frame_ms_median": float(np.median(ft)),
                "timing": {"loop_s": loop_s, "note": "includes recording"},
            },
        }


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def _rotate(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, w = q_xyzw[:, :3], q_xyzw[:, 3:]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _geometry(model, bodies: np.ndarray) -> tuple[dict, dict]:
    """Visible world-0 shapes in the site's geom format (MuJoCo conventions: half sizes,
    capsule/cylinder along z, quat wxyz); meshes are pre-scaled and shared by source."""
    import newton

    kinds = {newton.GeoType.BOX: "box", newton.GeoType.SPHERE: "sphere",
             newton.GeoType.CAPSULE: "capsule", newton.GeoType.CYLINDER: "cylinder",
             newton.GeoType.PLANE: "plane", newton.GeoType.MESH: "mesh",
             newton.GeoType.CONVEX_MESH: "mesh"}
    slot = {int(b): i for i, b in enumerate(bodies)}
    gtype, flags = model.shape_type.numpy(), model.shape_flags.numpy()
    sbody, xform = model.shape_body.numpy(), model.shape_transform.numpy().astype(float)
    scale = model.shape_scale.numpy().astype(float)
    sworld = model.shape_world.numpy() if model.shape_world is not None else None
    color = model.shape_color.numpy() if getattr(model, "shape_color", None) is not None else None
    geoms, arrays, mesh_key = [], {}, {}
    for i in range(model.shape_count):
        kind = kinds.get(newton.GeoType(int(gtype[i])))
        b = int(sbody[i])
        if (kind is None or not flags[i] & newton.ShapeFlags.VISIBLE
                or (sworld is not None and sworld[i] > 0) or (b >= 0 and b not in slot)):
            continue
        p, q = xform[i, :3], xform[i, 3:]
        rgb = color[i].astype(float).tolist() if color is not None else [0.7, 0.7, 0.7]
        g = {"body": slot.get(b, -1), "type": kind, "size": scale[i].round(6).tolist(),
             "pos": p.round(6).tolist(), "quat": [q[3], q[0], q[1], q[2]],
             "rgba": [*rgb[:3], 1.0], "name": model.shape_label[i]}
        if kind == "plane":
            g["size"] = [scale[i, 0] / 2, scale[i, 1] / 2, 0.0]
        elif kind == "mesh":
            src = model.shape_source[i]
            key = (id(src), tuple(scale[i].round(9)))
            if key not in mesh_key:
                k = mesh_key[key] = str(len(mesh_key))
                vert = np.asarray(src.vertices, float) * scale[i]
                arrays[f"mesh_{k}_v"] = vert.astype(np.float32)
                arrays[f"mesh_{k}_f"] = np.asarray(src.indices, np.int32).reshape(-1, 3)
            g["mesh"] = mesh_key[key]
            g["size"] = [0.0, 0.0, 0.0]
        geoms.append(g)
    return {"geoms": geoms}, arrays


class _ContactRecorder:
    """Rigid contacts after every frame, with the solver's CONTACT_F forces (last substep).

    The examples call ``self.solver.step`` themselves, so the observable is passed by wrapping
    that method; a captured CUDA graph is re-captured so it includes the wrapper. Indices follow
    the trace convention: Newton body id + 1, 0 = world; force is on body b (shape 1's body)."""

    def __init__(self, example, model, bodies: np.ndarray):
        import newton

        self.example, self.rows = example, []
        self.shape_body = model.shape_body.numpy()
        self.track = {int(b) + 1: i for i, b in enumerate(bodies)}
        self.obs, self.note = None, "none"
        solver, buf = example.solver, getattr(example, "contacts", None)
        kind = newton.solvers.SolverBase.ObservableKind.CONTACT_F
        if buf is None or kind not in getattr(solver, "supported_observables", ()):
            self.note = f"none ({type(solver).__name__} does not expose CONTACT_F)"
            return
        try:
            self.obs = solver.observables([kind], contacts=buf)
        except Exception as exc:  # noqa: BLE001 - a solver without the observable records none
            self.note = f"none ({type(exc).__name__}: {exc})"[:200]
            return
        step, obs = solver.step, self.obs
        solver.step = lambda *a, **k: step(*a, **{**k, "observables": obs})
        if getattr(example, "graph", None) is not None and hasattr(example, "capture"):
            example.capture()
        self.note = "CONTACT_F (solved impulse / dt of each frame's last substep)"

    def record(self, frame: int, state) -> None:
        if self.obs is None:
            return
        c = self.example.contacts
        n = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
        if n == 0:
            return
        force = -self.obs.contact_f.numpy()[:n, :3].astype(float)
        live = np.flatnonzero(np.linalg.norm(force, axis=1) > 1e-6)
        if not len(live):
            return
        s0 = c.rigid_contact_shape0.numpy()[:n][live]
        s1 = c.rigid_contact_shape1.numpy()[:n][live]
        a, b = self.shape_body[s0] + 1, self.shape_body[s1] + 1
        bq = state.body_q.numpy().astype(float)

        def world(points, ids):
            out = points.copy()
            moving = ids > 0
            q = bq[ids[moving] - 1]
            out[moving] = q[:, :3] + _rotate(q[:, 3:], points[moving])
            return out

        w0 = world(c.rigid_contact_point0.numpy()[:n][live].astype(float), a)
        w1 = world(c.rigid_contact_point1.numpy()[:n][live].astype(float), b)
        normal = c.rigid_contact_normal.numpy()[:n][live].astype(float)
        self.rows.append((frame, a, b, 0.5 * (w0 + w1), force[live],
                          np.einsum("ij,ij->i", w1 - w0, normal)))

    def arrays(self, frames: int, n_bodies: int) -> dict:
        net = np.zeros((frames, n_bodies, 3))
        if not self.rows:
            e = np.zeros(0, int)
            return {"contact_net": net, "c_frame": e, "c_a": e, "c_b": e,
                    "c_pos": np.zeros((0, 3)), "c_force": np.zeros((0, 3)), "c_dist": np.zeros(0)}
        for frame, a, b, _, f, _ in self.rows:
            for i in range(len(f)):
                if int(b[i]) in self.track:
                    net[frame, self.track[int(b[i])]] += f[i]
                if int(a[i]) in self.track:
                    net[frame, self.track[int(a[i])]] -= f[i]
        cat = lambda k: np.concatenate([r[k] for r in self.rows])  # noqa: E731
        return {"contact_net": net,
                "c_frame": np.concatenate([np.full(len(r[1]), r[0]) for r in self.rows]),
                "c_a": cat(1), "c_b": cat(2), "c_pos": cat(3), "c_force": cat(4),
                "c_dist": cat(5)}


def _task_facts(example) -> dict:
    """The quantities each example's test_final thresholds, world 0, so margins are visible."""
    g = type(example).test_final.__globals__
    bq = example.state_0.body_q.numpy()
    if hasattr(example, "block_cloth_report"):  # franka_cloth_block
        entry = example.block_cloth_report()[0]
        block = np.asarray(entry["block"])
        top = g["TABLE_CENTER"][2] + g["TABLE_HALF"][2]
        return {
            "place_error_m": float(np.linalg.norm(block[:2] - np.asarray(example.place_xy))),
            "block_above_table_m": float(block[2] - g["BLOCK_HALF"] - top),
            "cloth_rebound_m": float(entry["cloth_min_z"] - example.loaded_cloth_min_z[0]),
            "limits": {"place_error_m": 0.02, "abs_block_above_table_m": 0.005,
                       "cloth_rebound_m": 0.01},
        }
    if getattr(example, "object_max_z", None) is not None:  # robot_panda_hydro
        obj, cup = bq[example.object_body_local], bq[example.cup_body_local]
        return {
            "object_lift_m": float(example.object_max_z[0] - example.object_pos[2]),
            "object_cup_offset_xy_m": float(np.linalg.norm(obj[:2] - cup[:2])),
            "object_above_cup_origin_m": float(obj[2] - cup[2]),
            "cup_up_z": float(1.0 - 2.0 * (cup[3] ** 2 + cup[4] ** 2)),
            "limits": {"object_lift_m": 0.15, "object_cup_offset_xy_m": 0.02,
                       "object_above_cup_origin_m": -0.05, "cup_up_z": 0.95},
        }
    return {}


def summarize() -> dict:
    """results/summary/steel_demos.json: task facts and Skild's episode facts per scene/preset."""
    from simbench.paths import SUMMARY
    from simbench.plans import SHELF

    out: dict = {}
    for r in SHELF:
        path = r.stem.with_suffix(".json")
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        ep = m.get("episode") or {}
        out.setdefault(r.scene, {"example": r.example, "source": m.get("source")})[r.preset] = {
            "status": m["status"], "error": m.get("error"), "solver": m.get("solver"),
            "test_final": m.get("test_final"), "test_error": m.get("test_error"),
            "task": m.get("task", {}), "capacity_error": m.get("capacity_error"),
            "penetration_peak_m": ep.get("penetration_peak_m"),
            "penetration_sustained_m": ep.get("penetration_sustained_m"),
            "penetration_p95_m": ep.get("penetration_p95_m"),
            "penetration_by_class_m": (ep.get("health") or {}).get("penetration_max_by_class"),
            "contact_count_max": ep.get("contact_count_max"),
            "frame_ms_median": m.get("frame_ms_median"),
            "frames": m.get("frames"), "frame_dt": m.get("frame_dt"), "substeps": m.get("substeps"),
            "preset_settings": m.get("preset_settings"),
            "packages": (m.get("environment") or {}).get("packages"),
            "gpu": ((m.get("environment") or {}).get("gpus") or [{}])[0].get("name"),
        }
    path = SUMMARY / "steel_demos.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _child(example: str, preset: str, stem: str, extra: list[str]) -> None:
    from common import cli, modes, presets

    path = cli.find(example)
    data = presets.read(path)
    presets.select(preset)
    loop = _Episode()
    argv = ["--viewer", "null", "--test", "--quiet", *cli.check_args(data, preset), *extra]
    modes.run_example(path, argv, loop)
    meta = {
        "schema": "simbench.trace.v1", "route": ROUTE, "source": "skild-ai/steel shelf",
        "example": example, "preset": preset, "argv": argv,
        "preset_settings": _jsonable(data.get(preset, {})),
        **loop.result["meta"], "environment": environment(ROUTE),
    }
    Trace(meta, loop.result["arrays"]).save(Path(stem))


def run(r: ShelfRun, timeout: int = 1800) -> dict:
    """One shelf run in a fresh interpreter (examples run as ``__main__`` and own process state)."""
    cmd = [sys.executable, "-m", "simbench.shelf", r.example, r.preset, str(r.stem), *r.args]
    r.stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return _failed(r, f"timed out after {timeout} s")
    if proc.returncode != 0:
        lines = [ln for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
        return _failed(r, (lines[-1] if lines else f"exit code {proc.returncode}")[:500])
    return json.loads(r.stem.with_suffix(".json").read_text())


def _failed(r: ShelfRun, error: str) -> dict:
    meta = {"schema": "simbench.trace.v1", "route": ROUTE, "example": r.example, "preset": r.preset,
            "status": "error", "error": error, "frames": 0, "environment": environment(ROUTE)}
    Trace(meta, {}).save(r.stem)
    return meta


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
