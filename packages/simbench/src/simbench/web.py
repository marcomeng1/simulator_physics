"""Export compact replay data and summaries for the static site in `web/`.

Run on the MuJoCo 4.0 route (`make web`): geometry comes from the compiled scene
MJCF, trajectories from `results/raw`, tables from `results/summary`.

Binary arrays are base64 little-endian int16 with a per-array scale, so a replay is
`value = int16 * scale`. Positions use 0.05 mm, quaternions 1/32767, forces 0.01 N.
Meshes are shared by all replays in `meshes.json`, keyed by content hash, with a
per-mesh vertex scale.
"""

import base64
import hashlib
import json
import shutil

import numpy as np

from simbench.paths import CARTWHEEL, REPO, SUMMARY
from simbench.plans import PLANS, PRIMARY, SHELF
from simbench.reference import BUNDLES, ENGINE_LABELS, article_traces
from simbench.report import ARTICLE_VARIANTS, HEADLINE, ROUTE_ORDER, _load
from simbench.scenes import make
from simbench.trace import Trace

WEB = REPO / "web"
DATA = WEB / "data"
MAX_FRAMES = 700
MAX_FACES = 40000
POS_SCALE, QUAT_SCALE, FORCE_SCALE = 5e-5, 1 / 32767, 0.01
# Per-contact forces need a finer scale than net body force: hydroelastic patches are mN each.
CONTACT_FORCE_SCALE = 1e-4
# Drop far zero-force proximity reports (Newton's mesh contact buffer can list thousands).
CONTACT_IDLE_DIST = 0.003
# MPM terrain replays: surface particles per snapshot, point size (three.js attenuated
# units, about 5 px at 5 m in a 900 px viewport) and colour.
MAX_PARTICLES = 12000
PARTICLE_SIZE = 0.05
PARTICLE_RGBA = {"sand": [0.70, 0.56, 0.36, 1.0], "mud": [0.30, 0.21, 0.13, 1.0]}

ROUTE_LABELS = {"mujoco311": "MuJoCo 3.11 CPU", "mujoco4": "MuJoCo 4.0 CPU",
                "mjwarp4": "MuJoCo-Warp 4.0", "newton": "Newton 1.7",
                "newton-hydro": "Newton 1.7 hydro", "newton-steel": "Newton Steel",
                "newton-steel-compliant": "Newton Steel compliant hydro",
                "newton-mujoco": "Newton MuJoCo solver (Skild fork)",
                "genesis": "Genesis 1.4.7",
                **{f"article:{k}": v for k, v in ENGINE_LABELS.items()},
                **{f"article:{k}#2": v.replace("(article)", "(article, repeat 2)")
                   for k, v in ENGINE_LABELS.items()}}

# Replays shown on the site: primary variants plus the informative contrasts.
# Insertion hydroelastic Newton runs live in <variant>-hydro folders and are merged
# into each replay as route "newton-hydro" (not listed as separate scene entries).
# Continuum soft-insertion (FEM / flex peg) is its own deformable scene, not a panel
# on rigid peg-insertion.
EXTRA_VARIANTS = {"stack": ["dt1ms-offset24mm"], "push": ["dt1ms-w80mm"],
                  "grasp": ["dt1ms-offset8mm"],
                  "insertion": ["dt1ms-c100-tilted-guided", "dt1ms-c100-offset",
                                "dt1ms-c500-aligned"],
                  "soft-insertion": ["dt1ms-fem-bore", "dt0.05ms-flex-peg",
                                     "dt0.05ms-flex-peg-y0.05"],
                  "ball-compress": ["dt0.05ms-y0.03"],
                  "ball-grasp": ["dt0.05ms-e2N", "dt0.05ms-e1N-stiff", "dt0.05ms-e2N-y0.03",
                                 "dt0.05ms-e1N", "dt0.05ms-e1.1N"],
                  "hinge-plastic": ["dt1ms-elastic"],
                  # PRIMARY is dt16ms-v2 (official-style large step). Companions are other
                  # hard cases; mujoco4 runs each with SPECULATIVE baked into that route.
                  "card-catch": ["dt1ms-v3", "dt1ms-v10", "dt8ms-v2"],
                  "tumble": ["dt10ms-rk4", "dt2ms-euler"], "sheet": ["dt0.1ms-elastic"],
                  "g1-walk": [f"dt2ms-{t}-basketball"
                              for t in ("glass", "sand", "mud", "sponge", "sand-mpm",
                                        "mud-mpm")]}
# Scenes from contact-free to contact-rich; the site's replay list and scenario ladder.
LADDER = [("No contact", ["hinge", "tumble", "panda-effort", "panda-tracking"]),
          ("One body on a surface", ["slide", "drop", "card-catch"]),
          ("Multi-body impacts", ["collision-chain"]),
          ("Grasping and stacking", ["grasp", "stack"]),
          ("Multi-object manipulation", ["push", "insertion"]),
          ("Crowded", ["sweep"]),
          ("Deformable", ["ball-compress", "ball-grasp", "soft-insertion", "cloth-fold"]),
          ("Elasto-plastic (new in 4.0)", ["hinge-plastic", "sheet"]),
          ("Legged locomotion", ["g1-walk"])]
TITLES = {"slide": "Sliding block", "drop": "Drop and settle", "hinge": "Hinged link",
          "hinge-plastic": "Plastic hinge spring",
          "collision-chain": "Collision chain", "panda-effort": "Panda open-loop effort",
          "panda-tracking": "Panda joint tracking", "grasp": "Grasp and lift",
          "stack": "Stacking", "push": "Channel push", "sweep": "Crowded sweep",
          "insertion": "Peg insertion", "soft-insertion": "Soft peg / bore insertion",
          "cloth-fold": "Dual-Franka cloth fold",
          "ball-compress": "Ball compression",
          "ball-grasp": "Soft-ball grasp", "card-catch": "Thin card catch",
          "tumble": "Tumbling T-handle", "sheet": "Plastic sheet bend",
          "g1-walk": "Cartwheel G1 basketball_shot",
          "pen-cup": "Pen into cup (Skild Steel demo)",
          "cloth-hammock": "Block off a cloth hammock (Skild Steel demo)"}
# Skild's demos: each preset is an engine in one replay. Both run on Skild's Newton fork.
SHELF_VARIANT = "steel-demo"
SHELF_ROUTE = {"steel": "newton-steel", "steel_vbd": "newton-steel",
               "mujoco": "newton-mujoco", "mujoco_vbd": "newton-mujoco"}


def _b64(a: np.ndarray, scale: float) -> str:
    q = np.clip(np.round(np.asarray(a, dtype=float) / scale), -32767, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode()


def _b64f(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def _overrides(scene: str, variant: str) -> dict:
    for p in PLANS.values():
        for r in p:
            if r.scene == scene and r.variant == variant:
                return r.overrides
    raise KeyError(f"{scene}/{variant}")


def decimate(vert: np.ndarray, face: np.ndarray, max_faces: int = MAX_FACES):
    """Vertex clustering on a grid, coarsened until at most `max_faces` remain."""
    if len(face) <= max_faces:
        return vert, face
    src_vert, src_face = vert, face
    cells = 400
    while len(face) > max_faces and cells >= 8:
        vert, face = src_vert, src_face
        lo, hi = vert.min(axis=0), vert.max(axis=0)
        key = np.floor((vert - lo) / ((hi - lo).max() / cells + 1e-12)).astype(np.int64)
        _, cluster, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        cluster = cluster.ravel()
        merged = np.zeros((len(counts), 3))
        np.add.at(merged, cluster, vert)
        f = cluster[face]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]
        vert, face = merged / counts[:, None], f[np.sort(keep)]
        cells = int(cells * 0.85)
    return vert, face


def _mesh(m, mid: int, meshes: dict) -> str:
    """Content-addressed mesh entry in `meshes` (shared by all replays); returns its key."""
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    return _mesh_entry(m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn], meshes)


def _mesh_entry(vert: np.ndarray, face: np.ndarray, meshes: dict) -> str:
    vert, face = decimate(np.asarray(vert, float), np.asarray(face))
    vert, face = vert.ravel(), face.ravel()
    face = face.astype("<u2" if len(vert) // 3 < 65536 else "<u4")
    key = hashlib.sha1(vert.tobytes() + face.tobytes()).hexdigest()[:12]
    if key not in meshes:
        scale = float(np.abs(vert).max()) / 32767 or 1.0
        meshes[key] = {"vert": _b64(vert, scale), "scale": scale,
                       "face": base64.b64encode(face.tobytes()).decode(),
                       "index_bytes": face.itemsize}
    return key


def geometry(scene_name: str, overrides: dict, meshes: dict) -> dict:
    """Bodies and their visual/colliding geoms from the compiled MuJoCo model."""
    import mujoco

    scene = make(scene_name, **overrides)
    m = mujoco.MjModel.from_xml_path(str(scene.mjcf_path()))
    tracked = {m.body(n).id: i for i, n in enumerate(scene.bodies)}
    types = {int(v): k.replace("mjGEOM_", "").lower() for k, v in
             vars(mujoco.mjtGeom).items() if k.startswith("mjGEOM_")}
    geoms = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        # Group 3 is collision-only (capsules under visual meshes); skip so the viewer
        # shows Cartwheel/Menagerie visuals instead of green collision proxies.
        if m.geom_group[g] == 3:
            continue
        if b != 0 and b not in tracked:
            continue
        rgba = m.geom_rgba[g]
        if m.geom_matid[g] >= 0:
            rgba = m.mat_rgba[m.geom_matid[g]]
        geom = {"body": tracked.get(b, -1), "type": types[int(m.geom_type[g])],
                "size": m.geom_size[g].round(6).tolist(), "pos": m.geom_pos[g].round(6).tolist(),
                "quat": m.geom_quat[g].round(6).tolist(), "rgba": rgba.round(3).tolist(),
                "name": m.geom(g).name}
        mid = int(m.geom_dataid[g])
        if geom["type"] == "mesh" and mid >= 0:
            geom["mesh"] = _mesh(m, mid, meshes)
        geoms.append(geom)
    out = {"bodies": scene.bodies, "joints": scene.joints, "geoms": geoms, "dt": scene.dt,
           "duration": scene.duration, "params": _jsonable(scene.params)}
    if m.nflex:  # deformable surface drawn from its vertex bodies' positions
        prefix = scene.params.get("flex_prefix", "ball_")
        out["flex"] = {"bodies": [i for i, b in enumerate(scene.bodies) if b.startswith(prefix)],
                       "faces": scene.params["faces"], "rgba": m.flex_rgba[0].round(3).tolist()}
    return out


def _jsonable(value):
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                 else str(o)))


def replay(tr: Trace, bodies: list[str], stride: int) -> dict:
    """Downsampled poses, COM, net contact forces, joints and per-contact arrows."""
    idx = [tr.body(b) if b in tr.bodies else None for b in bodies]
    k = np.arange(0, len(tr.t), stride)
    # Keep frames that carry contact force so brief yellow dots survive stride — but
    # continuum flex contacts every step, so subsample hot frames to a budget.
    if "c_frame" in tr.arrays and len(tr.c_frame):
        hot = np.unique(tr.c_frame[np.linalg.norm(tr.c_force, axis=1) > 1e-6])
        if len(hot):
            budget = max(MAX_FRAMES, len(k) * 2)
            if len(hot) > budget:
                hot = hot[::int(np.ceil(len(hot) / budget))]
            k = np.unique(np.concatenate([k, hot]))
    nb = len(bodies)

    def gather(arr, width):
        out = np.zeros((len(k), nb, width))
        for j, i in enumerate(idx):
            if i is not None:
                out[:, j] = arr[k, i]
        return out

    out = {"t": _b64f(tr.t[k]), "frames": len(k),
           "pos": _b64(gather(tr.pos, 3), POS_SCALE),
           "quat": _b64(gather(tr.quat, 4), QUAT_SCALE),
           "com": _b64(gather(tr.com, 3), POS_SCALE),
           "force": _b64(gather(tr.contact_net, 3), FORCE_SCALE)}
    if tr.arrays.get("q") is not None and tr.q.size:
        out["q"] = _b64f(tr.q[k].ravel())
        out["nq"] = int(tr.q.shape[1])
    if "c_frame" in tr.arrays and len(tr.c_frame):
        sel = np.isin(tr.c_frame, k)
        mag = np.linalg.norm(tr.c_force[sel], axis=1)
        dist = tr.c_dist[sel] if "c_dist" in tr.arrays else np.zeros(int(sel.sum()))
        keep = (mag > 1e-6) | (dist < CONTACT_IDLE_DIST)
        frame = np.searchsorted(k, tr.c_frame[sel][keep])
        out["contacts"] = {"count": np.bincount(frame, minlength=len(k)).tolist(),
                           "pos": _b64(tr.c_pos[sel][keep], POS_SCALE),
                           "force": _b64(tr.c_force[sel][keep], CONTACT_FORCE_SCALE)}
    if "p_pos_mm" in tr.arrays:  # MPM terrain: surface-particle snapshots, int16 mm
        n = tr.p_pos_mm.shape[1]
        snaps = tr.p_pos_mm[:, np.linspace(0, n - 1, min(n, MAX_PARTICLES)).astype(int)]
        material = (tr.meta.get("settings") or {}).get("granular")
        out["particles"] = {"t": _b64f(tr.p_time), "count": int(snaps.shape[1]),
                            "pos": base64.b64encode(snaps.astype("<i2").tobytes()).decode(),
                            "rgba": PARTICLE_RGBA.get(material, [0.8, 0.7, 0.5, 1.0]),
                            "size": PARTICLE_SIZE}
        if "p_height_mm" in tr.arrays:  # bed surface: frames x nx x ny cells, int16 mm
            from simbench import granular

            h = tr.p_height_mm
            out["particles"]["surface"] = {
                "nx": int(h.shape[1]), "ny": int(h.shape[2]), "cell": granular.CELL,
                "lo": list(granular.BED_LO[:2]),
                "h": base64.b64encode(h.astype("<i2").tobytes()).decode()}
    # Per-route solver / cloth stack (replay page fair-comparison notes).
    if tr.meta.get("settings"):
        out["settings"] = _jsonable(tr.meta["settings"])
    if tr.meta.get("notes"):
        out["notes"] = list(tr.meta["notes"])
    return out


def export_scene(scene: str, variant: str, meshes: dict, article: bool = True) -> dict | None:
    overrides = _overrides(scene, variant)
    geo = geometry(scene, overrides, meshes)
    routes = {}
    for route in ROUTE_ORDER:
        tr = _load(scene, variant, route)
        # An overload stop is a task outcome (insertion), so its trace up to the stop is shown.
        if tr is not None and tr.meta["status"] in ("ok", "overload_stop") and len(tr.t):
            stride = max(1, int(np.ceil(len(tr.t) / MAX_FRAMES)))
            routes[route] = replay(tr, geo["bodies"], stride)
        # Companion hydroelastic traces (same MJCF, SDF patches) as extra panels: Newton's
        # MuJoCo solver, and Steel with Skild's compliant-contact preset.
        if route in ("newton", "newton-steel"):
            hydro = _load(scene, f"{variant}-hydro", route)
            if hydro is not None and hydro.meta["status"] == "ok":
                stride = max(1, int(np.ceil(len(hydro.t) / MAX_FRAMES)))
                name = "newton-hydro" if route == "newton" else "newton-steel-compliant"
                routes[name] = replay(hydro, geo["bodies"], stride)
    bundle = (BUNDLES.get(scene) if PRIMARY.get(scene) == variant
              else ARTICLE_VARIANTS.get(f"{scene}/{variant}"))
    if bundle and article:
        for tr in article_traces(scene, bundle).values():
            stride = max(1, int(np.ceil(len(tr.t) / MAX_FRAMES)))
            routes[tr.meta["route"]] = replay(tr, geo["bodies"], stride)
    if not routes:
        return None
    # Soft-shell scenes: stamp per-route cloth model labels even on older traces.
    engines = (geo.get("params") or {}).get("method", {}).get("engines") or {}
    soft = scene == "cloth-fold"
    for name, blob in routes.items():
        settings = dict(blob.get("settings") or {})
        key = name.replace("-hydro", "")
        if soft and key in ("mujoco4", "mjwarp4"):
            settings.setdefault("cloth_model", "2D flex")
            settings.setdefault("cloth_solver", "MuJoCo flex elasticity" if key == "mujoco4"
                                else "MuJoCo-Warp flex elasticity")
            settings.setdefault("robot_drive", "kinematic-tape")
        elif soft and key == "newton":
            settings.setdefault("cloth_model", settings.pop("cloth", None) or "SolverVBD")
            settings.setdefault("cloth_solver", "newton.solvers.SolverVBD")
            settings.setdefault("robot_drive", settings.pop("robot", None) or "kinematic-tape")
        elif soft and key == "genesis":
            settings.setdefault("cloth_model", settings.pop("cloth", None) or "PBD.Cloth")
            settings.setdefault("cloth_solver", "genesis PBDSolver")
            settings.setdefault("robot_drive", "kinematic-tape")
        if engines.get(key):
            settings.setdefault("cloth_stack", engines[key])
        blob["settings"] = settings
    return {"scene": scene, "variant": variant, "title": TITLES[scene], **geo,
            "routes": routes, "scales": {
                "pos": POS_SCALE, "quat": QUAT_SCALE, "force": FORCE_SCALE,
                "contact_force": CONTACT_FORCE_SCALE}}


def export_shelf(scene: str, meshes: dict) -> dict | None:
    """One replay of a Skild Steel demo: its presets as engines, geometry from the Newton model."""
    routes, geo = {}, None
    for r in (r for r in SHELF if r.scene == scene):
        if not r.stem.with_suffix(".npz").exists():
            continue
        tr = Trace.load(r.stem)
        if tr.meta.get("status") != "ok" or "geometry" not in tr.meta:
            continue
        if geo is None:
            g = tr.meta["geometry"]
            geoms = [{**x, "mesh": _mesh_entry(tr.arrays[f"mesh_{x['mesh']}_v"],
                                               tr.arrays[f"mesh_{x['mesh']}_f"], meshes)}
                     if "mesh" in x else x for x in g["geoms"]]
            geo = {"bodies": tr.bodies, "joints": [], "geoms": geoms, "dt": tr.meta["frame_dt"],
                   "duration": float(tr.t[-1]), "params": {"example": r.example}}
            if "flex" in g:
                geo["flex"] = g["flex"]
        stride = max(1, int(np.ceil(len(tr.t) / MAX_FRAMES)))
        blob = replay(tr, geo["bodies"], stride)
        blob["settings"] = {"example": r.example, "preset": r.preset, "solver": tr.meta["solver"],
                            "contact_forces": tr.meta.get("contact_forces"),
                            **_jsonable(tr.meta.get("preset_settings") or {})}
        routes[SHELF_ROUTE[r.preset]] = blob
    if not routes:
        return None
    return {"scene": scene, "variant": SHELF_VARIANT, "title": TITLES[scene], **geo,
            "routes": routes, "scales": {
                "pos": POS_SCALE, "quat": QUAT_SCALE, "force": FORCE_SCALE,
                "contact_force": CONTACT_FORCE_SCALE}}


def ladder() -> list[dict]:
    """Contact load of each scene's primary variant on MuJoCo 4.0 (native contacts)."""
    out = []
    for group, scenes in LADDER:
        for scene in scenes:
            tr = _load(scene, PRIMARY[scene], "mujoco4")
            if tr is None or not tr.meta["frames"]:
                continue
            counts = (np.bincount(tr.c_frame, minlength=len(tr.t))
                      if "c_frame" in tr.arrays and len(tr.c_frame) else np.zeros(1))
            out.append({"group": group, "scene": scene, "title": TITLES[scene],
                        "variant": PRIMARY[scene], "bodies": len(tr.bodies),
                        "mean_contacts": float(counts.mean()), "peak_contacts": int(counts.max())})
    return out


def export(public: bool = False) -> None:
    """Write web/data. `public` leaves out the article's own traces, which are © Manda Robotics."""
    if (DATA / "replays").exists():
        shutil.rmtree(DATA / "replays")
    (DATA / "replays").mkdir(parents=True)
    index, meshes = [], {}
    for scene, primary in PRIMARY.items():
        for variant in [primary, *EXTRA_VARIANTS.get(scene, [])]:
            data = export_scene(scene, variant, meshes, article=not public)
            if data is None:
                continue
            name = f"{scene}--{variant}.json"
            (DATA / "replays" / name).write_text(json.dumps(data, separators=(",", ":")))
            index.append({"file": name, "scene": scene, "variant": variant,
                          "title": TITLES[scene], "routes": list(data["routes"]),
                          "primary": variant == primary})
            size = (DATA / "replays" / name).stat().st_size / 1e6
            print(f"replays/{name}: {len(data['routes'])} routes, {size:.2f} MB", flush=True)
    for scene in dict.fromkeys(r.scene for r in SHELF):
        data = export_shelf(scene, meshes)
        if data is None:
            continue
        name = f"{scene}--{SHELF_VARIANT}.json"
        (DATA / "replays" / name).write_text(json.dumps(data, separators=(",", ":")))
        index.append({"file": name, "scene": scene, "variant": SHELF_VARIANT,
                      "title": TITLES[scene], "routes": list(data["routes"]), "primary": True})
        size = (DATA / "replays" / name).stat().st_size / 1e6
        print(f"replays/{name}: {len(data['routes'])} routes, {size:.2f} MB", flush=True)
    (DATA / "meshes.json").write_text(json.dumps(meshes, separators=(",", ":")))
    if (DATA / "steel").exists():
        shutil.rmtree(DATA / "steel")
    summaries = {}
    for path in sorted(SUMMARY.rglob("*.json")):
        key = path.relative_to(SUMMARY).with_suffix("").as_posix()
        if key.startswith("audit/") and not key.endswith("/compare"):
            continue
        summaries[key] = json.loads(path.read_text())
    (DATA / "summary.json").write_text(json.dumps(summaries, separators=(",", ":")))
    import time

    (DATA / "index.json").write_text(json.dumps(
        {"replays": index, "routes": ROUTE_LABELS,
         "route_order": [*ROUTE_ORDER[:ROUTE_ORDER.index("newton") + 1], "newton-hydro",
                         "newton-steel", "newton-steel-compliant", "newton-mujoco",
                         *[r for r in ROUTE_ORDER[ROUTE_ORDER.index("newton") + 1:]
                           if r != "newton-steel"]],
         "headline": HEADLINE, "ladder": ladder(),
         "ladder_groups": [*LADDER, ("Newton Steel demos (Skild)",
                                     list(dict.fromkeys(r.scene for r in SHELF)))],
         "public": public, "build": int(time.time())}, indent=1))
    for licence, name in ((REPO / "assets" / "menagerie" / "franka_emika_panda" / "LICENSE",
                           "PANDA-LICENSE"),
                          (CARTWHEEL / "LICENSE", "CARTWHEEL-LICENSE"),
                          (CARTWHEEL / "NOTICE", "CARTWHEEL-NOTICE"),
                          (CARTWHEEL / "g1" / "model" / "LICENSE", "G1-MODEL-LICENSE")):
        if licence.exists():
            shutil.copy(licence, DATA / name)
    print(f"wrote {DATA.relative_to(REPO)} ({len(index)} replays, {len(summaries)} summaries)")
