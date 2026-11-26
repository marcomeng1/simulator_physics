"""Particle terrain bed shared by the MPM routes (Newton implicit MPM, Genesis MPM).

The bed is a box of particles on the rigid floor, inside sandbox walls. The robot stands on
the floor through the bed and pushes particles aside without feeling them (one-way
coupling, as in Newton's
``mpm_anymal`` example), so the measured outcome is the bed's response: footprint depth,
disturbed area and displaced mass. Engines get the same bed, spacing and density; the
constitutive models are each engine's own (listed per material in ``MATERIALS``).
"""

from __future__ import annotations

import numpy as np

# Covers the basketball_shot footprint (root x 0.14..1.91 m, y -0.54..1.69 m) plus a foot.
BED_LO = (-0.6, -1.1, 0.0)
BED_HI = (2.6, 2.3, 0.10)
SPACING = 0.01  # particle spacing [m]: 3 particles per 3 cm voxel
# Sandbox walls just outside the bed (half thickness and half height [m]).
WALL_THICKNESS = 0.01
WALL_HEIGHT = 0.07
DENSITY = {"sand": 1600.0, "mud": 1800.0}
# Robot links that touch the particles (feet and shins); the rest pass through.
COLLIDE_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link",
                 "left_knee_link", "right_knee_link")

MATERIALS = {
    "sand": {
        "newton": {"friction": 0.68, "yield_pressure": 1e10, "tensile_yield_ratio": 0.0,
                   "yield_stress": 0.0, "viscosity": 0.0, "hardening": 0.0},
        "genesis": {"model": "MPM.Sand", "E": 1e6, "nu": 0.2, "friction_angle": 34.0},
        "note": "cohesionless Drucker-Prager, friction angle 34°",
    },
    "mud": {
        "newton": {"friction": 0.0, "yield_pressure": 1e10, "tensile_yield_ratio": 1.0,
                   "yield_stress": 300.0, "viscosity": 100.0, "hardening": 0.0},
        "genesis": {"model": "MPM.ElastoPlastic", "E": 2e5, "nu": 0.3,
                    "von_mises_yield_stress": 300.0},
        "note": "viscoplastic, yield stress 300 Pa (Newton: + viscosity 100 Pa·s)",
    },
}

# Replay: a fixed sample of surface particles and the CELL heightmap every SNAP_DT, both
# stored as int16 millimetres.
SNAP_DT = 0.1
SNAP_COUNT = 20000
SURFACE_BAND = 0.03  # sample from the top 3 cm of the bed
# Heightmap cell for the bed metrics.
CELL = 0.02


def grid_shape() -> tuple[int, int, int]:
    lo, hi = np.asarray(BED_LO), np.asarray(BED_HI)
    return tuple(int(n) for n in np.round((hi - lo) / SPACING))


def spawn(seed: int = 0) -> np.ndarray:
    """Particle centres: a cell-centred grid with ±25% spacing jitter (deterministic)."""
    nx, ny, nz = grid_shape()
    lo = np.asarray(BED_LO)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    pos = lo + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * SPACING
    rng = np.random.default_rng(seed)
    pos += rng.uniform(-0.25, 0.25, pos.shape) * SPACING
    return pos.astype(np.float32)


def particle_mass(material: str) -> float:
    return DENSITY[material] * SPACING ** 3


def snapshot_ids(pos0: np.ndarray, seed: int = 0) -> np.ndarray:
    top = np.flatnonzero(pos0[:, 2] > BED_HI[2] - SURFACE_BAND)
    rng = np.random.default_rng(seed + 1)
    return np.sort(rng.choice(top, size=min(SNAP_COUNT, len(top)), replace=False))


def heightmap(pos: np.ndarray) -> np.ndarray:
    """Top particle height per CELL column over the bed footprint (NaN where empty)."""
    lo, hi = np.asarray(BED_LO), np.asarray(BED_HI)
    n = np.ceil((hi[:2] - lo[:2]) / CELL).astype(int)
    ij = np.floor((pos[:, :2] - lo[:2]) / CELL).astype(int)
    keep = np.all((ij >= 0) & (ij < n), axis=1)
    h = np.full(n[0] * n[1], -np.inf)
    np.maximum.at(h, ij[keep, 0] * n[1] + ij[keep, 1], pos[keep, 2])
    h[~np.isfinite(h)] = np.nan
    return h.reshape(n)


def bed_metrics(pos0: np.ndarray, pos: np.ndarray, settled: np.ndarray | None = None) -> dict:
    """Footprint and disturbance of the bed at the end of the run.

    `settled` is the bed after the first snapshot interval (gravity compaction before the
    robot has moved much); depth is measured against the median settled surface.
    """
    ref_pos = pos0 if settled is None else settled
    h = heightmap(pos)
    # Ignore one cell row along the bed edges (free sides slump outward).
    inner = h[2:-2, 2:-2]
    ref = float(np.nanmedian(heightmap(ref_pos)[2:-2, 2:-2]))
    dev = inner - ref
    horiz = np.linalg.norm(pos[:, :2] - pos0[:, :2], axis=1)
    lo, hi = np.asarray(BED_LO), np.asarray(BED_HI)
    margin = 0.5
    outside = np.any((pos < lo - margin) | (pos > hi + margin), axis=1)
    return {
        "bed_surface_m": ref,
        "footprint_depth_m": float(-np.nanmin(dev)),
        "pileup_height_m": float(np.nanmax(dev)),
        "disturbed_area_m2": float(np.sum(np.abs(dev) > 0.01) * CELL ** 2),
        "displaced_fraction": float(np.mean(horiz > 0.01)),
        "below_floor": int(np.sum(pos[:, 2] < -0.02)),
        "escaped": int(np.sum(outside)),
        "finite": bool(np.all(np.isfinite(pos))),
    }


class Recorder:
    """Particle snapshots for the replay and end-of-run bed metrics."""

    def __init__(self, pos0: np.ndarray, dt: float, seed: int = 0):
        self.pos0 = pos0.astype(np.float32)
        self.ids = snapshot_ids(self.pos0, seed)
        self.every = max(1, int(round(SNAP_DT / dt)))
        self.times: list[float] = []
        self.snaps: list[np.ndarray] = []
        self.heights: list[np.ndarray] = []
        self.settled: np.ndarray | None = None
        self.last: np.ndarray | None = None

    def due(self, k: int) -> bool:
        return k % self.every == 0

    def record(self, t: float, pos: np.ndarray) -> None:
        self.times.append(t)
        mm = np.clip(np.round(pos[self.ids] * 1000.0), -32768, 32767)
        self.snaps.append(mm.astype(np.int16))
        # Bed surface from every particle (empty cells are bare floor).
        h = np.nan_to_num(heightmap(pos), nan=0.0)
        self.heights.append(np.clip(np.round(h * 1000.0), 0, 32767).astype(np.int16))
        if self.settled is None and t >= SNAP_DT - 1e-9:
            self.settled = pos.astype(np.float32).copy()
        self.last = pos

    def arrays(self) -> dict:
        if not self.snaps:
            return {}
        return {"p_time": np.asarray(self.times, np.float32),
                "p_ids": self.ids.astype(np.int32),
                "p_pos_mm": np.stack(self.snaps),
                "p_height_mm": np.stack(self.heights)}

    def report(self, pos: np.ndarray) -> dict:
        return {"particles": int(len(self.pos0)), "snapshot_particles": int(len(self.ids)),
                **bed_metrics(self.pos0, pos, self.settled)}
