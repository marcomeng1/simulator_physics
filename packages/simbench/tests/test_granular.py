import numpy as np
from simbench import granular as gr


def test_spawn_fills_bed():
    pos = gr.spawn(0)
    assert len(pos) == np.prod(gr.grid_shape())
    assert np.all(pos >= np.asarray(gr.BED_LO)) and np.all(pos <= np.asarray(gr.BED_HI))
    np.testing.assert_array_equal(pos, gr.spawn(0))


def test_bed_metrics_untouched_and_footprint():
    pos0 = gr.spawn(0)
    still = gr.bed_metrics(pos0, pos0)
    assert still["footprint_depth_m"] < 0.01 and still["disturbed_area_m2"] == 0.0
    assert still["displaced_fraction"] == 0.0 and still["escaped"] == 0

    # Press a 10 cm x 20 cm foot 4 cm into the middle of the bed.
    pos = pos0.copy()
    foot = (np.abs(pos[:, 0] - 1.0) < 0.05) & (np.abs(pos[:, 1] - 0.6) < 0.1)
    pos[foot & (pos[:, 2] > 0.06), 2] -= 0.04
    pressed = gr.bed_metrics(pos0, pos)
    assert 0.03 < pressed["footprint_depth_m"] < 0.05
    assert 0.01 < pressed["disturbed_area_m2"] < 0.04


def test_recorder_snapshots_are_int16_mm():
    pos0 = gr.spawn(0)
    rec = gr.Recorder(pos0, dt=0.002)
    assert rec.every == 50 and len(rec.ids) == gr.SNAP_COUNT
    rec.record(0.0, pos0)
    a = rec.arrays()
    assert a["p_pos_mm"].dtype == np.int16 and a["p_pos_mm"].shape == (1, gr.SNAP_COUNT, 3)
    np.testing.assert_allclose(a["p_pos_mm"][0] / 1000, pos0[rec.ids], atol=6e-4)
