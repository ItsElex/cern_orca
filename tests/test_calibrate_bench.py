import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import motion_editor as editor
from hardware import calibrate_bench as cal

SHIFT = np.array([.008, -.006, 0.])


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = cal.rj.Cell()

    def test_rj45_cycle(self):
        nominal = cal.source('rj45')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cal.main(['--touch-off', 'rj45', '--offset-mm', '8', '-6', '0'], root)
            cal.main(['--retarget', 'rj45'], root, self.cell)
            corrected = json.loads((root / 'trajectories/calibrated/waypoints_rj45.json').read_text())
        for i, p in enumerate(nominal):
            self.assertEqual(p['hand'], corrected[i]['hand'])
            if i < 3 or i > 30:
                self.assertEqual(p, corrected[i])

        # Route the loose tail farther left for all three trials, before motion.
        reset = cal.rj.reset_workpiece

        def route(m, d):
            reset(m, d)
            d.joint("rj45_cab_z_6").qpos[0] -= np.radians(12)

        for run, delta, points in [('A', SHIFT * 0, nominal), ('B', SHIFT, nominal),
                                   ('C', SHIFT, corrected)]:
            # Compile the translated switch and free plug together. Metrics use the same origin.
            with patch.object(cal.rj, 'RJ45_ORIGIN', cal.rj.RJ45_ORIGIN + delta), patch.object(
                    cal.rj, 'reset_workpiece', route):
                cell = self.cell if run == 'A' else cal.rj.Cell()
                np.testing.assert_allclose(cell.model.body('rj45_switch').pos, cal.rj.RJ45_ORIGIN)
                latch = 0
                cable = [cell.model.body(f'rj45_cable_{i}').id for i in range(14)]
                radius, half = cell.model.geom('rj45_cable_0_col').size[:2]
                gap = np.inf
                for frame in editor.simulate(cell, cable, 'rj45', points):
                    # Shortest XY distance between the rotary centre and each cable segment.
                    x, y, _, w, a, b, c = np.asarray(frame['bodies']).T
                    start = np.column_stack((x, y)) - cal.bench.cell.ROTARY_XY
                    axis = np.column_stack((1 - 2*(b*b+c*c), 2*(a*b+w*c)))
                    t = -(start * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-12)
                    nearest = start + axis * np.clip(t, 0, 2*half)[:, None]
                    gap = min(gap, np.linalg.norm(nearest, axis=1).min()
                              - cal.bench.cell.ROTARY_R - radius)
                    latch = max(latch, frame['latch_deg'])
                self.assertGreaterEqual(gap, .085)
                passed = (latch > 10 and frame['peak_pull_mm'] > 35 and frame['reseated']
                          and abs(frame['pull_mm']) < 1)
                print(f"Run {run} {'PASS' if passed else 'FAIL'} latch={latch:.1f} "
                      f"clearance={gap*1000:.2f} mm peak={frame['peak_pull_mm']:.2f} mm final={frame['pull_mm']:.2f} mm", flush=True)
                self.assertEqual(bool(passed), run != 'B')

    def test_limits(self):
        for delta in ([.025, .025, 0], [np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                cal.offset(delta)
        self.assertEqual(cal.offset([.031, 0, 0], True)[0], .031)
        invalid = cal.source('rj45')
        invalid[0]['hand']['thumb_abd'] = np.radians(-17.6)
        with patch.object(cal, 'source', return_value=invalid):
            with self.assertRaisesRegex(ValueError, 'ROM_DEG'):
                cal.retarget(self.cell, 'rj45', SHIFT)
        with patch.object(self.cell, 'ik', side_effect=lambda d, p, r, seed: seed):
            with self.assertRaisesRegex(ValueError, 'residual'):
                cal.retarget(self.cell, 'rj45', SHIFT)

    def test_identity(self):
        for task in ('cut', 'screw', 'bottle', 'rj45'):
            self.assertEqual(cal.retarget(self.cell, task, np.zeros(3)), cal.source(task))

    def test_passive_probe(self):
        q = self.cell.home.copy()
        state = dict(q=q, qd=np.zeros(6), robot_mode=7, safety_mode=1)
        with patch.object(cal, 'read_rt_state', return_value=state) as read:
            for probe in (None, [0, 10, 100]):
                np.testing.assert_allclose(cal.capture(self.cell, q, 'mock', probe), 0, atol=1e-12)
            self.assertEqual(read.call_count, 6)
            state['qd'][2] = .1
            with self.assertRaisesRegex(ValueError, 'still'):
                cal.capture(self.cell, q, 'mock', None)

    def test_branch_flip(self):
        solve = self.cell.ik

        def flipped(*args):
            q = solve(*args)
            q[-1] -= np.sign(q[-1]) * 2 * np.pi
            return q

        with patch.object(self.cell, 'ik', side_effect=flipped):
            with self.assertRaisesRegex(ValueError, 'branch|Invalid UR5'):
                cal.retarget(self.cell, 'rj45', SHIFT)
