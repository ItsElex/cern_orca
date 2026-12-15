"""Offline RJ45 cycle and cable routing, independent of editor drafts."""
import unittest

import mujoco
import numpy as np

import motion_editor as editor


class RJ45Replay(unittest.TestCase):
    def test_cycle_and_cable(self):
        cell = editor.rj45_workshop.Cell()
        scene, _ = editor.build_scene(cell)
        points = editor.read_task('rj45')['original']
        editor.validate(points, cell.uhand)
        cable = [cell.model.body(f'rj45_cable_{i}').id for i in range(14)]
        radius, half_length = cell.model.geom('rj45_cable_0_col').size[:2]

        def clearance(poses):
            # Project the rotary centre onto each capsule's centreline in XY.
            x, y, _, w, a, b, c = np.asarray(poses).T
            start = np.column_stack((x, y)) - editor.bench.cell.ROTARY_XY
            axis = np.column_stack((1 - 2*(b*b+c*c), 2*(a*b+w*c)))
            distance = -(start*axis).sum(1) / np.maximum((axis*axis).sum(1), 1e-12)
            nearest = start + axis * np.clip(distance, 0, 2*half_length)[:, None]
            return np.linalg.norm(nearest, axis=1).min() - editor.bench.cell.ROTARY_R - radius

        data = mujoco.MjData(cell.model)
        mujoco.mj_forward(cell.model, data)
        gap = clearance(np.column_stack((data.xpos[cable], data.xquat[cable])))
        initial = [scene['bodies'][i] for i in cable]
        gap = min(gap, clearance([b['xyz'] + b['quat'] for b in initial]))
        peak_latch = 0
        for frame in editor.simulate(cell, cable, 'rj45', points):
            gap = min(gap, clearance(frame['bodies']))
            peak_latch = max(peak_latch, frame['latch_deg'])
            if frame['t'] < .1:
                self.assertFalse(frame['reseated'])
        self.assertGreaterEqual(gap, .085)
        self.assertGreater(peak_latch, 10)
        self.assertGreater(frame['peak_pull_mm'], 35)
        self.assertTrue(frame['reseated'], frame['info'])
        self.assertLess(abs(frame['pull_mm']), 1)
