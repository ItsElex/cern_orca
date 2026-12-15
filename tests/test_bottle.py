"""Regression for the offline profile, independent of the user's saved drafts."""
import math
import unittest

import motion_editor as editor


class BottleReplay(unittest.TestCase):
    def test_full_cycle(self):
        cell = editor.rj45_workshop.Cell()
        model = cell.model
        points = editor.read_task('bottle')['original']
        editor.validate(points, cell.uhand)
        for p in points:
            for joint, value in p['hand'].items():
                lo, hi = model.joint('orca_right_' + joint).range
                self.assertTrue(lo <= value <= hi, (p['name'], joint, value))
        body = model.body('canister_body').id
        release, separation = None, 0.
        for frame in editor.simulate(cell, [body], 'bottle', points):
            if frame['thread'] == 'Detached':
                if release is None:
                    release = frame['turn_deg']
                separation = max(separation, frame['cap_to_neck_mm'])
        self.assertIsNotNone(release)
        self.assertGreaterEqual(release, 360)
        self.assertGreaterEqual(separation, 25)
        self.assertEqual(frame['thread'], 'Reseated')
        self.assertLessEqual(abs(frame['turn_deg']), 35)
        x, y, z, _, qx, qy, _ = frame['bodies'][0]
        self.assertGreater(1 - 2*(qx*qx + qy*qy), math.cos(math.radians(12)))
        self.assertAlmostEqual(z, model.body(body).pos[2], delta=.005)
