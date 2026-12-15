"""Offline editor checks. All writes go to a temporary directory."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion_editor as editor


class MotionEditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = editor.rj45_workshop.Cell()
        cls.scene, cls.geometry = editor.build_scene(cls.cell)
        cls.hand = cls.scene['hand']

    def test_scene_and_trajectories(self):
        self.assertEqual(len(self.scene['joints']), 23)
        self.assertEqual(len(self.hand), 17)
        for key in editor.TASKS:
            points = editor.read_task(key)['points']
            editor.validate(points, self.hand)
            sample = next(editor.simulate(self.cell, self.scene['bodies'], key, points))
            self.assertEqual(len(sample['q']), 23)
            specs = editor.motor_specs(key)
            self.assertEqual({m['id'] for m in specs}, set(range(1, 18)))
            self.assertEqual(len(sample['currents']), 17)
            self.assertEqual(len(sample['peaks']), 17)
            for i, motor in enumerate(specs):
                self.assertLessEqual(abs(sample['currents'][i]), sample['peaks'][i])
                self.assertLessEqual(sample['peaks'][i], motor['limit'])
            self.assertEqual(len(sample['bodies']), len(self.scene['bodies']))
        for shape in self.scene['shapes']:
            if 'offset' in shape:
                end = shape['offset'] + 12*shape['vertices'] + 4*shape['indices']
                self.assertLessEqual(end, len(self.geometry))

    def test_dynamixel_task_limits(self):
        limits = {m['joint']: m['limit'] for m in editor.motor_specs('drill')}
        self.assertEqual(limits['index_mcp'], 350)
        self.assertEqual(limits['thumb_mcp'], 550)
        self.assertEqual(limits['wrist'], 1400)
        forces = self.cell.model.actuator_forcerange.copy()
        points = editor.read_task('drill')['points'][:1]
        points[0]['duration'] = .08
        frames = list(editor.simulate(self.cell, self.scene['bodies'], 'drill', points))
        self.assertTrue((forces == self.cell.model.actuator_forcerange).all())
        self.assertGreater(max(frames[-1]['peaks']), 0)
        self.assertTrue(all(a <= b for a, b in zip(frames[0]['peaks'], frames[-1]['peaks'])))

    def test_draft_isolation_and_stale_write(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(editor, 'DRAFTS', Path(folder)):
            task = editor.read_task('drill')
            task['points'][0]['duration'] = 1.234
            task['points'][1]['hand']['wrist'] = .09
            version = editor.save('drill', task, self.hand)
            loaded = editor.read_task('drill')
            self.assertEqual(loaded['version'], version)
            self.assertEqual(loaded['points'], task['points'])
            self.assertEqual(loaded['original'], task['original'])
            with self.assertRaisesRegex(ValueError, 'changed elsewhere'):
                editor.save('drill', task, self.hand)

    def test_malformed_pose(self):
        for field, value in [('duration', 0), ('q_arm', [0]*5), ('hand', {}),
                             ('name', ' '), ('duration', float('nan'))]:
            p = editor.read_task('cut')['points'][0]
            p[field] = value
            with self.assertRaises(ValueError):
                editor.validate([p], self.hand)

    def test_tcp_fk_ik_roundtrip(self):
        q0 = editor.read_task('rj45')['original'][0]['q_arm']
        fk = editor.tcp_fk(self.cell, q0)
        target_xyz = [fk['xyz_mm'][0] + 5.0, fk['xyz_mm'][1] - 3.0, fk['xyz_mm'][2] + 4.0]
        res = editor.tcp_ik(self.cell, q0, target_xyz, fk['rpy_deg'])
        self.assertIn('q_arm', res)
        for expected, actual in zip(target_xyz, res['tcp']['xyz_mm']):
            self.assertAlmostEqual(expected, actual, delta=0.1)
        bad = editor.tcp_ik(self.cell, q0, [5000.0, 5000.0, 5000.0], fk['rpy_deg'])
        self.assertIn('error', bad)
