"""Simulation angles (rad) to ORCA v2 hardware angles (deg, orca_core convention)."""
import math

# orca_core 4d7cd9a, models/v2/shared.yaml. A v2.1.1 hand may override some of these.
ROM_DEG = {
    'wrist': (-64.46, 38.51), 'thumb_cmc': (-40.86, 29.43), 'thumb_abd': (-14.72, 53.97),
    'thumb_mcp': (-21.26, 103.93), 'thumb_dip': (-12.57, 106.29),
    'index_abd': (-22.07, 28.64), 'index_mcp': (-22.75, 103.69), 'index_pip': (-9.01, 106.43),
    'middle_abd': (-28.6, 24.72), 'middle_mcp': (-24.91, 100), 'middle_pip': (-12.5, 106.93),
    'ring_abd': (-27.31, 21.48), 'ring_mcp': (-23.74, 101.55), 'ring_pip': (-12.8, 104.21),
    'pinky_abd': (-30.86, 27.76), 'pinky_mcp': (-21.4, 100.76), 'pinky_pip': (-12.62, 108.4)}
# Spread runs the other way on hardware, for both hands: checked by comparing
# fingertip motion with orca_core's own kinematics.
FLIPPED = {'index_abd', 'middle_abd', 'ring_abd', 'pinky_abd'}


def to_real(q):
  return {j: math.degrees(v) * (-1 if j in FLIPPED else 1) for j, v in q.items()}


def limits(joint, margin_deg=1.):
  """Hardware limits expressed in the simulation's sign, in rad."""
  lo, hi = ROM_DEG[joint]
  if joint in FLIPPED:
    lo, hi = -hi, -lo
  return math.radians(lo + margin_deg), math.radians(hi - margin_deg)
