"""Finger ratchet strokes for the existing workshop screwdriver and bolt."""

STROKES = 16
# Radians. These targets move the thumb, index, and ring contact points
# tangentially around the handle. The other fingers retain their targets.
TURN_POSE = dict(
    thumb_cmc=.0123, thumb_abd=-.1529, thumb_mcp=.7337, thumb_dip=.7911,
    index_abd=-.433, index_mcp=.5440, index_pip=1.5078,
    ring_abd=-.365, ring_mcp=1.4690, ring_pip=.8564,
)


def arm_held(phase):
  return phase == 'driven' or phase.startswith(('finger_turn_', 'finger_reset_'))


def make_plan(original):
  """Reuse the pick-up and rack path, replacing the arm-driven turns."""
  arm = dict(original['arm'])
  arm['ratchet_hold'] = [arm['press'][-1]]
  arm['finger_raise'] = arm['press'][::-1] + arm['lower'][::-1] + [arm['return_carry'][0]]
  hand = dict(original['hand'])
  hand['ratchet_turn'] = dict(hand['squeeze'], **TURN_POSE)

  phases = original['phases']
  press = next(i for i, row in enumerate(phases) if row[0] == 'press')
  carry = next(i for i, row in enumerate(phases) if row[0] == 'return_carry')
  result = phases[:press + 1]
  for stroke in range(1, STROKES + 1):
    result += [
        [f'finger_turn_{stroke}', 'ratchet_hold', 'squeeze', 'ratchet_turn', .60],
        [f'finger_reset_{stroke}', 'ratchet_hold', 'ratchet_turn', 'squeeze', .48],
    ]
  result += [
      ['driven', 'ratchet_hold', 'squeeze', 'squeeze', .20],
      ['raise', 'finger_raise', 'squeeze', 'squeeze', 1.8],
  ]
  return dict(original, arm=arm, hand=hand, phases=result + phases[carry:], finger_drive=True)
