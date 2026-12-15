"""Workshop bench: pick up side cutters and cut a wire; pick up a screwdriver and drive a bolt (m, N, Nm)."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home()
PLANS = HERE / 'trajectories' / 'plans'
VENDOR = HERE / 'vendor'
WORKBENCH = VENDOR / 'workbench' if (VENDOR / 'workbench').exists() else HOME / '.gemini/antigravity/workbench'
SKILL = VENDOR / 'skill' if (VENDOR / 'skill').exists() else HOME / '.claude/plugins/local-robotics/plugins/orca-dexterous/skills/orca-grasp-search/scripts'
CELL = VENDOR / 'cell' if (VENDOR / 'cell').exists() else HERE.parent / 'orca-ur5-screwdriver'  # shared arm, hand, table, rotary table and KUKA
sys.path.append(str(CELL))
MESH = HERE / 'meshes'

# --- Layout on one base plate (430 x 180 mm), fully inside the bench top and aligned to its 50 mm T-slots ---
PLATE_XY, PLATE = (.405, .0792), (.215, .090, .012)
RACK_XY, BOLT_XY, WIRE_XY, CRADLE_XY = (.245, .100), (.350, .070), (.460, .070), (.565, .070)
RISER = .100                     # the cutters' stations stand this high above the plate
KUKA_MARGIN, ROTARY_MARGIN = .05, .03

# --- Screwdriver: 6 mm hex, standing in its rack. Its frame: tip at z = 0 ---
OBJECT = MESH / 'driver'
MASS, FRICTION = .095, .8        # typical for a 6 x 75 with a two-component handle
HANDLE_BOTTOM, SHAFT_RADIUS, HOLE_CLEARANCE = .079, .0035, .0007  # it hangs by its collar on the funnel's rim
FIXTURE_XY, FIXTURE_HEIGHT, FIXTURE_HALF = RACK_XY, .0925, .010
# Simulated pre-release gates, to be calibrated against the physical rack.
RACK_RETURN_XY_TOL, RACK_RETURN_Z_TOL = .006, .006
# --- Bolt: ISO 4762 M8 x 25, started by hand in a tapped block ---
BLOCK_TOP, PITCH, PROUD = .012 + .034, .00125, .0050
SCREW_TORQUE = .05               # to run it down
TURN_DEG, STROKES, SCREW_GOAL_DEG = 100., 5, 300.

# --- Side cutters, 138 mm, and the wire ---
CUTTER_MASS, CUTTER_FRICTION = .085, .8
OPEN_DEG = 12.                   # between the halves, at rest
SPRING_OPEN, SPRING_CLOSED = .12, .22   # return spring's torque about the pivot
PIVOT_Z = .012 + RISER + .008 + .0215   # when standing in the cradle
WIRE_DIAMETER = .000405         # 26 AWG solid copper demo stock
WIRE_FORCE = math.pi * (WIRE_DIAMETER / 2) ** 2 * 160e6  # modelled shear force in newtons
WIRE_BELOW = .015                # the wire runs this far below the pivot when cut
WIRE_GUIDE_HALF_GAP = .010       # 20 mm opening so the cutters can lift out after squeezing

# --- Robot and motion ---
ADAPTER_LENGTH, FOREARM_BASE, ADAPTER_YAW_DEG = .014, .058, 0.
APPROACH, LIFT, HOLD_SECONDS, MAX_SPEED = .10, .12, 1., .6
MAX_SWING_DEG, MAX_HEIGHT, MAX_POINT_SPEED = 110., .95, .45
HOME_DEG = (90.8, -76.0, 63.8, -21.9, -94.0, -101.2)
CRADLE_YAW_DEG, WIRE_YAW_DEG = 260., 260.
_layout = PLANS / 'layout.json'
if _layout.exists():
  globals().update({k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(_layout.read_text()).items()})


def waypoint_folder(task):
  """Select the offline profile. Hardware loaders use their own paths."""
  return 'simulation' if task in ('bottle', 'rj45', 'rj45_frontal') else 'combined'


def extra(spec):
  from simulation import bench
  bench.add(spec)
