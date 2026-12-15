# CERN ORCA workbench

UR5 CB3 and right ORCA Hand v2.1 feasibility study for tool use and in-hand manipulation.

## Launch from the repository root

| Goal | Command |
| --- | --- |
| Edit trajectories and simulate individual tasks offline | `python motion_editor.py` |
| Open the five-station Dynamixel workbench | `python run_sim.py` |
| View live robot telemetry | `python digital_twin.py` |
| Open the physical UR5 controls | `python ur5_gui.py` |
| Install the offline editor on this Linux desktop | `bash desktop/install_motion_editor.sh` |
| Install the separate UR5 control and twin launcher | `python install_app.py` |
| Run the offline tests, including the bottle cycle | `python -B -m unittest discover -s tests` |

Use the project Python environment with MuJoCo and NumPy. On this workstation the interpreter is `~/Projects/ORCA/orca/bin/python`. Studio requires a MuJoCo build with `mujoco.studio`. Fabrication and rendering tools use additional packages including SciPy, trimesh, manifold3d, Pillow, imageio and Matplotlib.

## Where things live

| Folder | Contents |
| --- | --- |
| [motion_editor](motion_editor/) | Offline web interface and locally bundled Three.js |
| [simulation](simulation/) | MuJoCo scenes, planning, controllers and Studio plugins |
| [workbench_dynamixel](workbench_dynamixel/) | XC330 and XC430 model, Studio interface and motor benchmarks |
| [trajectories/simulation](trajectories/simulation/) | Tuned RJ45 and bottle cycles and [thumb and index targets in degrees](trajectories/simulation/bottle_angles.csv) |
| [trajectories/combined](trajectories/combined/) | Original arm and hand JSON sequences |
| [trajectories/ur5](trajectories/ur5/) | Arm-only paths and teach pendant export |
| [trajectories/plans](trajectories/plans/) | Layout, grasps, regrip poses and task plans |
| [hardware](hardware/) | UR5 mover, CRF client and ORCA coordinator |
| [fabrication](fabrication/) | CAD generators, bottle and drill prints, and [fixture assembly guide](fabrication/print_stl/PRINT_AND_ASSEMBLY_GUIDE.md) |
| [rendering](rendering/) | Video rendering scripts |
| [experiments](experiments/) | Bayonet and carabiner prototypes |
| [desktop](desktop/) | Application installers and icons |
| [tests](tests/) | Offline regression tests |
| [meshes](meshes/) and [vendor](vendor/) | Local geometry, robot models, support code and third-party assets |

For scripts moved into packages use module invocation from the root, for example `python -m simulation.regrip` or `python -m experiments.carabiner_grasp`. The optional physics cache can be rebuilt with `python -c "from simulation import bench; import config; bench.save_light(config.HERE / 'light.mjb')"`.

## RJ45 unplug and replug

Choose **RJ45** and **Simulate** to run the [34-point offline sequence](trajectories/simulation/waypoints_rj45.json) with Dynamixel current estimates. The same sequence runs in standalone Dynamixel Studio. The cable bends down and away from the rotary table at reset. The thumb holds the latch down while the index and middle fingers support the boot. After the pull, the hand realigns the plug with C0, inserts it and releases the latch before withdrawing.

The editor reports **Replugged** when the plug has moved out by more than 18 mm and is currently seated again. The estimate requires less than 2 mm axial error, 1.5 mm lateral and vertical error per axis, 10° orientation error and 3° latch deflection. It does not verify electrical contact. Run `python -B -m unittest tests.test_rj45` to check the pull, return and cable clearance in the preview and simulated frames.

## Bottle cap

The editor and standalone Dynamixel simulator use [the simulation sequence](trajectories/simulation/waypoints_bottle.json). The original 147-point combined sequence remains separate. The live digital twin reads the original combined paths. The standalone Studio tuner writes its selected trajectory file when saving or playing edits. The offline editor saves local drafts.

The first counterclockwise stroke runs from waypoint 8 to 13. Inspect **Pinch**, **Sweep**, **Turn**, **Peel** and **Release** with the ORCA hand tab. Ten strokes keep the arm fixed. The fingertip targets sweep around the cap axis from −170° to −80° for the index and −75° to +10° for the thumb at an 18 mm target radius. Those are cap-relative directions. The CSV lists the individual joint angles, which vary by stroke as the cap rises. It is a snapshot of the tuned sequence in simulation coordinates. Hardware calibration and abduction signs differ.

Waypoint 80 checks that the cap has rotated at least 360° before releasing the thread constraint. Waypoint 85 checks the cap position and tilt before reseating. The `cap_event` field stores these checks. Nine clockwise strokes then tighten the cap. Run `python -B -m unittest tests.test_bottle` to verify release, separation, reseating, final angle and upright set-down in the nominal scene.

## Offline motion editor

With the project MuJoCo environment active, run `python motion_editor.py`.
It opens [the local editor](http://127.0.0.1:8808/) in a WebGL browser.
Use `--no-browser` or `--port 8810` as needed. The editor makes no hardware connections.
Three.js r160 and OrbitControls are bundled in `motion_editor/lib` under the included MIT license.

- Pick a task, select a waypoint and edit its name, duration, six arm angles or 17 hand angles. The number field accepts exact values. Orange marks indicate targets outside the MuJoCo joint range. The stored angles are in simulation radians.
- **Play** previews the joint targets with fixed props. The first point holds its pose for its own duration. Each later duration is the transition time from the previous point. Space toggles playback and the arrow keys step between points.
- **Simulate** runs the current sequence from the beginning with MuJoCo contact physics and the shared Dynamixel motor model and task presets. Wait for completion to scrub or replay the recorded poses. **Exit sim** returns to the targets. The run uses interpolated waypoints, so results can differ from the task-specific controllers. It does not certify collision clearance or hardware performance.
- **Currents** opens automatically during simulation. It shows estimated signed motor current, maximum absolute current up to the displayed time and the task limit in mA. The XC430 wrist uses 100% PWM and displays its stall-current reference. Amber indicates at least 92% of modeled torque capacity. CSV exports the recorded samples (40 ms intervals and segment ends), including running peaks computed at every physics step. The sum of absolute motor currents is not a power supply measurement.
- **Save** (Ctrl+S) writes the selected task to `motion_drafts/waypoints_<task>.json`. Saved drafts load on launch. The file menu exports JSON or restores the original sequence in memory. Save again to keep a restore. The original task files, arm-only files and digital twin stay independent.

Run `python -B -m unittest tests.test_motion_editor` for offline checks.
