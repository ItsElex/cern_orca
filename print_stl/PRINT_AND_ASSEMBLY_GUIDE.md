# ORCA compact task plates

Print one common base for each task. The screwdriver rack and bolt pedestal share one print. The cutter cradle stem and wire station stem share another. The bridges are 4.5 mm thick, with narrow ribs between the fixture hubs and mounting ears. The fixture positions, contact heights, and bench mounting hole locations come from the current workbench layout.

## Files

Import the STLs in millimeters at 100% scale.

| File | Quantity | Overall size (mm) |
| --- | ---: | --- |
| 01_screw_task_plate | 1 | 166 × 70 × 92.5 |
| 02_bolt_funnel | 1 | 41 × 40.3 × 40.6 |
| 03_cut_task_plate_and_stems | 1 | 158 × 38.8 × 116.6 |
| 04_plier_funnel_cup | 1 | 50 × 37 × 45 |
| 05_wire_y_clamp_head | 1 | 40 × 88 × 32.5 |
| 06_wire_knobs_m4_x2 | 1 file, two knobs | 36.3 × 16.3 × 10.5 |
| 07_tslot_bushings_and_plate_spacer | 1 file, five bushings and one spacer | 79.5 × 79.5 × 3 |
| 99_both_task_plates_reference | Assembly preview | 377 × 71.1 × 157 |

Print the plates flat on their undersides. The bolt funnel is already oriented rim-down. Check bridge and overhang previews at the nut slots, mounting ears, and the roof inside each hollow stem. Use the slicer estimate for print time. The manifest reports solid CAD volume, which is independent of nozzle, infill, and print profile.

## Tool-to-objective spacing

All XY coordinates are in simulation millimeters, with the table surface used as the height datum for fabrication.

| Task | Tool holder center | Objective center | Center-to-center distance |
| --- | --- | --- | ---: |
| Screwdriver | Rack at X 245, Y 100 | Bolt at X 350, Y 70 | 109.2 mm |
| Wire cutting | Cutter cradle at X 565, Y 70 | Wire at X 460, Y 70 | 105.0 mm |

The rack rim is 92.5 mm above the tabletop, the bolt seating face is 46 mm above it, and both cutter heads seat at 112 mm. The cradle and wire heads key to the current 60° orientation.

## Mounting and assembly

1. The screwdriver plate takes three M6 screws and matching T-nuts. Its rack-side hole is on the slot centered at simulation Y 104.2 mm and its two other holes are on the slot at Y 54.2 mm. The cutter plate takes two M6 screws and T-nuts on the Y 54.2 mm slot. Hole centers along the shared slot are X 282.5 and 369.5 mm for the screwdriver plate and X 444.5 and 580.5 mm for the cutter plate.
2. Check the 50 mm separation of the two slot rows and fit the 13.5 mm bushings to the real slots. The 55 mm spacer goes between the two nearest bushings in the shared slot. Position the first plate along X using a bench datum. The spacer can then locate the second plate relative to it. Select M6 screw lengths against the actual T-nuts and slot depth.
3. Set the cutter heads onto the keyed stems. Insert one M4 nut per stem through the side slot and use an M4 × 18 screw from above. Use a low-profile button-head screw in the plier cup so the jaws can reach the bottom of the pocket. Verify seating and thread engagement with your hardware.
4. Feed the wire straight through both clamp posts. Fit two M4 nuts in the side pockets above the wire channels and two M4 × 20 hex-head screws into the knobs. Tighten by hand so the wire rests on the slot floors. The simulated wire height corresponds to bare 26 AWG copper.
5. Fit a steel M8 × 1.25 nut, an M8 washer, and an M8 × 25 socket-head screw at the bolt station. Attach the rim-down printed guide in the upright position using the three M3 pilot holes and M3 × 10 screws. Try the actual bit and screw together by hand first.

The mesh fit and fixture spacing were checked digitally. Confirm real tool fit, bench fastener fit, and stiffness under task loads before transferring the UR5 waypoints.


## Replacement plier cup

The cup has a rounded opening of about 44 × 31 mm, tapering to about 17 × 12 mm at the floor. The taller rim gives about 37 mm of pocket depth. It mounts on the same keyed stem. Check that your pliers enter and withdraw freely, stand without rocking, and leave enough handle exposed for the ORCA. Reteach the pickup pose for each tool. The simulation still uses the existing cradle collision geometry and pickup waypoints.
