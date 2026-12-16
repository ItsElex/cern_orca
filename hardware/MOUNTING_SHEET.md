# Bench mounting guide · mm

Origin at the UR5 base mounting centre, axes parallel to the simulation world. Z points up. Tabletop Z = -25.000 mm.
Check axis directions and the first groove against the physical bench before fastening.

| Station datum | X | Y | Z | Grid Y | ΔY | Touch waypoint |
|---|---:|---:|---:|---:|---:|---|
| Cable · wire axis | -34.728 | 365.777 | 101.500 | 349.977 | +15.800 | there |
| Cutter cradle foot | 70.272 | 365.777 | -13.000 | 349.977 | +15.800 | there |
| Screw · block top | -144.728 | 365.777 | 21.000 | 349.977 | +15.800 | there |
| Driver rack foot | -249.728 | 395.777 | -13.000 | 399.977 | -4.200 | there |
| Bottle · guide axis at support | -490.028 | 124.977 | 139.000 | rotary | — | Position palm |
| Drill · dock centre | -285.278 | 595.777 | -25.000 | 599.977 | -4.200 | Approach |
| RJ45 · centre port face | -534.728 | 565.777 | 120.000 | 549.977 | +15.800 | Grasp |

Grid Y is the nearest theoretical T-slot centre (50 mm pitch, world Y = 54.2 mm anchor). Add ΔY to locate the datum. Verify groove availability. These are fixture references, not bolt holes.

Wire yaw 60°, cradle 60°, drill 0° (chuck toward −X), switch face toward −Y. Keep each tool and target on its common plate. Lock the rotary position.

RJ45 · Route the loose cable left. The shifted replay required extra bend (12° farther left at segment 6 than the default reset). Verify ≥85 mm clearance from the rotary throughout the cycle.

## Passive touch-off

Use manual Freedrive to reproduce the listed waypoint relative to the shifted fixture. Match orientation and hand posture. Hold still for capture. The script reads joints only. It cannot detect contact or correct fixture rotation.

The table gives fixture coordinates. Capture compares the mount at the live and nominal poses. For a rigid probe, use the same tool0-local tip vector at both poses. Do not touch a listed datum unless it coincides with the nominal tip.

Recheck after remounting. Validate the generated path in the displaced scene before hardware use.
