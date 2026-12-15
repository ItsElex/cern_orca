"""Render the six-stroke regrip and its measured fingertip load traces.

Usage: python -m rendering.render_regrip output_directory
Requires the workshop rendering environment and matplotlib.
"""
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulation import bench
from simulation import look
from simulation import regrip
from simulation import show


def report(folder, name='ORCA staggered regrip'):
  folder.mkdir(parents=True, exist_ok=True)
  frames, trace = [], []

  def sample(m, d, phase, stroke, anchor):
    if not stroke:
      return
    if not trace or d.time - trace[-1][0] >= .00999:
      trace.append((d.time, stroke, phase, regrip.heading(d), regrip.alignment(d)[0],
                    *regrip.fingertip_loads(m, d)))
    if not frames or d.time - frames[-1][0] >= .04999:
      frames.append((d.time, d.qpos.copy(), d.eq_active.copy(), phase, stroke,
                     regrip.heading(d), regrip.bolt_angle(d), anchor, *regrip.alignment(d)))

  result = regrip.replay(sample)
  print(result, flush=True)
  for phase in ('Index repositions', 'Other fingers follow'):
    readings = np.array([r[5:] for r in trace if r[2] == phase])
    print(phase, 'median distal normal loads (N)',
          dict(zip(regrip.DIGITS, np.round(np.median(readings, axis=0), 2))), flush=True)
  fig, (angles, tilt_axis, loads) = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout='constrained')
  times = np.array([r[0] for r in trace]) - trace[0][0]
  heading = -np.degrees(np.unwrap(np.radians([r[3] for r in trace])))
  angles.plot(times, heading - heading[0], color='#194f73')
  tilt_axis.plot(times, [r[4] for r in trace], color='#9c4e24')
  tilt_axis.set_ylabel('Shaft tilt (deg)')
  for i, digit in enumerate(regrip.DIGITS):
    loads.plot(times, [r[5+i] for r in trace], label=digit.capitalize(), lw=1.25)
  for axis in (angles, tilt_axis, loads):
    for phase, color in [('Index repositions', '#c8eadb'), ('Other fingers follow', '#fee7bb')]:
      mask = [r[2] == phase for r in trace]
      axis.fill_between(times, 0, 1, where=mask, transform=axis.get_xaxis_transform(),
                        color=color, label=phase, zorder=0)
    axis.grid(axis='y', alpha=.2)
    axis.margins(x=0)
  angles.legend(loc='upper left', ncol=2, frameon=False)
  handles, labels = loads.get_legend_handles_labels()
  loads.legend(handles[:5], labels[:5], ncol=5, frameon=False)
  angles.set_ylabel('Handle rotation (deg)')
  loads.set_ylabel('Distal contact load (N)')
  loads.set_xlabel('Seconds from first turning stroke')
  fig.suptitle('ORCA screwdriver  /  six strokes at the nominal pickup position', x=.07, ha='left')
  fig.savefig(folder/(name + ' loads.png'), dpi=150)
  plt.close(fig)

  spec = bench.Cell().spec
  look.studio(spec, [.47, .04, bench.T + .1], 1.6)
  visual = spec.compile()
  data = mujoco.MjData(visual)
  w, h = 960, 540
  cam = look.Camera(visual, w, h)
  at, dist, az, el = show.driver_closeup()
  font = ImageFont.truetype('segoeuib.ttf', 21)
  small = ImageFont.truetype('segoeui.ttf', 18)
  path = folder/(name + '.mp4')
  writer = imageio_ffmpeg.write_frames(str(path), (w,h), fps=20, codec='libx264',
                                        macro_block_size=1, output_params=['-movflags', '+faststart'])
  writer.send(None)
  try:
    for t, qpos, active, phase, stroke, yaw, bolt, anchor, tilt, offset in frames:
      data.qpos[:], data.eq_active[:] = qpos, active
      mujoco.mj_forward(visual, data)
      image = Image.fromarray(cam.shoot(data, at, dist, az, el))
      draw = ImageDraw.Draw(image)
      draw.rectangle((0,0,w,42), fill='#182430')
      draw.text((17,7), f'Stroke {stroke} / 6    {phase}', font=font, fill='white')
      draw.text((w-16,9), 'ORCA   /   Fixed UR5 target', anchor='ra', font=small, fill='white')
      draw.rectangle((0,h-42,w,h), fill='#182430')
      text = f'Bolt {bolt:.1f}°     Shaft tilt {tilt:.1f}°     Cap offset {offset:.1f} mm'
      if anchor is not None:
        text += f'      Handle drift during reset  {regrip.angle_change(anchor,yaw):+.1f}°'
      draw.text((17,h-34),text,font=small,fill='white')
      writer.send(image.tobytes())
  finally:
    writer.close()


if __name__ == '__main__':
  report(Path(sys.argv[1]))


