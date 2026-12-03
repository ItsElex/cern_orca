"""Materials, lighting and off-screen rendering with MuJoCo's physically based renderer."""
import mujoco
import numpy as np

# name: (rgb, metallic, roughness)
MATERIALS = dict(
    steel=((.62, .63, .65), 1., .28), dark_steel=((.20, .205, .215), 1., .36), chrome=((.80, .81, .83), 1., .14),
    black_oxide=((.055, .055, .06), .9, .38), zinc=((.74, .75, .77), 1., .24), copper=((.95, .50, .32), 1., .22),
    brass=((.86, .66, .32), 1., .25), anodised=((.035, .037, .042), .55, .42), aluminium=((.72, .73, .75), 1., .34),
    red_grip=((.62, .02, .025), 0., .48), black_grip=((.022, .022, .024), 0., .72), red_hard=((.60, .015, .02), 0., .22),
    orange_anodised=((.80, .22, .02), .75, .34), spring=((.50, .52, .56), 1., .2), rubber=((.03, .03, .032), 0., .85))


def materials(spec):
  for n, (rgb, metal, rough) in MATERIALS.items():
    m = spec.add_material(name=n)
    m.rgba, m.metallic, m.roughness, m.specular = [*rgb, 1], metal, rough, .5


def cubemap(n=128):
  """A photo studio: grey room, large soft boxes overhead and on both sides. Linear RGB, six faces."""
  a = (np.arange(n) + .5) / n * 2 - 1
  u, v = np.meshgrid(a, a)
  o = np.ones_like(u)
  faces = [(o, -v, -u), (-o, -v, u), (u, o, v), (u, -o, -v), (u, -v, o), (-u, -v, -o)]
  out = []
  for x, y, z in faces:  # y is up in the cube map
    L = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / L, y / L, z / L
    c = .035 + .075 * np.clip(y + .35, 0, 1)
    soft = lambda d, lo, hi: np.clip((d - lo) / (hi - lo), 0, 1)
    c = c + .85 * soft(y, .72, .86)
    c = c + .75 * soft(x * .85 + y * .35 + z * .2, .82, .92)
    c = c + .40 * soft(-x * .8 + y * .25 - z * .45, .84, .93)
    c = c + .30 * soft(z * .85 + y * .4, .86, .95)
    out.append(np.stack([c * 1., c * .99, c * .97], -1))
  return (np.clip(np.vstack(out), 0, 1) * 255).astype(np.uint8)


def studio(spec, centre, key=2.0):
  for l in list(spec.lights):
    spec.delete(l)
  t = spec.add_texture(name='studio', type=mujoco.mjtTexture.mjTEXTURE_CUBE, width=128, height=768, nchannel=3)
  t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
  t.data = cubemap().tobytes()
  w, c = spec.worldbody, np.array(centre, float)
  w.add_light(name='ibl', type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture='studio', intensity=80000.)
  d = np.array([-.50, .45, -.75])
  l = w.add_light(name='key', type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=c - d / np.linalg.norm(d) * key, dir=d,
                  castshadow=True, cutoff=50, softness=.8, range=key * 5, bulbradius=.04, diffuse=[1, .96, .9])
  l.intensity = 110000. * key ** 2
  for n, d, col, i in (('fill', [.6, .45, -.5], [.78, .86, 1.], 14000.), ('rim', [.3, -.75, -.55], [1., .94, .86], 22000.)):
    w.add_light(name=n, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=d, castshadow=False, diffuse=col).intensity = i
  for n, v in (('shadows.map_size', [4096.]), ('ao.enabled', [1.]), ('ao.ssct', [0.]), ('bloom.enabled', [1.]),
               ('bloom.strength', [.02]), ('vignette.enabled', [1.]), ('vignette.midpoint', [.8]), ('cg.exposure', [0.]),
               ('cg.contrast', [1.04])):
    spec.add_numeric(name='filament.' + n, data=v, size=len(v))
  for n, v in (('shadows.type', 'pcf'), ('ao.quality', 'high'), ('cg.tone_mapping', 'aces')):
    spec.add_text(name='filament.' + n, data=v)
  g = spec.visual
  g.global_.offwidth, g.global_.offheight, g.quality.shadowsize, g.quality.numslices = 1920, 1920, 4096, 64
  g.quality.numstacks = 24


class Camera:
  """Renders frames off screen. Needs the Studio build of MuJoCo 4."""

  def __init__(self, model, w, h):
    import mujoco.studio.window  # noqa: F401  registers the renderer's built-in materials
    import collections.abc
    if not hasattr(collections.abc, 'Buffer'):  # only used in type hints; Python 3.12 has it
      collections.abc.Buffer = object
    from mujoco import mjrf
    from mujoco.rendering.filament import renderer
    self.model, self.ctx = model, mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
    self.ctx.set_clear_color([.07, .08, .10])
    self.r = renderer.Renderer(self.ctx)
    s = self.r.scene('studio')
    s.configure_from_model(model)
    self.res = mjrf.ModelResources(self.ctx, model)
    self.lights, self.things = mjrf.ModelLights(s, self.res), mjrf.ModelRenderables(s, self.res)
    self.view = renderer.View(scene='studio', target='out', headlight=True, headlight_color=(.96, .98, 1.),
                              headlight_intensity=2500.)
    self.buf = np.empty((h, w, 3), np.uint8)
    self.r.target('out', self.buf)
    self.opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(self.opt)
    self.opt.geomgroup[:] = (1, 1, 1, 0, 0, 0)

  def shoot(self, data, look, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, distance, azimuth, elevation
    self.things.set_options(self.opt)
    self.lights.update(data)
    self.things.update(data)
    self.view.camera = mujoco.mjv_camera2GLCamera(self.model, data, cam)
    self.r.render([self.view])
    return self.buf.copy()
