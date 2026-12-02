import {
  Fn,
  cameraPosition,
  dot,
  exp,
  fwidth,
  mix,
  mx_cell_noise_float,
  mx_fractal_noise_float,
  normalWorld,
  pmremTexture,
  positionGeometry,
  positionWorld,
  positionWorldDirection,
  smoothstep,
  texture,
  uniform,
  uv,
  vec3,
  vec4,
} from "three/tsl";
import {
  AdditiveBlending,
  BackSide,
  Color,
  DirectionalLight,
  LinearMipmapLinearFilter,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  QuadMesh,
  RGFormat,
  RenderTarget,
  RepeatWrapping,
  Scene,
  SphereGeometry,
  Vector3,
  type Node,
  type Renderer,
  type Texture,
} from "three/webgpu";

// Space around the ship: a starfield with a faint band of the galaxy, a star whose light is the scene's sun, and a
// blue planet below that the star lights, whose glow, with the galaxy's, is the scene's environment.

/** The way to the star, ahead of the ship, to starboard and above it. */
export const STAR = new Vector3(-0.3, 0.5, 0.81).normalize();
/** The star's irradiance. */
export const SUN = 4;
/** How much more space's environment lights the ship than it shows, as a photographer's fill: mostly the planet's light from below. */
const FILL = 4;
/** About the irradiance space's environment gives an open surface. */
export const ENVIRONMENT = 0.15 * FILL;
/** Where the planet is, its distance and radius. */
const PLANET = { direction: new Vector3(0.6, -0.5, 0.62).normalize(), distance: 2800, radius: 1700 };
/** The sky's distance, beyond the planet and short of the camera's far plane. */
const SKY = 7000;

const star = uniform(STAR);

/** The galaxy's radiance along `direction`: a band across the sky, a great circle, mottled with dust. */
const galaxy = Fn(([direction]: [Node<"vec3">]) => {
  const d = direction.normalize();
  const band = exp(
    dot(d, vec3(0.3, 0.8, 0.52).normalize())
      .pow(2)
      .mul(-14),
  );
  const dust = mx_fractal_noise_float(d.mul(3), 4, 2, 0.5).mul(0.5).add(0.5).clamp();
  return mix(vec3(0.02, 0.012, 0.03), vec3(0.03, 0.035, 0.05), dust).mul(band.mul(dust).mul(1.5).add(0.04));
});

/**
 * The radiance of the stars along `direction`, which light nothing: a point in every few cells of a lattice over
 * directions, of random brightness, and the star's disc and its glow, bright enough to bloom.
 */
const stars = Fn(([direction]: [Node<"vec3">]) => {
  const d = direction.normalize();
  const p = d.mul(260);
  const cell = p.floor();
  const lit = mx_cell_noise_float(cell).greaterThan(0.93).select(1, 0);
  const brightness = mx_cell_noise_float(cell.add(17)).pow(6).mul(2).add(0.05);
  // Its point somewhere in the middle of its cell, so that the point's glow stays inside it.
  const jitter = vec3(mx_cell_noise_float(cell.add(31)), mx_cell_noise_float(cell.add(47)), mx_cell_noise_float(cell.add(59)));
  // As wide as a pixel at least, as a smaller point flickers as the view turns, and no brighter in all for it.
  const radius = fwidth(p).length().mul(0.5).clamp(0.12, 0.2);
  const points = smoothstep(radius, 0, p.distance(cell.add(jitter.mul(0.6).add(0.2))))
    .mul(radius.reciprocal().mul(0.12).pow(2))
    .mul(lit)
    .mul(brightness);
  const toward = dot(d, star);
  const glow = vec3(1, 0.85, 0.65).mul(smoothstep(0.9995, 0.99975, toward).mul(400).add(toward.max(0).pow(600).mul(3)).add(toward.max(0).pow(30).mul(0.05)));
  return vec3(0.7, 0.8, 1).mul(points).add(glow);
});

/**
 * The planet's surface, land in its red channel and cloud in its green, over its sphere's uv: drawn once, as each of
 * its pixels would otherwise run some twenty octaves of noise every frame.
 */
function surface(renderer: Renderer): Texture {
  // Mipmapped, as the planet's sphere narrows it toward the limb.
  const target = new RenderTarget(4096, 2048, { format: RGFormat, depthBuffer: false, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
  target.texture.wrapS = RepeatWrapping;
  const material = new MeshBasicNodeMaterial();
  material.colorNode = Fn(() => {
    // The point of the unit sphere at the uv, as SphereGeometry places it.
    const [phi, theta] = [uv().x.mul(2 * Math.PI), uv().y.oneMinus().mul(Math.PI)];
    const p = vec3(phi.cos().negate().mul(theta.sin()), theta.cos(), phi.sin().mul(theta.sin()));
    const swirl = mx_fractal_noise_float(p.mul(6), 4).mul(0.6);
    const clouds = smoothstep(0.02, 0.5, mx_fractal_noise_float(p.mul(vec3(9, 24, 9)).add(swirl), 8));
    const land = smoothstep(0.06, 0.2, mx_fractal_noise_float(p.mul(4), 8));
    return vec4(land, clouds, 0, 1);
  })();
  const quad = new QuadMesh(material);
  renderer.setRenderTarget(target);
  quad.render(renderer);
  renderer.setRenderTarget(null);
  material.dispose();
  return target.texture;
}

/**
 * The planet, lit by the star: oceans and land under swirling cloud, dark on its night side, its atmosphere glowing
 * at its sunlit rim.
 */
function planetMaterial(map: Texture): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial();
  material.colorNode = Fn(() => {
    const n = normalWorld;
    const lambert = dot(n, star);
    const { x: land, y: clouds } = texture(map, uv());
    const ground = mix(vec3(0.015, 0.05, 0.13), vec3(0.1, 0.11, 0.06), land);
    const albedo = mix(ground, vec3(0.8, 0.84, 0.88), clouds);
    const day = albedo.mul(lambert.max(0)).mul(SUN / Math.PI);
    const view = cameraPosition.sub(positionWorld).normalize();
    const rim = dot(n, view).oneMinus().clamp().pow(3);
    const air = vec3(0.25, 0.55, 1)
      .mul(rim.mul(1.6).add(0.08))
      .mul(smoothstep(-0.25, 0.6, lambert))
      .mul(SUN / Math.PI);
    return day.add(air);
  })();
  return material;
}

/** The planet's atmosphere beyond its rim, a shell whose glow fades outward from the sunlit limb. */
function haloMaterial(): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial({ side: BackSide, transparent: true, blending: AdditiveBlending, depthWrite: false });
  const view = cameraPosition.sub(positionWorld).normalize();
  const limb = smoothstep(0, 0.24, dot(normalWorld, view).abs()).pow(3);
  const lit = smoothstep(-0.35, 0.5, dot(normalWorld.negate(), star));
  material.colorNode = vec3(0.3, 0.6, 1).mul(limb.mul(lit).mul(SUN / Math.PI));
  return material;
}

/**
 * The sky round the camera, the prefiltered `galaxy` and the stars: drawn after everything opaque, behind it, so that
 * only the pixels it shows run it.
 */
function skyMesh(galaxy: Texture): Mesh {
  const material = new MeshBasicNodeMaterial({ side: BackSide, depthWrite: false });
  material.positionNode = positionGeometry.add(cameraPosition);
  const direction = positionGeometry.normalize();
  material.colorNode = pmremTexture(galaxy, direction, 0).rgb.add(stars(direction));
  const sky = new Mesh(new SphereGeometry(SKY, 32, 16), material);
  sky.frustumCulled = false;
  sky.renderOrder = 1;
  return sky;
}

/**
 * Space round `scene`: its sky, and prefiltered without the stars, which light nothing, its environment, the planet's
 * glow from below; and the star, the scene's sun, with its shadows over the ship, which are drawn again when what casts
 * them changes and the caller sets `needsUpdate`.
 */
export function space(scene: Scene, renderer: Renderer): DirectionalLight {
  const planet = new Mesh(new SphereGeometry(PLANET.radius, 128, 64), planetMaterial(surface(renderer)));
  planet.position.copy(PLANET.direction).multiplyScalar(PLANET.distance);
  planet.rotation.set(0.4, 0, 0.3);
  const halo = new Mesh(planet.geometry, haloMaterial());
  halo.scale.setScalar(1.03);
  planet.add(halo);
  scene.add(planet);
  // The galaxy in a dome round the origin, prefiltered for the sky; and with the planet as large as it looks, for the
  // environment.
  const material = new MeshBasicNodeMaterial({ side: BackSide });
  material.colorNode = galaxy(positionWorldDirection);
  const dome = new Mesh(new SphereGeometry(100, 32, 16), material);
  const small = new Mesh(planet.geometry, planet.material);
  small.scale.setScalar(10 / PLANET.distance);
  small.position.copy(planet.position).multiplyScalar(10 / PLANET.distance);
  small.rotation.copy(planet.rotation);
  const pmrem = new PMREMGenerator(renderer);
  scene.add(skyMesh(pmrem.fromScene(new Scene().add(dome), 0, 0.1, 200).texture));
  scene.environment = pmrem.fromScene(new Scene().add(dome, small), 0, 0.1, 200).texture;
  scene.environmentIntensity = FILL;
  pmrem.dispose();

  const sun = new DirectionalLight(new Color("#fff1de"), SUN);
  sun.position.copy(STAR).multiplyScalar(60);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -27, right: 27, top: 27, bottom: -27, near: 1, far: 130 });
  sun.shadow.normalBias = 0.02;
  sun.shadow.autoUpdate = false;
  scene.add(sun);
  return sun;
}
