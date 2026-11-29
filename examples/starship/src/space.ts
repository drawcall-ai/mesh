import {
  Fn,
  dot,
  exp,
  mix,
  mx_cell_noise_float,
  mx_fractal_noise_float,
  mx_worley_noise_float,
  normalWorld,
  positionLocal,
  positionWorldDirection,
  positionWorld,
  cameraPosition,
  smoothstep,
  uniform,
  vec3,
} from "three/tsl";
import {
  AdditiveBlending,
  BackSide,
  Color,
  DirectionalLight,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  Scene,
  SphereGeometry,
  Vector3,
  type Node,
  type Renderer,
} from "three/webgpu";

// Space around the ship: a starfield with a faint band of the galaxy, a star whose light is the scene's sun, and a
// blue planet below that the star lights, whose glow, with the stars', is the scene's environment.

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

const star = uniform(STAR);

/** The sky's radiance along `direction`: stars, a band of the galaxy, and the star's disc and its glow. */
const sky = Fn(([direction, sharp]: [Node<"vec3">, Node<"float">]) => {
  const d = direction.normalize();
  // Stars, a point in every few cells of a lattice over directions, of random brightness.
  const p = d.mul(260);
  const lit = mx_cell_noise_float(p.floor()).greaterThan(0.93).select(1, 0);
  const brightness = mx_cell_noise_float(p.floor().add(17)).pow(6).mul(2).add(0.05);
  const stars = smoothstep(0.12, 0, mx_worley_noise_float(p)).mul(lit).mul(brightness).mul(sharp);
  // The galaxy's band, a great circle, mottled.
  const band = exp(
    dot(d, vec3(0.3, 0.8, 0.52).normalize())
      .pow(2)
      .mul(-14),
  );
  const dust = mx_fractal_noise_float(d.mul(3), 4, 2, 0.5).mul(0.5).add(0.5).clamp();
  const galaxy = mix(vec3(0.02, 0.012, 0.03), vec3(0.03, 0.035, 0.05), dust).mul(band.mul(dust).mul(1.5).add(0.04));
  // The star: a disc and its glow, bright enough to bloom.
  const toward = dot(d, star);
  const glow = vec3(1, 0.85, 0.65).mul(smoothstep(0.9995, 0.99975, toward).mul(400).add(toward.max(0).pow(600).mul(3)).add(toward.max(0).pow(30).mul(0.05)));
  return vec3(0.7, 0.8, 1).mul(stars).add(galaxy).add(glow.mul(sharp));
});

/**
 * The planet, lit by the star: oceans and land under swirling cloud, dark on its night side, its atmosphere glowing
 * at its sunlit rim.
 */
function planetMaterial(): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial();
  material.colorNode = Fn(() => {
    const n = normalWorld;
    const lambert = dot(n, star);
    const p = positionLocal.normalize();
    const swirl = mx_fractal_noise_float(p.mul(6), 4).mul(0.6);
    const clouds = smoothstep(0.02, 0.5, mx_fractal_noise_float(p.mul(vec3(9, 24, 9)).add(swirl), 8));
    const land = smoothstep(0.06, 0.2, mx_fractal_noise_float(p.mul(4), 8));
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
 * Space as `scene`'s background and, prefiltered, its environment, without the fine stars, which light nothing: the
 * planet's glow from below; and the star, the scene's sun, with its shadows over the ship.
 */
export function space(scene: Scene, renderer: Renderer): DirectionalLight {
  scene.backgroundNode = sky(positionWorldDirection, 1);
  const planet = new Mesh(new SphereGeometry(PLANET.radius, 128, 64), planetMaterial());
  planet.position.copy(PLANET.direction).multiplyScalar(PLANET.distance);
  planet.rotation.set(0.4, 0, 0.3);
  const halo = new Mesh(planet.geometry, haloMaterial());
  halo.scale.setScalar(1.03);
  planet.add(halo);
  scene.add(planet);
  // The environment: the sky, and the planet as large as it looks, in a dome round the origin.
  const dome = new MeshBasicNodeMaterial({ side: BackSide });
  dome.colorNode = sky(positionWorldDirection, 0);
  const small = new Mesh(planet.geometry, planet.material);
  small.scale.setScalar(10 / PLANET.distance);
  small.position.copy(planet.position).multiplyScalar(10 / PLANET.distance);
  small.rotation.copy(planet.rotation);
  const environment = new Scene().add(new Mesh(new SphereGeometry(100, 32, 16), dome), small);
  scene.environment = new PMREMGenerator(renderer).fromScene(environment, 0, 0.1, 200).texture;
  scene.environmentIntensity = FILL;

  const sun = new DirectionalLight(new Color("#fff1de"), SUN);
  sun.position.copy(STAR).multiplyScalar(60);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -27, right: 27, top: 27, bottom: -27, near: 1, far: 130 });
  sun.shadow.normalBias = 0.02;
  scene.add(sun);
  return sun;
}
