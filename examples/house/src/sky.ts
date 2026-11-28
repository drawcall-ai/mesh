import { color, mix, normalWorld, positionWorldDirection } from "three/tsl";
import {
  BackSide,
  Color,
  DirectionalLight,
  HemisphereLight,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  Scene,
  SphereGeometry,
  Vector3,
  type Node,
  type Renderer,
} from "three/webgpu";
import { SKY } from "../public/suburban-house/finishes.ts";

// The house's afternoon: one sky and sun, which light the outside as the scene's background, environment and sun, and
// which the rooms bake, the sky through their windows as a hemisphere light. Both read the same light from here.

/** The hour, the sun rising in the east at 6 and setting in the west at 21. */
const HOUR = 16;
/** The sun's irradiance, four times the sky's: a clear day's shadows, short of its real tenfold, which would wash out its patches on a room's floor. */
const SUN = 4;
/**
 * The sky's radiance, deep blue overhead and pale at the horizon, as shares of its irradiance over π; and the lawn's
 * colour, which the ground below the horizon reflects.
 */
const [ZENITH, HORIZON, LAWN] = [new Color().setRGB(0.3, 0.48, 1), new Color().setRGB(0.75, 0.84, 1), new Color("#6f7d4f")];

const turn = ((HOUR - 6) / 15) * Math.PI;
const height = Math.sin(turn);
/** Where the sun shines from, its shadows framed by the shadow camera from at least 9.5° up. */
const SUN_AT = new Vector3(-Math.cos(turn) * 22, 4 + height * 24, 9 + height * 4);
/** The sun's colour, orange low in the sky, and its intensity, which fades over its last 5° as it sets. */
const SUN_COLOR = new Color("#ffb070").lerp(new Color("white"), Math.min(1, height * 2.5));
const SUN_INTENSITY = SUN * SKY * MathUtils.smoothstep(height, Math.sin(MathUtils.degToRad(-0.8)), Math.sin(MathUtils.degToRad(5)));
/** The sky's irradiance on the ground, which dims as the sun sinks. */
const SKY_IRRADIANCE = SKY * Math.min(1, 0.04 + 1.5 * Math.max(0, height));
/**
 * The radiance overhead, at the horizon, and of the ground below it: the lawn lit by the sky, which runs from the
 * horizon to the zenith, a fifth of one and four fifths of the other, and by the sun at its height.
 */
const zenith = ZENITH.clone().multiplyScalar(SKY_IRRADIANCE / Math.PI);
const horizon = HORIZON.clone().multiplyScalar(SKY_IRRADIANCE / Math.PI);
const ground = HORIZON.clone()
  .multiplyScalar(0.2)
  .add(ZENITH.clone().multiplyScalar(0.8))
  .multiplyScalar(SKY_IRRADIANCE)
  .add(SUN_COLOR.clone().multiplyScalar(SUN_INTENSITY * Math.max(0, height)))
  .multiply(LAWN)
  .multiplyScalar(1 / Math.PI);

/**
 * The light where a camera stands: on the ground outside, the sky's and the sun's; on a room's walls, about 5 % of the
 * sky's through its windows; and in a room open to the whole sky, as the original's rooms are, nothing shading them.
 */
export const LIGHT = { outside: SKY_IRRADIANCE + SUN_INTENSITY * Math.max(0, height), inside: 0.052 * SKY_IRRADIANCE, open: SKY_IRRADIANCE };

/**
 * The sky as the rooms bake it through their windows, which see it mostly near the horizon: its horizon's irradiance
 * above, and below the lawn's, grey, as the paths, walls and fences round a house reflect it too, and a lawn's green
 * would tint every ceiling.
 */
export function skyLight(): HemisphereLight {
  const lawn = ground.clone().multiplyScalar(Math.PI);
  const grey = lawn.r * 0.2126 + lawn.g * 0.7152 + lawn.b * 0.0722;
  return new HemisphereLight(horizon.clone().multiplyScalar(Math.PI), new Color().setRGB(grey, grey, grey), 1);
}

/** The sky's radiance along `direction`: the zenith's paling to the horizon's, and the ground's below a soft horizon. */
function radiance(direction: Node<"vec3">): Node<"vec3"> {
  const y = direction.normalize().y;
  return mix(color(ground), mix(color(horizon), color(zenith), y.max(0).sqrt()), y.mul(30).add(0.5).clamp());
}

/**
 * Light `scene` outside: the sky as its background and, prefiltered, its environment, so that what lights a surface is
 * what it reflects, and the sun, whose shadow map covers the garden. Returns the sun.
 */
export function lightScene(scene: Scene, renderer: Renderer): DirectionalLight {
  const sun = new DirectionalLight(SUN_COLOR, SUN_INTENSITY);
  sun.position.copy(SUN_AT);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 1, far: 70 });
  // Its map's texels are about a centimetre across: depth tested two of them out along the normal, a surface does not
  // shadow itself in stripes, which crawl as the camera moves.
  sun.shadow.normalBias = 0.02;
  scene.add(sun);
  scene.backgroundNode = radiance(positionWorldDirection);
  const dome = new MeshBasicNodeMaterial({ side: BackSide });
  dome.colorNode = radiance(normalWorld.negate());
  const sky = new Scene().add(new Mesh(new SphereGeometry(10, 32, 16), dome));
  const pmrem = new PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(sky, 0, 0.1, 100).texture;
  pmrem.dispose();
  return sun;
}
