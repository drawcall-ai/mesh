import { fog, luminance, mix, normalWorld, positionWorldDirection, rangeFogFactor, uniform, vec3 } from "three/tsl";
import {
  BackSide,
  Color,
  DirectionalLight,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  type RenderTarget,
  Scene,
  SphereGeometry,
  type Node,
  type Renderer,
} from "three/webgpu";
import { SKY } from "../public/suburban-house/finishes.ts";
import { LAWN } from "./house.ts";

// The house's day: one sky and sun at an hour, which light the outside as the scene's background, environment and
// sun, and the rooms through their AO and windows, so that the rooms follow the hour with nothing of their own. At
// night the moon takes the sun's place.

/** The sun's irradiance, four times the sky's: a clear day's shadows, short of its real tenfold, which would wash out its patches on a room's floor. */
const SUN = 4;
/** The moon's irradiance, a share of the noon sky's. */
const MOON = 0.0003;
/**
 * The sky's radiance, blue overhead and pale at the horizon, as shares of its irradiance over π, the horizon warming
 * as the sun sets, and both deepening to a night blue after it; and the ground's colour below the horizon, the
 * lawn's, which the garden's lawn runs into.
 */
const [ZENITH, HORIZON, DUSK, NIGHT_ZENITH, NIGHT_HORIZON, GROUND] = [
  new Color().setRGB(0.25, 0.5, 1.4),
  new Color().setRGB(1.4, 1.45, 1.5),
  new Color().setRGB(1.3, 0.6, 0.32),
  new Color().setRGB(0.15, 0.25, 0.7),
  new Color().setRGB(0.45, 0.55, 0.95),
  new Color(LAWN),
];
/** The sky's irradiance on a clear night, a share of the day's. */
const NIGHT = 0.0002;

/** The luminance of a linear sRGB `color`. */
export const luminanceOf = ({ r, g, b }: Color) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

const sinDeg = (degrees: number) => Math.sin(MathUtils.degToRad(degrees));

/** The sky's radiance along `direction`, of colours `zenith`, `horizon` and `ground`: the zenith's paling to the horizon's, and below it the ground's, hazy for its first 5°. */
function radiance(direction: Node<"vec3">, zenith: Node<"color">, horizon: Node<"color">, ground: Node<"vec3">): Node<"vec3"> {
  const y = direction.normalize().y;
  return mix(ground, mix(horizon, zenith, y.max(0).oneMinus().pow(4).oneMinus()), y.mul(12).add(1).clamp());
}

/**
 * The sky and sun of `scene` at an hour, the sun rising in the east at 6 and setting in the west at 21: the sky as its
 * background and, prefiltered, its environment, so that what lights a surface is what it reflects, the distance
 * fading into its horizon, and the sun, or after dusk the moon, whose shadow map covers the garden.
 */
export class Daylight {
  readonly sun = new DirectionalLight();
  /** The sky's irradiance on open ground, which dims as the sun sinks. */
  sky = 0;
  /** The irradiance on open ground, the sky's and the sun's or the moon's. */
  outside = 0;
  /** The colours of `sky` and `outside`, of luminance 1. */
  readonly skyColor = new Color();
  readonly outsideColor = new Color();
  private readonly zenith = uniform(new Color());
  private readonly horizon = uniform(new Color());
  private readonly ground = uniform(new Color());
  private readonly dome: Scene;
  private readonly pmrem: PMREMGenerator;
  /** The prefiltered sky, which each hour renders again. */
  private environment: RenderTarget | null = null;

  constructor(
    private readonly scene: Scene,
    renderer: Renderer,
  ) {
    const { sun } = this;
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 1, far: 70 });
    // Its map's texels are about a centimetre across: depth tested two of them out along the normal, a surface does not
    // shadow itself in stripes, which crawl as the camera moves.
    sun.shadow.normalBias = 0.02;
    scene.add(sun);
    scene.backgroundNode = radiance(positionWorldDirection, this.zenith, this.horizon, this.ground.rgb);
    scene.fogNode = fog(this.horizon, rangeFogFactor(60, 400));
    // The environment's ground grey, of the lawn's brightness: the light a room takes from the garden through its
    // windows, which does not tint its ceilings green.
    const dome = new MeshBasicNodeMaterial({ side: BackSide });
    dome.colorNode = radiance(normalWorld.negate(), this.zenith, this.horizon, vec3(luminance(this.ground)));
    this.dome = new Scene().add(new Mesh(new SphereGeometry(10, 32, 16), dome));
    this.pmrem = new PMREMGenerator(renderer);
  }

  /** Light the scene at `hour`. */
  set(hour: number): void {
    const turn = ((hour - 6) / 15) * Math.PI;
    const height = Math.sin(turn);
    const sun = SUN * SKY * MathUtils.smoothstep(height, sinDeg(-0.8), sinDeg(5));
    // Rising after dusk, 6° down, and full by the night, 12° down.
    const moon = MOON * SKY * MathUtils.smoothstep(-height, sinDeg(6), sinDeg(12));
    if (sun > 0) {
      // Its shadows framed by the shadow camera from at least 9.5° up.
      this.sun.position.set(-Math.cos(turn) * 22, 4 + Math.max(0, height) * 24, 9 + Math.max(0, height) * 4);
      // Orange low in the sky, fading over its last 5° as it sets.
      this.sun.color.set("#ffa060").lerp(new Color("#fff4e6"), MathUtils.clamp(height * 2.5, 0, 1));
    } else {
      // High in the south-west, raking across the house's front.
      this.sun.position.set(-16, 22, 14);
      this.sun.color.set("#9db4ff");
    }
    this.sun.intensity = sun || moon;
    this.sun.visible = this.sun.intensity > 0;
    // Dimming with the sun, and after it sets through twilight to night, 12° down.
    const day = height > 0 ? Math.min(1, 0.04 + 1.5 * height) : 0.04 * MathUtils.smoothstep(height, sinDeg(-12), 0);
    this.sky = SKY * Math.max(NIGHT, day);
    const night = MathUtils.smoothstep(-height, sinDeg(2), sinDeg(12));
    const dusk = MathUtils.clamp(1 - height * 4, 0, 1) * (1 - night);
    const zenith = ZENITH.clone()
      .lerp(NIGHT_ZENITH, night)
      .multiplyScalar(this.sky / Math.PI);
    const horizon = HORIZON.clone()
      .lerp(DUSK, dusk)
      .lerp(NIGHT_HORIZON, night)
      .multiplyScalar(this.sky / Math.PI);
    this.zenith.value.copy(zenith);
    this.horizon.value.copy(horizon);
    // The sky's light runs from the horizon to the zenith, a fifth of one and four fifths of the other.
    const sky = horizon.multiplyScalar(0.2 * Math.PI).add(zenith.multiplyScalar(0.8 * Math.PI));
    // The sun's or moon's light on open ground, from its height.
    const direct = this.sun.color.clone().multiplyScalar(this.sun.intensity * this.sun.position.clone().normalize().y);
    const outside = direct.clone().add(sky);
    this.skyColor.copy(sky).multiplyScalar(1 / luminanceOf(sky));
    this.outside = this.sky + luminanceOf(direct);
    this.outsideColor.copy(outside).multiplyScalar(1 / luminanceOf(outside));
    // The lawn lit by them.
    this.ground.value
      .copy(outside)
      .multiply(GROUND)
      .multiplyScalar(1 / Math.PI);
    this.environment?.dispose();
    this.environment = this.pmrem.fromScene(this.dome, 0, 0.1, 100);
    this.scene.environment = this.environment.texture;
  }
}
