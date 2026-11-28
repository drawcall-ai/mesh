import { mix, normalWorld, positionWorldDirection, uniform } from "three/tsl";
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

// The house's day: one sky and sun at an hour, which light the outside as the scene's background, environment and
// sun, and the rooms through their AO and windows, so that the rooms follow the hour with nothing of their own.

/** The sun's irradiance, four times the sky's: a clear day's shadows, short of its real tenfold, which would wash out its patches on a room's floor. */
const SUN = 4;
/**
 * The sky's radiance, blue overhead and pale at the horizon, as shares of its irradiance over π, the horizon
 * warming as the sun sets; and the colour of the ground round the house, lawns, paths and walls, which the ground below
 * the horizon reflects: a lawn's green, greyed, which would tint every ceiling the ground lights through a window.
 */
const [ZENITH, HORIZON, DUSK, GROUND] = [
  new Color().setRGB(0.42, 0.58, 1),
  new Color().setRGB(0.8, 0.87, 1),
  new Color().setRGB(1, 0.62, 0.42),
  new Color("#6f7d4f").lerp(new Color("#767676"), 0.7),
];
/** The sky's irradiance on a clear night, a share of the day's. */
const NIGHT = 0.002;

/** The sky's radiance along `direction`, of colours `zenith`, `horizon` and `ground`: the zenith's paling to the horizon's, and the ground's below a soft horizon. */
function radiance(direction: Node<"vec3">, zenith: Node<"color">, horizon: Node<"color">, ground: Node<"color">): Node<"vec3"> {
  const y = direction.normalize().y;
  return mix(ground, mix(horizon, zenith, y.max(0).sqrt()), y.mul(30).add(0.5).clamp());
}

/**
 * The sky and sun of `scene` at an hour, the sun rising in the east at 6 and setting in the west at 21: the sky as its
 * background and, prefiltered, its environment, so that what lights a surface is what it reflects, and the sun, whose
 * shadow map covers the garden.
 */
export class Daylight {
  readonly sun = new DirectionalLight();
  /** The sky's irradiance on open ground, which dims as the sun sinks. */
  sky = 0;
  /** The irradiance on open ground, the sky's and the sun's. */
  outside = 0;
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
    scene.backgroundNode = radiance(positionWorldDirection, this.zenith, this.horizon, this.ground);
    const dome = new MeshBasicNodeMaterial({ side: BackSide });
    dome.colorNode = radiance(normalWorld.negate(), this.zenith, this.horizon, this.ground);
    this.dome = new Scene().add(new Mesh(new SphereGeometry(10, 32, 16), dome));
    this.pmrem = new PMREMGenerator(renderer);
  }

  /** Light the scene at `hour`. */
  set(hour: number): void {
    const turn = ((hour - 6) / 15) * Math.PI;
    const height = Math.sin(turn);
    // Its shadows framed by the shadow camera from at least 9.5° up.
    this.sun.position.set(-Math.cos(turn) * 22, 4 + Math.max(0, height) * 24, 9 + Math.max(0, height) * 4);
    // Orange low in the sky, fading over its last 5° as it sets.
    this.sun.color.set("#ffb070").lerp(new Color("white"), MathUtils.clamp(height * 2.5, 0, 1));
    const sun = SUN * SKY * MathUtils.smoothstep(height, Math.sin(MathUtils.degToRad(-0.8)), Math.sin(MathUtils.degToRad(5)));
    this.sun.intensity = sun;
    this.sun.visible = sun > 0;
    // Dimming with the sun, and after it sets through twilight to night, 12° down.
    const day = height > 0 ? Math.min(1, 0.04 + 1.5 * height) : 0.04 * MathUtils.smoothstep(height, Math.sin(MathUtils.degToRad(-12)), 0);
    this.sky = SKY * Math.max(NIGHT, day);
    this.outside = this.sky + sun * Math.max(0, height);
    const zenith = ZENITH.clone().multiplyScalar(this.sky / Math.PI);
    const horizon = HORIZON.clone()
      .lerp(DUSK, MathUtils.clamp(1 - height * 4, 0, 1) * MathUtils.smoothstep(height, Math.sin(MathUtils.degToRad(-8)), 0))
      .multiplyScalar(this.sky / Math.PI);
    this.zenith.value.copy(zenith);
    this.horizon.value.copy(horizon);
    // The ground lit by the sky, which runs from the horizon to the zenith, a fifth of one and four fifths of the other,
    // and by the sun at its height.
    this.ground.value
      .copy(horizon.multiplyScalar(0.2 * Math.PI).add(zenith.multiplyScalar(0.8 * Math.PI)))
      .add(this.sun.color.clone().multiplyScalar(sun * Math.max(0, height)))
      .multiply(GROUND)
      .multiplyScalar(1 / Math.PI);
    this.environment?.dispose();
    this.environment = this.pmrem.fromScene(this.dome, 0, 0.1, 100);
    this.scene.environment = this.environment.texture;
  }
}
