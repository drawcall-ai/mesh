import type { MergedMesh } from "@drawcall/mesh";
import { mix, normalWorld, positionWorldDirection, uniform } from "three/tsl";
import {
  BackSide,
  Color,
  DirectionalLight,
  MathUtils,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  Scene,
  SphereGeometry,
  type CubeRenderTarget,
  type Node,
  type Renderer,
} from "three/webgpu";
import { SKY } from "./house.ts";

/** The height of a sun `angle` degrees above the horizon, the sine of its elevation. */
const heightAt = (angle: number) => Math.sin(MathUtils.degToRad(angle));
/** Civil twilight: the sun 6° below the horizon. */
const TWILIGHT = heightAt(6);
/** About 0.7 lux of moonlight, of the noon sky's 10 000. */
const MOONLIGHT = 0.00007;
/**
 * The sky's and the sun's light at noon: the sun four times the sky, for a clear day's shadows, short of its real tenfold,
 * which would wash out its patches on the floor of a room exposed for the sky's light through its windows.
 */
const NOON = { sky: SKY, sun: 4 * SKY };
/** The exposure outside at noon, which renders a sunlit white wall just short of white. */
const SUNLIT = 0.35;
/**
 * The light on a room's walls: about 5 % of the sky's irradiance gets in through the windows, and a lamp gives its
 * candela over the square of the 2 m to them. The exposure renders `WELL_LIT` as a well-lit room.
 */
const [SKY_SHARE, LAMP_DISTANCE, WELL_LIT] = [0.052, 2, 1.875];
/**
 * The sky's radiance by day, deep blue overhead and pale at the horizon, warm round a setting sun, and moonlit by night,
 * blue all the way, as shares of its irradiance over π; and the lawn's colour, which the ground below the horizon
 * reflects.
 */
const DAY = { zenith: new Color().setRGB(0.3, 0.48, 1), horizon: new Color().setRGB(0.75, 0.84, 1) };
const [SUNSET, MOON] = [new Color().setRGB(1.25, 0.66, 0.38), new Color().setRGB(0.58, 0.78, 1.3)];
const LAWN = new Color("#6f7d4f");

/**
 * The house's sun and sky through the day, the light its inside bakes the sky's share of and its lamps', and the
 * exposures an eye adapts to them, outside and inside, for the merged scene and the original, whose rooms take the
 * whole sky, as nothing shades them. The sky is one gradient, the background and, prefiltered, the environment that
 * lights the outside, so that what lights a surface is what it reflects.
 */
export class Daylight {
  readonly sun = new DirectionalLight();
  readonly exposures = { outside: { merged: 1, original: 1 }, inside: { merged: 1, original: 1 } };
  /** The sky's radiance overhead, at the horizon, and the ground's below it. */
  private readonly zenith = uniform(new Color());
  private readonly horizon = uniform(new Color());
  private readonly ground = uniform(new Color());
  /** The sky's irradiance on the ground, which the inside's sky light and the exposures follow. */
  private skyIrradiance = 0;
  private readonly sky = new Scene();
  private readonly pmrem: PMREMGenerator;
  /** The sky prefiltered, made again each hour into the same target. */
  private environment: CubeRenderTarget | null = null;
  private height = 1;
  private lampShare = 1;

  constructor(
    renderer: Renderer,
    private readonly scene: Scene,
    private readonly inside: MergedMesh,
    /** A lamp's intensity in full. */
    private readonly lamp: number,
  ) {
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    Object.assign(this.sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 1, far: 70 });
    // Its map's texels are about a centimetre across: depth tested two of them out along the normal, a surface does not
    // shadow itself in stripes, which crawl as the camera moves.
    this.sun.shadow.normalBias = 0.02;
    scene.add(this.sun);
    scene.backgroundNode = this.radiance(positionWorldDirection);
    const dome = new MeshBasicNodeMaterial({ side: BackSide });
    dome.colorNode = this.radiance(normalWorld.negate());
    this.sky.add(new Mesh(new SphereGeometry(10, 32, 16), dome));
    this.pmrem = new PMREMGenerator(renderer);
  }

  /**
   * The sun and sky at `hour`, rising in the east at 6 and setting in the west at 21: the sky dims as the sun sinks, to
   * 4 % at sunset, then through civil twilight a hundred times more, to moonlight.
   */
  setHour(hour: number): void {
    const { sun, scene } = this;
    const turn = ((hour - 6) / 15) * Math.PI;
    const height = (this.height = Math.sin(turn));
    const up = Math.max(0, height);
    // Its shadows from at least 9.5° up, which the shadow camera frames.
    sun.position.set(-Math.cos(turn) * 22, 4 + up * 24, 9 + up * 4);
    // A low sun turns orange and fades over its last 5°, its disc setting about 0.8° below the horizon, as the air bends
    // its light. The horizon round it warms, and the sky turns to moonlight once the sun is 6° below the horizon.
    sun.color.copy(new Color("#ffb070").lerp(new Color("white"), Math.min(1, up * 2.5)));
    sun.intensity = NOON.sun * MathUtils.smoothstep(height, heightAt(-0.8), heightAt(5));
    const warm = Math.max(0, 1 - Math.abs(height) / heightAt(8));
    const night = MathUtils.clamp(-height / TWILIGHT, 0, 1);
    const day = Math.max(MOONLIGHT, height > 0 ? Math.min(1, 0.04 + 1.5 * height) : 0.04 * 100 ** (height / TWILIGHT));
    this.skyIrradiance = NOON.sky * day;
    const radiance = this.skyIrradiance / Math.PI;
    const zenith = DAY.zenith.clone().lerp(MOON, night);
    const horizon = DAY.horizon.clone().lerp(SUNSET, warm).lerp(MOON, night);
    this.zenith.value.copy(zenith).multiplyScalar(radiance);
    this.horizon.value.copy(horizon).multiplyScalar(radiance);
    // A window sees the sky near the horizon most, and the inside its light. The lawn takes the sky's irradiance, under a
    // sky that runs from the horizon to the zenith by the root of the height, a fifth of one and four of the other, and
    // the sun's.
    this.inside.skyLight.value.copy(horizon).multiplyScalar(this.skyIrradiance);
    const irradiance = horizon.multiplyScalar(0.2).add(zenith.multiplyScalar(0.8)).multiplyScalar(this.skyIrradiance);
    this.ground.value
      .copy(irradiance.add(sun.color.clone().multiplyScalar(sun.intensity * up)))
      .multiply(LAWN)
      .multiplyScalar(1 / Math.PI);
    this.environment = this.pmrem.fromScene(this.sky, 0, 0.1, 100, { renderTarget: this.environment });
    scene.environment = this.environment.texture;
    this.adapt();
  }

  /** The baked lamps at `share` of their brightness. */
  setLamps(share: number): void {
    this.inside.lampIntensity.value = this.lampShare = share;
    this.adapt();
  }

  /** The sky's radiance along `direction`: the zenith's paling to the horizon's, and the ground's below a soft horizon. */
  private radiance(direction: Node<"vec3">): Node<"vec3"> {
    const y = direction.normalize().y;
    return mix(this.ground, mix(this.horizon, this.zenith, y.max(0).sqrt()), y.mul(30).add(0.5).clamp());
  }

  /**
   * The exposures, adapted to the light where the eye stands from what they are at noon, `part` of the way, as auto
   * exposure does, so that dusk and night look darker; indoors at most 7 stops past noon's, as auto exposure clamps its
   * range: an unlit room at night stays dark rather than showing its windows as a day's sky. Outside adapts further, from
   * the sun at noon down to the moon.
   */
  private adapt(): void {
    const { sun, exposures } = this;
    const lit = (this.lampShare * this.lamp) / LAMP_DISTANCE ** 2;
    const adapted = (light: number, atNoon: number, exposure: number, part = 0.7, stops = 7) => exposure * Math.min((atNoon / light) ** part, 2 ** stops);
    const room = NOON.sky * SKY_SHARE;
    exposures.inside.merged = adapted(this.skyIrradiance * SKY_SHARE + lit, room, WELL_LIT / room);
    exposures.inside.original = adapted(this.skyIrradiance + lit, NOON.sky, WELL_LIT / NOON.sky);
    // Outside, the light on the ground: the sky's, and the sun's by its height.
    const ground = this.skyIrradiance + sun.intensity * Math.max(0, this.height);
    exposures.outside.merged = exposures.outside.original = adapted(ground, NOON.sky + NOON.sun, SUNLIT, 0.78, Infinity);
  }
}
