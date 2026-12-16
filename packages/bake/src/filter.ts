import { FILL, type Texels } from "./texels.ts";
import { AT, TRACED } from "./trace/tracer.ts";

/** Direct light and open sky blur together. After composition the same four lanes hold light and AO.
 * Known texels carry their chart, unknown ones -(chart + 2), and padding -1. */
const SHADER = /* wgsl */ `
struct Cell { light: vec4f, bent: vec3f, chart: i32 }
@group(0) @binding(0) var<storage, read> src: array<Cell>;
@group(0) @binding(1) var<storage, read_write> dst: array<Cell>;
@group(0) @binding(2) var<storage, read> slow: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

fn blur(i: u32, at: u32, extent: u32, step: u32) {
  let c = src[i];
  var sum = c.light;
  var count = 1.0;
  if (c.chart >= 0) {
    if (at > 0u && src[i - step].chart == c.chart) { sum += src[i - step].light; count += 1.0; }
    if (at + 1u < extent && src[i + step].chart == c.chart) { sum += src[i + step].light; count += 1.0; }
  }
  dst[i] = Cell(sum / count, c.bent, c.chart);
}

@compute @workgroup_size(64)
fn horizontal(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < width * height) { blur(id.x, id.x % width, width, 1u); }
}

@compute @workgroup_size(64)
fn vertical(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < width * height) { blur(id.x, id.x / width, height, width); }
}

// Nine smoothed planes in triples: bounce RGB, sky (open, far, near), and leaving direction XYZ.
fn triple(i: u32) -> vec3f { return vec3f(slow[i], slow[i + points], slow[i + 2u * points]); }

@compute @workgroup_size(64)
fn compose(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= width * height) { return; }
  let c = src[i];
  if (c.chart < 0) { dst[i] = c; return; }
  let p = u32(c.bent.x);
  let sky = triple(p + 3u * points);
  var ao = sky.z;
  if (sky.x > 0.0) { ao += c.light.w * sky.y / sky.x; }
  var bent = vec3f(0.0);
  let carried = sky.y + sky.z;
  if (carried > 1e-6) {
    let mean = triple(p + 6u * points) / carried;
    bent = mean / max(1.0, length(mean));
  }
  dst[i] = Cell(vec4f(c.light.xyz + triple(p), ao), bent, c.chart);
}

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= width * height) { return; }
  let c = src[i];
  if (c.chart >= 0) { dst[i] = c; return; }
  let x = i32(i % width);
  let y = i32(i / width);
  var chart = -c.chart - 2;
  var count = 0.0;
  var light = vec4f(0.0);
  var bent = vec3f(0.0);
  for (var v = max(0, y - 1); v <= min(i32(height) - 1, y + 1); v++) {
    for (var u = max(0, x - 1); u <= min(i32(width) - 1, x + 1); u++) {
      let n = src[u32(v) * width + u32(u)];
      if (n.chart < 0) { continue; }
      if (chart < 0) { chart = n.chart; }
      if (n.chart != chart) { continue; }
      light += n.light;
      bent += n.bent;
      count += 1.0;
    }
  }
  if (count > 0.0) { dst[i] = Cell(light / count, bent / count, chart); }
  else { dst[i] = c; }
}

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= width * height) { return; }
  for (var k = 0u; k < 4u; k++) { result[7u * i + k] = src[i].light[k]; }
  for (var k = 0u; k < 3u; k++) { result[7u * i + 4u + k] = src[i].bent[k]; }
}`;

/** Both light and AO, radius one. Return undefined when one atlas cannot fit a storage binding. */
export async function filterMap(device: GPUDevice, { width, height, charts, indices }: Texels, traced: Float32Array, smooth: Float32Array[]) {
  const size = width * height;
  const points = indices.length;
  const groups = Math.ceil(size / 64);
  const bytes = size * 32; // Cell holds eight 32-bit words.
  const planeBytes = points * smooth.length * Float32Array.BYTES_PER_ELEMENT;
  // Use the same filter on devices with larger limits. Staying within WebGPU's base limits also bounds
  // the two atlases, smoothed channels and readback to less than 512 MiB together.
  if (
    !points ||
    groups > Math.min(65535, device.limits.maxComputeWorkgroupsPerDimension) ||
    Math.max(bytes, planeBytes) > Math.min(128 << 20, device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)
  )
    return;
  const buffers: GPUBuffer[] = [];
  function buffer(size: number, usage: number, mappedAtCreation = false) {
    const b = device.createBuffer({ size, usage, mappedAtCreation });
    buffers.push(b);
    return b;
  }
  try {
    const module = device.createShaderModule({ code: `const width=${width}u; const height=${height}u; const points=${points}u;\n` + SHADER });
    const pipeline = (entryPoint: string) => device.createComputePipeline({ layout: "auto", compute: { module, entryPoint } });
    const horizontal = pipeline("horizontal"),
      vertical = pipeline("vertical"),
      fill = pipeline("fill");
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    let src = buffer(bytes, storage, true);
    let dst = buffer(bytes, storage);
    const data = src.getMappedRange();
    const values = new Float32Array(data);
    const ids = new Int32Array(data);
    for (let i = 0; i < size; i++) ids[8 * i + 7] = -charts[i] - 2;
    for (let p = 0; p < points; p++) {
      const t = TRACED * p;
      if (Number.isNaN(traced[t + AT.open])) continue;
      const i = indices[p];
      const at = 8 * i;
      for (let k = 0; k < 3; k++) values[at + k] = traced[t + AT.direct + k];
      values[at + 3] = traced[t + AT.open];
      // Until composition the bent direction is unused. Its first float can index every point of an atlas this size.
      values[at + 4] = p;
      ids[at + 7] = charts[i];
    }
    src.unmap();
    const planes = buffer(planeBytes, GPUBufferUsage.STORAGE, true);
    const mapped = new Float32Array(planes.getMappedRange());
    smooth.forEach((plane, k) => mapped.set(plane, k * points));
    planes.unmap();
    const encoder = device.createCommandEncoder();
    // Each pass reads the previous pass in full. Pack reuses the spare atlas for its seven floats per texel.
    function dispatch(kernel: GPUComputePipeline, output = 1, extra?: GPUBuffer) {
      const entries = [
        { binding: 0, resource: { buffer: src } },
        { binding: output, resource: { buffer: dst } },
      ];
      if (extra) entries.push({ binding: 2, resource: { buffer: extra } });
      const pass = encoder.beginComputePass();
      pass.setPipeline(kernel);
      pass.setBindGroup(0, device.createBindGroup({ layout: kernel.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(groups);
      pass.end();
      [src, dst] = [dst, src];
    }
    for (let i = 0; i < 2; i++) {
      dispatch(horizontal);
      dispatch(vertical);
    }
    dispatch(pipeline("compose"), 1, planes);
    for (let i = 0; i < FILL; i++) dispatch(fill);
    dispatch(pipeline("pack"), 3);
    const read = buffer(size * 28, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    encoder.copyBufferToBuffer(src, 0, read, 0, read.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    return new Float32Array(read.getMappedRange().slice(0));
  } finally {
    for (const b of buffers) b.destroy();
  }
}
