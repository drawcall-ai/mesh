// The draft WebGPU resource tables, which @webgpu/types does not have yet: what this package calls of them.

interface GPUResourceTable {
  insert(resource: GPUTexture | GPUTextureView | GPUSampler): number;
  remove(slot: number): void;
  destroy(): void;
}

interface GPUDevice {
  createResourceTable?(descriptor: { size: number; label?: string }): GPUResourceTable;
}

interface GPUPipelineLayoutDescriptor {
  usesResourceTable?: boolean;
}

interface GPURenderPassDescriptor {
  resourceTable?: GPUResourceTable;
}

interface GPUComputePassEncoder {
  setResourceTable?(table: GPUResourceTable | null): void;
}
