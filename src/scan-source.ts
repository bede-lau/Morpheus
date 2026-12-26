import { PackedSplats, SplatFileType } from '@sparkjsdev/spark';
import { compileScan } from './scan-compiler';

export type ScanSource = { file: File; matrix: number[] };
export type ScanRequest = {
  id: number;
  file?: File;
  up: 'auto' | 'x' | '-x' | 'y' | '-y' | 'z' | '-z';
  scale: number;
};
export type ScanReply = { id: number } & (
  | { result: ReturnType<typeof compileScan> }
  | { error: string; retryable: boolean }
);

const maxCount = 3_000_000;
const maxBytes = 128 * 1024 ** 2;
const malformed = 'The scan is incomplete or malformed. Export it again as a Gaussian splat.';

function checkCount(count: number) {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error(malformed);
  if (count > maxCount) throw new Error('Reduce the scan to 3 million splats or fewer.');
  return count;
}

// Packing can silently clamp a NaN scale or colour to zero. Check floating
// values in their original representations before that information is lost.
function inspectPly(view: DataView) {
  const header = new TextDecoder().decode(new Uint8Array(view.buffer, 0, Math.min(65536, view.byteLength)));
  const end = header.match(/^end_header\r?\n/m);
  if (!end || !/^ply\r?\nformat binary_little_endian 1\.0\r?\n/.test(header)) {
    throw new Error('Use a binary little-endian Gaussian PLY with a complete header.');
  }
  const sizes: Record<string, number> = {
    char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
    int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
  };
  let count = 0, offset = end.index! + end[0].length;
  for (const element of header.slice(0, end.index).split(/^element /m).slice(1)) {
    const [declaration, ...fields] = element.trim().split(/\r?\n/);
    const [name, length] = declaration.trim().split(/\s+/);
    const rows = checkCount(Number(length));
    const keys = new Set<string>();
    const floats: number[] = [], doubles: number[] = [];
    let stride = 0;
    for (const field of fields) {
      const [kind, type, key] = field.trim().split(/\s+/);
      if (!kind || kind === 'comment' || kind === 'obj_info') continue;
      if (kind !== 'property' || !key || !Object.hasOwn(sizes, type) || keys.has(key)) throw new Error(malformed);
      keys.add(key);
      if (type === 'float' || type === 'float32') floats.push(stride);
      if (type === 'double' || type === 'float64') doubles.push(stride);
      stride += sizes[type];
    }
    if (name === 'vertex') {
      if (count) throw new Error(malformed);
      count = rows;
      if (!['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'].every(k => keys.has(k))
          && !['packed_position', 'packed_rotation', 'packed_scale', 'packed_color'].every(k => keys.has(k))) {
        throw new Error('This looks like a mesh or point cloud. Choose a Gaussian splat PLY.');
      }
    }
    if (!stride || offset + rows * stride > view.byteLength) throw new Error(malformed);
    for (let row = 0; row < rows; row++, offset += stride) {
      for (const field of floats) if (!Number.isFinite(view.getFloat32(offset + field, true))) throw new Error(malformed);
      for (const field of doubles) if (!Number.isFinite(view.getFloat64(offset + field, true))) throw new Error(malformed);
    }
  }
  if (offset !== view.byteLength) throw new Error(malformed);
  return checkCount(count);
}

// Validate declared sizes before giving untrusted data to Spark's WASM decoder.
async function inspect(file: File, bytes: ArrayBuffer) {
  const view = new DataView(bytes);
  switch (file.name.split('.').pop()?.toLowerCase()) {
    case 'splat': {
      const count = checkCount(file.size / 32);
      for (let offset = 0; offset < file.size; offset += 32) {
        for (let j = 0; j < 24; j += 4) {
          const v = view.getFloat32(offset + j, true);
          if (!Number.isFinite(v) || (j >= 12 && v <= 0)) throw new Error(malformed);
        }
      }
      return { fileType: SplatFileType.SPLAT, count };
    }
    case 'ply': return { fileType: SplatFileType.PLY, count: inspectPly(view) };
    case 'ksplat': {
      if (file.size < 4096 || view.getUint8(0) !== 0 || view.getUint8(1) !== 1) {
        throw new Error('Use a KSPLAT v0.1 file with a complete header.');
      }
      const sections = view.getUint32(4, true);
      const capacity = checkCount(view.getUint32(12, true));
      const count = checkCount(view.getUint32(16, true));
      if (count > capacity || !sections || view.getUint32(8, true) > sections ||
          file.size < 4096 + 1024 * sections + 16 * count) throw new Error(malformed);
      return { fileType: SplatFileType.KSPLAT, count };
    }
    case 'spz': {
      let header = view;
      if (view.getUint16(0) === 0x1f8b) {
        // Bound gzip expansion even when an archive makes a false size declaration.
        const reader = file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
        const prefix = new Uint8Array(16);
        let size = 0;
        try {
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            if (size < 16) prefix.set(value.subarray(0, 16 - size), size);
            size += value.length;
            if (size > 2 * maxBytes) throw new Error('Expanded scan exceeds 256 MiB.');
          }
        } catch {
          await reader.cancel().catch(() => {});
          throw new Error('The SPZ archive is damaged or expands past 256 MiB.');
        }
        header = new DataView(prefix.buffer);
      }
      if (header.getUint32(0, true) !== 0x5053474e) throw new Error(malformed);
      return { fileType: SplatFileType.SPZ, count: checkCount(header.getUint32(8, true)) };
    }
    default: throw new Error('Choose a .ply, .spz, .splat or .ksplat file.');
  }
}

async function decode(file: File) {
  if (file.size > maxBytes) throw new Error('Choose a scan up to 128 MiB.');
  if (file.size < 16) throw new Error(malformed);
  const fileBytes = await file.arrayBuffer();
  const { fileType, count } = await inspect(file, fileBytes);
  const cloud = new PackedSplats({ fileBytes, fileType, fileName: file.name });
  try {
    await cloud.initialized;
    if (cloud.numSplats !== count) throw new Error(malformed);
    const xyz = new Float32Array(count * 3);
    let n = 0;
    cloud.forEachSplat((_i, p, s, _q, opacity) => {
      if (!Number.isFinite(p.x + p.y + p.z + s.x + s.y + s.z + opacity)) throw new Error(malformed);
      if (opacity < .3) return;
      xyz[n++] = p.x;
      xyz[n++] = p.y;
      xyz[n++] = p.z;
    });
    if (!n) throw new Error(malformed);
    return xyz.subarray(0, n);
  } catch {
    throw new Error(malformed);
  } finally {
    cloud.dispose();
  }
}

// This module runs in a dedicated worker. Keep centres here across calibration
// changes, never transfer the scan to the training service.
let points: Promise<Float32Array>;
let name: string;
self.onmessage = async ({ data }: MessageEvent<ScanRequest>) => {
  const { id, file, up, scale } = data;
  if (file) {
    name = file.name.replace(/\.[^.]+$/, '').replace(/[_\p{C}\p{Z}]+/gu, ' ').trim().slice(0, 64) || 'My room';
    points = decode(file);
  }
  let retryable = false;
  try {
    const xyz = await points;
    retryable = true;
    const result = compileScan(xyz, { name, up, scale });
    self.postMessage({ id, result } satisfies ScanReply);
  } catch (err) {
    self.postMessage({ id, error: err instanceof Error ? err.message : malformed, retryable } satisfies ScanReply);
  }
};
