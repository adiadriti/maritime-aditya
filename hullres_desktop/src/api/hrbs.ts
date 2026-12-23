/**
 * Zero-copy 4-byte-aligned HRBS binary 3D mesh decoder for Three.js / React-Three-Fiber.
 */

export interface HRBSBufferDescriptor {
  dtype: "float32" | "uint32";
  shape: number[];
  length: number;
  relByteOffset: number;
  byteLength: number;
}

export interface DecodedHRBS<TMeta = Record<string, any>> {
  meta: TMeta;
  buffers: Record<string, Float32Array | Uint32Array>;
}

const textDecoder = new TextDecoder("utf-8");

export function decodeHRBS<TMeta = Record<string, any>>(arrayBuffer: ArrayBuffer): DecodedHRBS<TMeta> {
  if (arrayBuffer.byteLength < 12) {
    throw new Error("HRBS buffer too small");
  }
  const dv = new DataView(arrayBuffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "HRBS") {
    throw new Error(`Unexpected binary mesh magic: ${magic}`);
  }
  const version = dv.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported HRBS version: ${version}`);
  }
  const headerLen = dv.getUint32(8, true);
  if (12 + headerLen > arrayBuffer.byteLength) {
    throw new Error(`HRBS header length (${headerLen}) exceeds buffer byteLength (${arrayBuffer.byteLength})`);
  }
  const headerBytes = new Uint8Array(arrayBuffer, 12, headerLen);
  const envelope = JSON.parse(textDecoder.decode(headerBytes)) as {
    meta: TMeta;
    buffers: Record<string, HRBSBufferDescriptor>;
  };

  const dataStart = 12 + headerLen;
  const outBuffers: Record<string, Float32Array | Uint32Array> = {};
  for (const [name, desc] of Object.entries(envelope.buffers || {})) {
    const absOffset = dataStart + desc.relByteOffset;
    if (!Number.isInteger(absOffset) || absOffset < dataStart) {
      throw new Error(`HRBS buffer "${name}" has invalid byte offset (${absOffset})`);
    }
    if (absOffset % 4 !== 0) {
      throw new Error(`HRBS buffer "${name}" byte offset (${absOffset}) is not 4-byte aligned`);
    }
    const spanBytes = Math.max(Number(desc.byteLength ?? 0), Number(desc.length ?? 0) * 4);
    if (!Number.isFinite(spanBytes) || spanBytes < 0 || absOffset + spanBytes > arrayBuffer.byteLength) {
      throw new Error(
        `HRBS buffer "${name}" range [${absOffset}, ${absOffset + spanBytes}) exceeds buffer byteLength (${arrayBuffer.byteLength})`
      );
    }
    if (desc.dtype === "uint32") {
      outBuffers[name] = new Uint32Array(arrayBuffer, absOffset, desc.length);
    } else {
      outBuffers[name] = new Float32Array(arrayBuffer, absOffset, desc.length);
    }
  }
  return {
    meta: envelope.meta,
    buffers: outBuffers,
  };
}
