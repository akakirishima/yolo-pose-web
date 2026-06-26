import type { InferenceSession } from "onnxruntime-web";
import type { Detection, Keypoint } from "./SkeletonRenderer";

const MODEL_SIZE = 320;
// 320x320: 40*40 + 20*20 + 10*10 = 2100
const NUM_PROPOSALS = 2100;

let session: InferenceSession | null = null;

export async function loadModel(onProgress?: (p: number) => void): Promise<void> {
  if (session) return;

  const ort = await import("onnxruntime-web");
  ort.env.wasm.wasmPaths = "/";
  ort.env.wasm.numThreads = 4;

  const response = await fetch("/models/yolov8n-pose.onnx");
  const total = Number(response.headers.get("content-length") ?? 0);
  const reader = response.body!.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total > 0 && onProgress) onProgress(received / total);
  }

  const buffer = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.length;
  }

  // Try WebGL (GPU) first for maximum speed, fall back to WASM
  session = await ort.InferenceSession.create(buffer.buffer as ArrayBuffer, {
    executionProviders: ["webgl", "wasm"],
    graphOptimizationLevel: "all",
  });
}

export async function runInference(
  imageData: ImageData,
  originalWidth: number,
  originalHeight: number,
  confThresh = 0.4,
  iouThresh = 0.45
): Promise<Detection[]> {
  if (!session) throw new Error("Model not loaded");

  const ort = await import("onnxruntime-web");
  const { data } = imageData;
  const n = MODEL_SIZE * MODEL_SIZE;

  // HWC -> CHW + normalize
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    input[i]         = data[i * 4]     / 255;
    input[n + i]     = data[i * 4 + 1] / 255;
    input[2 * n + i] = data[i * 4 + 2] / 255;
  }

  const tensor = new ort.Tensor("float32", input, [1, 3, MODEL_SIZE, MODEL_SIZE]);
  const result = await session!.run({ images: tensor });

  const output = result[Object.keys(result)[0]];
  const raw = output.data as Float32Array;

  const scaleX = originalWidth / MODEL_SIZE;
  const scaleY = originalHeight / MODEL_SIZE;
  const candidates: Detection[] = [];

  for (let i = 0; i < NUM_PROPOSALS; i++) {
    const conf = raw[4 * NUM_PROPOSALS + i];
    if (conf < confThresh) continue;

    const cx = raw[0 * NUM_PROPOSALS + i];
    const cy = raw[1 * NUM_PROPOSALS + i];
    const w  = raw[2 * NUM_PROPOSALS + i];
    const h  = raw[3 * NUM_PROPOSALS + i];

    const x1 = (cx - w / 2) * scaleX;
    const y1 = (cy - h / 2) * scaleY;
    const x2 = (cx + w / 2) * scaleX;
    const y2 = (cy + h / 2) * scaleY;

    const keypoints: Keypoint[] = [];
    for (let k = 0; k < 17; k++) {
      const kx = raw[(5 + k * 3)     * NUM_PROPOSALS + i] * scaleX;
      const ky = raw[(5 + k * 3 + 1) * NUM_PROPOSALS + i] * scaleY;
      const kc = raw[(5 + k * 3 + 2) * NUM_PROPOSALS + i];
      keypoints.push({ x: kx, y: ky, conf: kc });
    }

    candidates.push({ x1, y1, x2, y2, conf, keypoints });
  }

  return nms(candidates, iouThresh);
}

function iou(a: Detection, b: Detection): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const aArea = (a.x2 - a.x1) * (a.y2 - a.y1);
  const bArea = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (aArea + bArea - inter);
}

function nms(dets: Detection[], threshold: number): Detection[] {
  dets.sort((a, b) => b.conf - a.conf);
  const keep: Detection[] = [];
  const suppressed = new Set<number>();
  for (let i = 0; i < dets.length; i++) {
    if (suppressed.has(i)) continue;
    keep.push(dets[i]);
    for (let j = i + 1; j < dets.length; j++) {
      if (iou(dets[i], dets[j]) > threshold) suppressed.add(j);
    }
  }
  return keep;
}
