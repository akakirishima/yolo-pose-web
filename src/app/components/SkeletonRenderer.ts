// COCO 17 keypoint skeleton connections
const SKELETON: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

export interface Keypoint {
  x: number;
  y: number;
  conf: number;
}

export interface Detection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
  keypoints: Keypoint[];
}

export function drawDetections(
  ctx: CanvasRenderingContext2D,
  detections: Detection[],
  scaleX: number,
  scaleY: number
) {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);

  for (const det of detections) {
    const x1 = det.x1 * scaleX;
    const y1 = det.y1 * scaleY;
    const w = (det.x2 - det.x1) * scaleX;
    const h = (det.y2 - det.y1) * scaleY;

    // Red bounding box
    ctx.strokeStyle = "#ff0000";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, w, h);

    // Confidence label
    ctx.fillStyle = "#ff0000";
    ctx.font = "bold 14px monospace";
    ctx.fillText(`${(det.conf * 100).toFixed(0)}%`, x1 + 4, y1 - 4);

    // Skeleton bones
    ctx.strokeStyle = "#00ff00";
    ctx.lineWidth = 2;
    for (const [a, b] of SKELETON) {
      const kpA = det.keypoints[a];
      const kpB = det.keypoints[b];
      if (kpA.conf > 0.4 && kpB.conf > 0.4) {
        ctx.beginPath();
        ctx.moveTo(kpA.x * scaleX, kpA.y * scaleY);
        ctx.lineTo(kpB.x * scaleX, kpB.y * scaleY);
        ctx.stroke();
      }
    }

    // Keypoints
    for (const kp of det.keypoints) {
      if (kp.conf > 0.4) {
        ctx.fillStyle = "#ffff00";
        ctx.beginPath();
        ctx.arc(kp.x * scaleX, kp.y * scaleY, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
