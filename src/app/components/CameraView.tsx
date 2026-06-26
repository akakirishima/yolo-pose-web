"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { loadModel, runInference } from "./YoloPoseDetector";
import { drawDetections } from "./SkeletonRenderer";

type Status = "idle" | "loading" | "running" | "error";

export default function CameraView() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const animRef = useRef<number>(0);
  const runningRef = useRef(false);

  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [fps, setFps] = useState(0);
  const [error, setError] = useState("");

  const startCamera = useCallback(async () => {
    setStatus("loading");
    setProgress(0);

    try {
      // Load model
      await loadModel((p) => setProgress(p));

      // Start camera
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 640 },
          height: { ideal: 640 },
        },
        audio: false,
      });

      const video = videoRef.current!;
      video.srcObject = stream;
      await new Promise<void>((res) => {
        video.onloadedmetadata = () => { video.play(); res(); };
      });

      setStatus("running");
      runningRef.current = true;

      const offCanvas = canvasRef.current!;
      const overlay = overlayRef.current!;
      const offCtx = offCanvas.getContext("2d", { willReadFrequently: true })!;
      const overlayCtx = overlay.getContext("2d")!;

      // Fixed 640x640 input canvas for model
      offCanvas.width = 640;
      offCanvas.height = 640;

      let lastTime = performance.now();
      let frameCount = 0;

      const loop = async () => {
        if (!runningRef.current) return;

        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (vw === 0 || vh === 0) {
          animRef.current = requestAnimationFrame(loop);
          return;
        }

        overlay.width = overlay.offsetWidth;
        overlay.height = overlay.offsetHeight;

        // Draw video scaled to 640x640 for model input
        offCtx.drawImage(video, 0, 0, 640, 640);
        const imageData = offCtx.getImageData(0, 0, 640, 640);

        try {
          const dets = await runInference(imageData, vw, vh);
          const scaleX = overlay.width / vw;
          const scaleY = overlay.height / vh;
          drawDetections(overlayCtx, dets, scaleX, scaleY);
        } catch {
          // skip frame on inference error
        }

        frameCount++;
        const now = performance.now();
        if (now - lastTime >= 1000) {
          setFps(Math.round(frameCount * 1000 / (now - lastTime)));
          frameCount = 0;
          lastTime = now;
        }

        animRef.current = requestAnimationFrame(loop);
      };

      animRef.current = requestAnimationFrame(loop);
    } catch (e) {
      setStatus("error");
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    return () => {
      runningRef.current = false;
      cancelAnimationFrame(animRef.current);
      const video = videoRef.current;
      if (video?.srcObject) {
        (video.srcObject as MediaStream).getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  return (
    <div className="relative w-full h-dvh bg-black overflow-hidden">
      {/* Camera feed */}
      <video
        ref={videoRef}
        className="absolute inset-0 w-full h-full object-cover"
        playsInline
        muted
      />

      {/* Hidden canvas for frame capture */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Overlay canvas for drawing */}
      <canvas
        ref={overlayRef}
        className="absolute inset-0 w-full h-full"
      />

      {/* FPS counter */}
      {status === "running" && (
        <div className="absolute top-4 right-4 bg-black/60 text-green-400 font-mono text-sm px-2 py-1 rounded">
          {fps} FPS
        </div>
      )}

      {/* Start / Loading / Error overlay */}
      {status !== "running" && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/80">
          {status === "idle" && (
            <button
              onClick={startCamera}
              className="px-8 py-4 bg-red-600 text-white text-xl font-bold rounded-2xl active:bg-red-700"
            >
              カメラ起動
            </button>
          )}

          {status === "loading" && (
            <div className="flex flex-col items-center gap-4 w-3/4">
              <div className="text-white text-lg font-mono">
                {progress < 1 ? `モデル読込中… ${Math.round(progress * 100)}%` : "推論エンジン初期化中…"}
              </div>
              <div className="w-full bg-gray-700 rounded-full h-3">
                <div
                  className="bg-red-500 h-3 rounded-full transition-all"
                  style={{ width: `${Math.round(progress * 100)}%` }}
                />
              </div>
            </div>
          )}

          {status === "error" && (
            <div className="flex flex-col items-center gap-4 px-6">
              <div className="text-red-400 text-center font-mono text-sm">{error}</div>
              <button
                onClick={() => { setStatus("idle"); setError(""); }}
                className="px-6 py-3 bg-gray-600 text-white rounded-xl"
              >
                再試行
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
