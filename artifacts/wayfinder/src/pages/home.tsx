import { useCallback, useEffect, useRef, useState } from "react";

const CAPTURE_INTERVAL_MS = 2000;
const JPEG_QUALITY = 0.85;
const MAX_LOG_LINES = 50;

function getVisionApiUrl(): string {
  const base = import.meta.env.BASE_URL;
  return `${base}api/vision/predict`;
}

type Status = "idle" | "starting" | "running" | "error";

interface DetectionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface Detection {
  label: string;
  confidence: number;
  distance_m: number;
  box: DetectionBox;
}

interface PathInfo {
  overlay_png: string | null;
  found: boolean;
  target: { x: number; y: number } | null;
  direction: "left" | "right" | "ahead" | null;
  status: "open" | "partial" | "blocked" | "error" | "unknown";
  reason: string;
}

interface LogLine {
  id: number;
  time: string;
  text: string;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to load overlay image"));
    img.src = src;
  });
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  fromX: number,
  fromY: number,
  toX: number,
  toY: number
) {
  const headLength = 16;
  const angle = Math.atan2(toY - fromY, toX - fromX);

  ctx.save();
  ctx.strokeStyle = "#38bdf8";
  ctx.fillStyle = "#38bdf8";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";

  ctx.beginPath();
  ctx.moveTo(fromX, fromY);
  ctx.lineTo(toX, toY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(toX, toY);
  ctx.lineTo(
    toX - headLength * Math.cos(angle - Math.PI / 6),
    toY - headLength * Math.sin(angle - Math.PI / 6)
  );
  ctx.lineTo(
    toX - headLength * Math.cos(angle + Math.PI / 6),
    toY - headLength * Math.sin(angle + Math.PI / 6)
  );
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement>(null);
  const debugCanvasRef = useRef<HTMLCanvasElement>(null);
  const logListRef = useRef<HTMLDivElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runningRef = useRef(false);
  const inFlightRef = useRef(false);
  const logIdRef = useRef(0);

  const [status, setStatus] = useState<Status>("idle");
  const [sentence, setSentence] = useState("Press Start to begin.");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [logLines, setLogLines] = useState<LogLine[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);

  const speak = useCallback((text: string) => {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    window.speechSynthesis.speak(utterance);
  }, []);

  const appendLog = useCallback((text: string) => {
    const time = new Date().toLocaleTimeString();
    logIdRef.current += 1;
    setLogLines((prev) => {
      const next = [...prev, { id: logIdRef.current, time, text }];
      return next.length > MAX_LOG_LINES
        ? next.slice(next.length - MAX_LOG_LINES)
        : next;
    });
  }, []);

  const drawDebugOverlay = useCallback(
    async (detections: Detection[], path: PathInfo | null | undefined) => {
      const captureCanvas = captureCanvasRef.current;
      const debugCanvas = debugCanvasRef.current;
      if (!captureCanvas || !debugCanvas) return;

      debugCanvas.width = captureCanvas.width;
      debugCanvas.height = captureCanvas.height;
      const ctx = debugCanvas.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(captureCanvas, 0, 0);

      if (path?.overlay_png) {
        try {
          const overlayImg = await loadImage(path.overlay_png);
          ctx.drawImage(overlayImg, 0, 0, debugCanvas.width, debugCanvas.height);
        } catch {
          // ignore overlay load failures, still show boxes below
        }
      }

      ctx.font = "14px sans-serif";
      ctx.textBaseline = "top";
      for (const det of detections) {
        const { x1, y1, x2, y2 } = det.box;
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${det.label} ${det.distance_m.toFixed(1)}m`;
        const textWidth = ctx.measureText(label).width;
        ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
        ctx.fillRect(x1, Math.max(y1 - 18, 0), textWidth + 8, 18);
        ctx.fillStyle = "#facc15";
        ctx.fillText(label, x1 + 4, Math.max(y1 - 18, 0) + 2);
      }

      if (path?.found && path.target) {
        drawArrow(
          ctx,
          debugCanvas.width / 2,
          debugCanvas.height,
          path.target.x,
          path.target.y
        );
      } else if (path) {
        const label =
          path.status === "blocked"
            ? "No safe path detected"
            : path.status === "error"
              ? "Path detection error"
              : "No clear path — proceed carefully";
        ctx.font = "bold 16px sans-serif";
        ctx.textBaseline = "top";
        const textWidth = ctx.measureText(label).width;
        const padX = 10;
        const boxX = (debugCanvas.width - (textWidth + padX * 2)) / 2;
        ctx.fillStyle = "rgba(153, 27, 27, 0.85)";
        ctx.fillRect(Math.max(boxX, 0), 8, textWidth + padX * 2, 28);
        ctx.fillStyle = "#fef2f2";
        ctx.fillText(label, Math.max(boxX, 0) + padX, 14);
      }
    },
    []
  );

  const captureAndSend = useCallback(async () => {
    if (!runningRef.current || inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = captureCanvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) return;

    inFlightRef.current = true;
    setIsProcessing(true);
    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob: Blob | null = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY)
      );
      if (!blob || !runningRef.current) return;

      const formData = new FormData();
      formData.append("image", blob, "frame.jpg");

      // Hard client-side timeout: if the server takes longer than 65 s
      // (5 s more than the per-model server timeout of 20 s × 3 stages)
      // abort the request so the browser never hangs indefinitely.
      const abort = new AbortController();
      const abortTimer = window.setTimeout(() => abort.abort(), 65_000);

      let response: Response;
      try {
        response = await fetch(getVisionApiUrl(), {
          method: "POST",
          body: formData,
          signal: abort.signal,
        });
      } catch (fetchErr) {
        if (fetchErr instanceof DOMException && fetchErr.name === "AbortError") {
          throw new Error("Request timed out after 65 s — server may be overloaded");
        }
        throw fetchErr;
      } finally {
        window.clearTimeout(abortTimer);
      }

      if (!runningRef.current) return;

      if (!response.ok) {
        let detail = "";
        try {
          const errBody = await response.json();
          detail = errBody?.error ? `: ${errBody.error}` : "";
        } catch {
          // response body wasn't JSON; ignore
        }
        throw new Error(`Server responded with ${response.status}${detail}`);
      }

      const data = await response.json();
      const text: string = data.sentence ?? "No response from server.";
      const logSentence: string = data.log_sentence ?? text;
      const detections: Detection[] = Array.isArray(data.detections)
        ? data.detections
        : [];
      const path: PathInfo | null = data.path ?? null;

      setSentence(text);
      setErrorMessage(null);
      speak(text);
      drawDebugOverlay(detections, path);

      const detSummary =
        detections.length > 0
          ? detections
              .map(
                (d) =>
                  `${d.label}(${d.distance_m.toFixed(1)}m, conf ${d.confidence.toFixed(2)})`
              )
              .join(", ")
          : "none";
      const pathStatus = path
        ? `${path.status}${path.direction ? `→${path.direction}` : ""} [${path.reason}]`
        : "unknown";
      appendLog(
        `voice: "${text}" | raw: ${logSentence} | dets: ${detSummary} | path: ${pathStatus}`
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unknown error";
      setErrorMessage(message);
      appendLog(`error: ${message}`);
    } finally {
      inFlightRef.current = false;
      setIsProcessing(false);
      if (runningRef.current) {
        window.setTimeout(captureAndSend, CAPTURE_INTERVAL_MS);
      }
    }
  }, [speak, appendLog, drawDebugOverlay]);

  const start = useCallback(async () => {
    setStatus("starting");
    setErrorMessage(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      runningRef.current = true;
      setStatus("running");
      setSentence("Looking around...");
      captureAndSend();
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Could not access camera.";
      setErrorMessage(message);
      setStatus("error");
    }
  }, [captureAndSend]);

  const stop = useCallback(() => {
    runningRef.current = false;
    inFlightRef.current = false;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    window.speechSynthesis?.cancel();
    setStatus("idle");
    setSentence("Stopped.");
  }, []);

  useEffect(() => {
    return () => {
      runningRef.current = false;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      window.speechSynthesis?.cancel();
    };
  }, []);

  useEffect(() => {
    const el = logListRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logLines]);

  const isRunning = status === "running" || status === "starting";

  return (
    <div className="h-screen w-full bg-background text-foreground flex flex-col overflow-hidden">
      <header className="px-4 py-3 border-b border-border shrink-0">
        <h1 className="text-lg font-bold">Wayfinder</h1>
        <p className="text-xs text-muted-foreground">
          Point your camera ahead. It will speak what's in front of you.
        </p>
      </header>

      <main className="flex-1 min-h-0 flex flex-col items-center gap-3 px-3 py-3 max-w-md mx-auto w-full overflow-y-auto">
        <div className="relative w-full aspect-[3/4] shrink-0 bg-card rounded-lg overflow-hidden border border-border">
          <video
            ref={videoRef}
            className="w-full h-full object-cover"
            playsInline
            muted
            autoPlay
          />
          {!isRunning && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/60">
              <span className="text-muted-foreground text-sm">
                Camera preview will appear here
              </span>
            </div>
          )}
          {isRunning && isProcessing && (
            <div
              className="absolute top-2 right-2 flex items-center gap-1.5 rounded-full bg-black/70 px-3 py-1.5 text-xs text-white"
              data-testid="indicator-processing"
            >
              <span className="h-2 w-2 rounded-full bg-sky-400 animate-pulse" />
              Processing frame…
            </div>
          )}
        </div>

        <canvas ref={captureCanvasRef} className="hidden" />

        <div
          role="status"
          aria-live="polite"
          className="w-full shrink-0 rounded-lg border border-border bg-card px-4 py-3 text-center text-base font-medium"
          data-testid="text-sentence"
        >
          {sentence}
        </div>

        {errorMessage && (
          <div
            role="alert"
            className="w-full shrink-0 rounded-lg border border-destructive bg-destructive/10 px-4 py-2 text-center text-sm text-destructive"
            data-testid="text-error"
          >
            {errorMessage}
          </div>
        )}

        <button
          type="button"
          onClick={isRunning ? stop : start}
          data-testid={isRunning ? "button-stop" : "button-start"}
          aria-label={isRunning ? "Stop navigation assistant" : "Start navigation assistant"}
          className={`w-full shrink-0 h-14 rounded-lg text-lg font-bold border transition-colors ${
            isRunning
              ? "bg-destructive text-destructive-foreground border-destructive hover-elevate active-elevate-2"
              : "bg-primary text-primary-foreground border-primary hover-elevate active-elevate-2"
          }`}
        >
          {status === "starting" ? "Starting..." : isRunning ? "Stop" : "Start"}
        </button>

        <section className="w-full shrink-0 flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-muted-foreground">
              Debug view
            </h2>
            <div className="flex items-center gap-3 text-[11px] text-muted-foreground">
              <span className="flex items-center gap-1">
                <span className="inline-block w-3 h-3 rounded-sm bg-green-500/60 border border-green-500" />
                walkable
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block w-3 h-3 rounded-sm bg-red-500/60 border border-red-500" />
                blocked
              </span>
            </div>
          </div>
          <div className="relative w-full aspect-[3/4] bg-card rounded-lg overflow-hidden border border-border">
            <canvas
              ref={debugCanvasRef}
              className="w-full h-full object-contain"
              data-testid="canvas-debug"
            />
          </div>
        </section>

        <section className="w-full shrink-0 flex flex-col gap-2 pb-3">
          <h2 className="text-sm font-semibold text-muted-foreground">
            Detection log
          </h2>
          <div
            ref={logListRef}
            data-testid="log-detections"
            className="w-full h-40 overflow-y-auto rounded-lg border border-border bg-card px-3 py-2 text-xs font-mono flex flex-col gap-1"
          >
            {logLines.length === 0 ? (
              <span className="text-muted-foreground">
                No cycles yet. Press Start to begin.
              </span>
            ) : (
              logLines.map((line) => (
                <div key={line.id} className="text-muted-foreground">
                  <span className="text-foreground">[{line.time}]</span>{" "}
                  {line.text}
                </div>
              ))
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
