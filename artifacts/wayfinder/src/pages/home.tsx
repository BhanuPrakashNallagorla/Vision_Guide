import { useCallback, useEffect, useRef, useState } from "react";

const CAPTURE_INTERVAL_MS = 2000;
const JPEG_QUALITY = 0.85;

function getVisionApiUrl(): string {
  const base = import.meta.env.BASE_URL;
  return `${base}api/vision/predict`;
}

type Status = "idle" | "starting" | "running" | "error";

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runningRef = useRef(false);
  const inFlightRef = useRef(false);

  const [status, setStatus] = useState<Status>("idle");
  const [sentence, setSentence] = useState("Press Start to begin.");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const speak = useCallback((text: string) => {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    window.speechSynthesis.speak(utterance);
  }, []);

  const captureAndSend = useCallback(async () => {
    if (!runningRef.current || inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) return;

    inFlightRef.current = true;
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

      const response = await fetch(getVisionApiUrl(), {
        method: "POST",
        body: formData,
      });

      if (!runningRef.current) return;

      if (!response.ok) {
        throw new Error(`Server responded with ${response.status}`);
      }

      const data = await response.json();
      const text: string = data.sentence ?? "No response from server.";
      setSentence(text);
      setErrorMessage(null);
      speak(text);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unknown error";
      setErrorMessage(message);
    } finally {
      inFlightRef.current = false;
      if (runningRef.current) {
        window.setTimeout(captureAndSend, CAPTURE_INTERVAL_MS);
      }
    }
  }, [speak]);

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

  const isRunning = status === "running" || status === "starting";

  return (
    <div className="h-screen w-full bg-background text-foreground flex flex-col overflow-hidden">
      <header className="px-4 py-3 border-b border-border shrink-0">
        <h1 className="text-lg font-bold">Wayfinder</h1>
        <p className="text-xs text-muted-foreground">
          Point your camera ahead. It will speak what's in front of you.
        </p>
      </header>

      <main className="flex-1 min-h-0 flex flex-col items-center gap-3 px-3 py-3 max-w-md mx-auto w-full">
        <div className="relative w-full flex-1 min-h-0 bg-card rounded-lg overflow-hidden border border-border">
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
        </div>

        <canvas ref={canvasRef} className="hidden" />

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
      </main>
    </div>
  );
}
