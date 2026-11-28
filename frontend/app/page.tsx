"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type Issue = {
  id: string;
  timecode: number;
  category: string;
  subtype: string;
  description: string;
  severity: "critical" | "minor";
  confidence: number;
  evidence: string | null;
};
type Status = { state: "queued" | "running" | "done" | "failed"; stage: string; progress: number; error: string | null; filename?: string };
type Result = { duration: number; issues: Issue[]; timing: Record<string, number>; model: string };

const CATEGORY_COLOR: Record<string, string> = {
  "Character consistency": "bg-violet-500/20 text-violet-200 ring-violet-400/30",
  Continuity: "bg-sky-500/20 text-sky-200 ring-sky-400/30",
  "Visual defect": "bg-amber-500/20 text-amber-200 ring-amber-400/30",
  Audio: "bg-emerald-500/20 text-emerald-200 ring-emerald-400/30",
  Story: "bg-rose-500/20 text-rose-200 ring-rose-400/30",
};
const STAGE_LABEL: Record<string, string> = {
  queued: "Waiting in queue",
  starting: "Starting",
  s0_normalize: "Normalising video",
  s1_shots: "Finding shots",
  s2_speech: "Transcribing speech",
  s3_faces: "Tracking faces & characters",
  s4_landmarks: "Hands & mouths",
  s5_appearance: "Hair, outfits & lighting",
  s6_signals: "Frame & audio signals",
  s7_ocr: "Reading on-screen text",
  s8_pairs: "Comparing shots across cuts",
  detectors: "Running detectors",
  verifier: "Verifying findings",
};

const tc = (t: number) => `${String(Math.floor(t / 60)).padStart(2, "0")}:${(t % 60).toFixed(1).padStart(4, "0")}`;

export default function Page() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  // ?id=<job> lets a finished review be reopened / shared
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get("id");
    if (id) setJobId(id);
  }, []);

  useEffect(() => {
    if (!jobId || result) return;
    let stop = false;
    const poll = async () => {
      try {
        const r = await fetch(`/api/reviews/${jobId}`);
        if (!r.ok) throw new Error(r.status === 404 ? "Review not found (reviews are deleted after 24 h)." : "Server error");
        const j = await r.json();
        if (stop) return;
        setStatus(j.status);
        if (j.result) setResult(j.result);
        else if (j.status.state !== "failed") setTimeout(poll, 2000);
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
    };
    poll();
    return () => {
      stop = true;
    };
  }, [jobId, result]);

  const upload = async (file: File) => {
    setError(null);
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await fetch("/api/reviews", { method: "POST", body: fd });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || `Upload failed (${r.status})`);
      window.history.replaceState(null, "", `?id=${j.id}`);
      setJobId(j.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  };

  const reset = () => {
    window.history.replaceState(null, "", window.location.pathname);
    setJobId(null);
    setStatus(null);
    setResult(null);
    setError(null);
  };

  return (
    <main className="mx-auto flex min-h-screen max-w-6xl flex-col px-4 py-6">
      <header className="mb-6 flex items-center justify-between">
        <button onClick={reset} className="text-left">
          <h1 className="text-lg font-semibold tracking-tight">Episode Reviewer</h1>
          <p className="text-sm text-zinc-400">AI first pass of strategist notes for microdrama episodes</p>
        </button>
        {jobId && (
          <button onClick={reset} className="rounded-md px-3 py-1.5 text-sm text-zinc-300 ring-1 ring-zinc-700 hover:bg-zinc-800">
            New review
          </button>
        )}
      </header>

      {error && <div className="mb-4 rounded-md bg-red-500/10 px-4 py-3 text-sm text-red-200 ring-1 ring-red-500/30">{error}</div>}

      {!jobId && <Upload onFile={upload} busy={uploading} />}
      {jobId && !result && status?.state !== "failed" && <Progress status={status} />}
      {status?.state === "failed" && !result && (
        <div className="rounded-md bg-red-500/10 px-4 py-3 text-sm text-red-200 ring-1 ring-red-500/30">
          Review failed: {status.error || "unknown error"}
        </div>
      )}
      {jobId && result && <Review jobId={jobId} result={result} />}
    </main>
  );
}

function Upload({ onFile, busy }: { onFile: (f: File) => void; busy: boolean }) {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer.files[0];
        if (f) onFile(f);
      }}
      className={`flex flex-1 flex-col items-center justify-center rounded-xl border-2 border-dashed p-16 text-center transition ${
        over ? "border-sky-400 bg-sky-400/5" : "border-zinc-700"
      }`}
    >
      <p className="mb-1 text-base">Drop an episode video here</p>
      <p className="mb-6 text-sm text-zinc-400">MP4 / MOV / WebM, up to 10 minutes and 500 MB</p>
      <button
        disabled={busy}
        onClick={() => input.current?.click()}
        className="rounded-md bg-sky-500 px-4 py-2 text-sm font-medium text-white hover:bg-sky-400 disabled:opacity-50"
      >
        {busy ? "Uploading…" : "Choose file"}
      </button>
      <input
        ref={input}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])}
      />
    </div>
  );
}

function Progress({ status }: { status: Status | null }) {
  const p = Math.round((status?.progress ?? 0) * 100);
  return (
    <div className="mx-auto mt-16 w-full max-w-md" role="status" aria-live="polite">
      <p className="mb-2 text-sm text-zinc-300">{STAGE_LABEL[status?.stage ?? "queued"] ?? status?.stage}…</p>
      <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
        <div className="h-full bg-sky-500 transition-all duration-700" style={{ width: `${Math.max(3, p)}%` }} />
      </div>
      <p className="mt-2 text-xs text-zinc-500">A 2-minute episode takes several minutes on the local GPU. You can leave this page open.</p>
    </div>
  );
}

function Review({ jobId, result }: { jobId: string; result: Result }) {
  const video = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const issues = useMemo(() => [...result.issues].sort((a, b) => a.timecode - b.timecode), [result]);
  const shown = issues.filter((i) => !hidden.has(i.category));
  const categories = [...new Set(issues.map((i) => i.category))];
  const active = shown.findLast((i) => i.timecode <= now + 0.05 && now - i.timecode < 2.5);

  const seek = useCallback((t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, t - 0.5);
    v.play().catch(() => {});
  }, []);

  const download = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `review-${jobId}.json`;
    a.click();
  };

  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,360px)_1fr]">
      <div className="md:sticky md:top-6 md:self-start">
        <video
          ref={video}
          src={`/api/reviews/${jobId}/video`}
          controls
          playsInline
          onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
          className="aspect-[9/16] max-h-[78vh] w-full rounded-lg bg-black object-contain"
        />
        <div className="relative mt-2 h-4 rounded bg-zinc-800" aria-label="Issue timeline">
          <div className="absolute top-0 h-full w-px bg-white/60" style={{ left: `${(now / result.duration) * 100}%` }} />
          {shown.map((i) => (
            <button
              key={i.id}
              title={`${tc(i.timecode)} ${i.description}`}
              aria-label={`Jump to ${tc(i.timecode)}`}
              onClick={() => seek(i.timecode)}
              className={`absolute top-0.5 h-3 w-1.5 -translate-x-1/2 rounded-sm ${i.severity === "critical" ? "bg-red-400" : "bg-amber-300"}`}
              style={{ left: `${(i.timecode / result.duration) * 100}%` }}
            />
          ))}
        </div>
      </div>

      <section>
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <h2 className="mr-2 text-sm font-medium text-zinc-300">
            {shown.length} issue{shown.length === 1 ? "" : "s"}
          </h2>
          {categories.map((c) => (
            <button
              key={c}
              aria-pressed={!hidden.has(c)}
              onClick={() => setHidden((h) => {
                const n = new Set(h);
                if (n.has(c)) n.delete(c);
                else n.add(c);
                return n;
              })}
              className={`rounded-full px-2.5 py-0.5 text-xs ring-1 ${CATEGORY_COLOR[c] ?? ""} ${hidden.has(c) ? "opacity-35" : ""}`}
            >
              {c}
            </button>
          ))}
          <button onClick={download} className="ml-auto text-xs text-zinc-400 underline-offset-2 hover:underline">
            Download JSON
          </button>
        </div>

        {shown.length === 0 && <p className="text-sm text-zinc-400">No issues found.</p>}
        <ol className="space-y-2">
          {shown.map((i) => (
            <li key={i.id}>
              <button
                onClick={() => seek(i.timecode)}
                className={`flex w-full gap-3 rounded-lg p-3 text-left ring-1 transition hover:bg-zinc-800/70 ${
                  active?.id === i.id ? "bg-zinc-800 ring-sky-500/60" : "bg-zinc-900 ring-zinc-800"
                }`}
              >
                <span className="w-14 shrink-0 pt-0.5 font-mono text-sm tabular-nums text-sky-300">{tc(i.timecode)}</span>
                <span className="min-w-0 flex-1">
                  <span className="mb-1 flex flex-wrap items-center gap-1.5">
                    <span className={`rounded-full px-2 py-0.5 text-[11px] ring-1 ${CATEGORY_COLOR[i.category] ?? ""}`}>{i.category}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[11px] font-medium uppercase tracking-wide ${
                        i.severity === "critical" ? "bg-red-500/20 text-red-200" : "bg-zinc-700/60 text-zinc-300"
                      }`}
                    >
                      {i.severity}
                    </span>
                  </span>
                  <span className="block text-sm leading-snug">{i.description}</span>
                </span>
                {i.evidence && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={`/api/reviews/${jobId}/evidence/${i.evidence}`}
                    alt=""
                    loading="lazy"
                    className="h-16 w-24 shrink-0 rounded object-cover"
                  />
                )}
              </button>
            </li>
          ))}
        </ol>
        <p className="mt-4 text-xs text-zinc-500">
          Model {result.model} · reviewed in {Math.round(Object.values(result.timing).reduce((a, b) => a + b, 0))} s
        </p>
      </section>
    </div>
  );
}
