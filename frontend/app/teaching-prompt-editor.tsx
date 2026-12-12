"use client";

import { PencilLine, RotateCcw } from "lucide-react";

type PromptCatalog = { version: string; limit: number; defaults: Record<string, string> };

export function TeachingPromptEditor({ style, catalog, drafts, connected, status, error, onChange, onReset, onRetry }: {
  style: string;
  catalog: PromptCatalog | null;
  drafts: Record<string, string>;
  connected: boolean;
  status: string;
  error: string | null;
  onChange: (value: string) => void;
  onReset: () => void;
  onRetry: () => void;
}) {
  const label = style.charAt(0).toUpperCase() + style.slice(1);
  const value = drafts[style] ?? catalog?.defaults[style] ?? "";
  return (
    <details className="mt-3 rounded-2xl border border-slate-200 bg-slate-50/80">
      <summary className="flex cursor-pointer items-center gap-2 rounded-2xl px-4 py-3 text-sm font-semibold text-slate-800 focus-visible:outline-2 focus-visible:outline-blue-600">
        <PencilLine aria-hidden="true" className="h-4 w-4 text-blue-700" />
        Customize teaching instructions
        <span className="ml-auto text-xs font-medium text-slate-500">{label}</span>
      </summary>
      <div className="border-t border-slate-200 px-4 pb-4 pt-3">
        <p id="teaching-prompt-help" className="mb-3 text-sm text-slate-600">
          Change how this style teaches: for example, request more examples, shorter answers, or fewer questions.
          Changes apply to the next answer. Each style keeps its own instructions in this browser tab;
          they are sent to the selected language model with your question.
        </p>
        {!catalog ? (
          <div className="flex flex-wrap items-center gap-3 text-sm text-slate-600" role="status">
            <span>{error || (connected ? "Loading teaching instructions…" : "Connect to the tutor to edit instructions.")}</span>
            {error && connected ? <button type="button" onClick={onRetry} className="font-semibold text-blue-700 underline">Try again</button> : null}
          </div>
        ) : (
          <>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="teaching-prompt" className="text-sm font-semibold text-slate-800">{label} instructions</label>
              <button type="button" onClick={onReset} className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-semibold text-blue-700 hover:bg-blue-50 focus-visible:outline-2 focus-visible:outline-blue-600">
                <RotateCcw aria-hidden="true" className="h-3.5 w-3.5" /> Reset this style
              </button>
            </div>
            <textarea id="teaching-prompt" value={value} onChange={(event) => onChange(event.target.value)}
              maxLength={catalog.limit} rows={6} aria-describedby="teaching-prompt-help teaching-prompt-status"
              className="w-full resize-y rounded-xl border border-slate-300 bg-white p-3 text-sm leading-6 text-slate-900 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100" />
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
              <span id="teaching-prompt-status" role="status" aria-live="polite" className={error ? "font-medium text-red-700" : ""}>{error || status}</span>
              <span>{value.length} / {catalog.limit}</span>
            </div>
            <p className="mt-2 text-xs text-slate-500">An empty field uses the built-in instructions. Course evidence and evaluation rules stay separate.</p>
          </>
        )}
      </div>
    </details>
  );
}
