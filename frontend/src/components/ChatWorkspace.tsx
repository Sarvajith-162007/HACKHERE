import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowRight,
  Plus,
  RotateCcw,
  FileText,
  AlertCircle,
  ExternalLink,
  Sparkles,
} from 'lucide-react';
import type {
  AnalysisSessionEntry,
  UploadedEvidenceFile,
} from '../types/prediction';
import {
  isDemoMode,
  submitObservationAnalysis,
} from '../services/predictionApi';
import {
  generateProcessingStages,
  prepareEvidenceFile,
} from '../utils/fileHelpers';
import { FileUpload } from './FileUpload';
import { ProcessingStatus } from './ProcessingStatus';

interface ChatWorkspaceProps {
  history: AnalysisSessionEntry[];
  onAddSessionEntry: (entry: AnalysisSessionEntry) => void;
  onUpdateSessionEntry: (
    id: string,
    updater: (prev: AnalysisSessionEntry) => AnalysisSessionEntry
  ) => void;
  onOpenReport: (entry: AnalysisSessionEntry) => void;
  onResetComposerRef?: React.MutableRefObject<(() => void) | null>;
}

const WELCOME_PARAGRAPHS = [
  'Welcome to ZENVIA Field Assistant.',
  "Upload wildlife recordings, camera-trap images or ecological datasets. I'll help you explore the evidence and identify potentially unfamiliar biological patterns.",
];

export const ChatWorkspace: React.FC<ChatWorkspaceProps> = ({
  history,
  onAddSessionEntry,
  onUpdateSessionEntry,
  onOpenReport,
  onResetComposerRef,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [draftFiles, setDraftFiles] = useState<UploadedEvidenceFile[]>([]);
  const [note, setNote] = useState('');
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [isAnalysing, setIsAnalysing] = useState(false);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState(0);

  const demoActive = isDemoMode();

  // Allow parent ("Start another analysis") to focus & clear the composer cleanly
  useEffect(() => {
    if (!onResetComposerRef) return;
    onResetComposerRef.current = () => {
      setDraftFiles([]);
      setNote('');
      setValidationErrors([]);
      window.setTimeout(() => {
        composerRef.current?.focus();
      }, 150);
    };
  }, [onResetComposerRef]);

  // Smoothly simulate local preview readiness progress for each added file
  const animateFileReadiness = (fileId: string) => {
    let pct = 20;
    const interval = window.setInterval(() => {
      pct = Math.min(100, pct + 35);
      setDraftFiles((prev) =>
        prev.map((f) =>
          f.id === fileId && f.status !== 'error'
            ? {
                ...f,
                uploadProgress: pct,
                status: pct >= 100 ? 'ready' : 'uploading',
              }
            : f
        )
      );
      if (pct >= 100) window.clearInterval(interval);
    }, 90);
  };

  const handleFilesSelected = async (fileList: FileList | File[]) => {
    const incoming = Array.from(fileList);
    if (incoming.length === 0) return;

    const preparedList = await Promise.all(incoming.map((file) => prepareEvidenceFile(file)));

    const newErrors: string[] = [];
    const validFiles: UploadedEvidenceFile[] = [];

    preparedList.forEach((entry) => {
      if (entry.status === 'error') {
        newErrors.push(entry.errorMessage || `Unsupported file: ${entry.name}`);
      } else {
        validFiles.push(entry);
      }
    });

    if (newErrors.length > 0) {
      setValidationErrors((prev) => [...prev, ...newErrors]);
    }

    if (validFiles.length > 0) {
      setDraftFiles((prev) => [...prev, ...validFiles]);
      validFiles.forEach((f) => animateFileReadiness(f.id));
    }
  };

  const handleRemoveFile = (id: string) => {
    setDraftFiles((prev) => {
      const target = prev.find((f) => f.id === id);
      if (target?.previewUrl) {
        URL.revokeObjectURL(target.previewUrl);
      }
      return prev.filter((f) => f.id !== id);
    });
  };

  const handleClearDraft = () => {
    draftFiles.forEach((f) => {
      if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
    });
    setDraftFiles([]);
    setNote('');
    setValidationErrors([]);
  };

  const handleCancelAnalysis = () => {
    abortRef.current?.abort();
  };

  const handleAnalyse = async () => {
    if (isAnalysing) return;

    const validFiles = draftFiles.filter((f) => f.status !== 'error');
    if (validFiles.length === 0) {
      setValidationErrors([
        'Please attach at least one supported audio recording, image or structured dataset before analysing.',
      ]);
      return;
    }

    setValidationErrors([]);
    const trimmedNote = note.trim();
    const stages = generateProcessingStages(validFiles, trimmedNote.length > 0);
    const sessionId = `obs_${Date.now()}`;

    // Snapshot files so they remain attached to their report in session history
    // even after the user uploads new files for a subsequent analysis.
    const submittedFiles = [...validFiles];

    const newEntry: AnalysisSessionEntry = {
      id: sessionId,
      createdAt: new Date().toISOString(),
      files: submittedFiles,
      note: trimmedNote,
      status: 'processing',
      activeStageIndex: 0,
      stages,
    };

    onAddSessionEntry(newEntry);
    setActiveSessionId(sessionId);
    setIsAnalysing(true);
    setUploadProgress(0);

    // Clear composer right away so the persistent workspace feels conversational & ready
    setDraftFiles([]);
    setNote('');

    window.setTimeout(() => {
      threadEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }, 80);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const result = await submitObservationAnalysis({
        files: submittedFiles,
        metadata: { note: trimmedNote },
        stages,
        onUploadProgress: (pct) => setUploadProgress(pct),
        onStageChange: (stageIdx) => {
          onUpdateSessionEntry(sessionId, (prev) => ({
            ...prev,
            activeStageIndex: stageIdx,
          }));
        },
        signal: controller.signal,
      });

      const completedEntry: AnalysisSessionEntry = {
        ...newEntry,
        status: 'completed',
        activeStageIndex: stages.length - 1,
        result,
      };

      onUpdateSessionEntry(sessionId, () => completedEntry);
      onOpenReport(completedEntry);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        onUpdateSessionEntry(sessionId, (prev) => ({
          ...prev,
          status: 'error',
          errorMessage: 'Analysis was cancelled before completion.',
        }));
      } else {
        const message =
          err instanceof Error
            ? err.message
            : 'An unexpected error occurred while submitting evidence.';
        onUpdateSessionEntry(sessionId, (prev) => ({
          ...prev,
          status: 'error',
          errorMessage: message,
        }));
      }
    } finally {
      setIsAnalysing(false);
      setActiveSessionId(null);
      abortRef.current = null;
    }
  };

  return (
    <div className="overflow-hidden rounded-3xl border border-[#DCEBD4]/14 bg-[#0E2219] shadow-[0_24px_80px_rgba(0,0,0,0.38)]">
      {/* Workspace top hairline bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#DCEBD4]/10 bg-[#0A1A13] px-5 py-3.5 sm:px-7">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#9FD66F]" aria-hidden="true" />
          <span className="font-display text-xs font-medium tracking-[0.12em] text-[#F6F8F3] uppercase">
            ZENVIA Field Assistant
          </span>
        </div>

        <div className="flex items-center gap-3">
          {history.length > 0 && (
            <span className="text-[11px] text-[#DCEBD4]/55">
              {history.length} observation{history.length === 1 ? '' : 's'} this session
            </span>
          )}
          {(draftFiles.length > 0 || note.length > 0) && !isAnalysing && (
            <button
              type="button"
              onClick={handleClearDraft}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-[#DCEBD4]/60 transition-colors hover:text-[#F6F8F3]"
            >
              <RotateCcw className="h-3 w-3" />
              <span>Clear draft</span>
            </button>
          )}
        </div>
      </div>

      {/* Persistent conversation / session feed */}
      <div className="zenvia-scroll-dark max-h-[540px] space-y-6 overflow-y-auto px-5 py-6 sm:px-7 sm:py-7">
        {/* Welcome Assistant Message */}
        <div className="flex items-start gap-3.5">
          <div
            aria-hidden="true"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-[#9FD66F]/35 bg-[#1B3B2A] text-[#9FD66F]"
          >
            <svg width="16" height="16" viewBox="0 0 36 36" fill="none">
              <path
                d="M18 4C11.5 9.5 7 15.5 7 21.5C7 27.3 11.9 32 18 32C24.1 32 29 27.3 29 21.5C29 15.5 24.5 9.5 18 4Z"
                stroke="currentColor"
                strokeWidth="2.2"
              />
              <path
                d="M18 11V26"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="max-w-2xl space-y-2 pt-0.5 text-sm font-light leading-relaxed text-[#DCEBD4]/88 sm:text-[15px]">
            <p className="font-medium text-[#F6F8F3]">{WELCOME_PARAGRAPHS[0]}</p>
            <p>{WELCOME_PARAGRAPHS[1]}</p>
          </div>
        </div>

        {/* Submitted observations history */}
        <AnimatePresence initial={false}>
          {history.map((entry) => (
            <motion.div
              key={entry.id}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-4 border-t border-[#DCEBD4]/10 pt-5"
            >
              {/* User evidence bubble */}
              <div className="ml-auto max-w-2xl rounded-2xl border border-[#DCEBD4]/14 bg-[#143023] px-4 py-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#DCEBD4]/60">
                  <span className="font-medium text-[#9FD66F]/90">Submitted observation</span>
                  <span>
                    {new Date(entry.createdAt).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>

                <div className="mt-2 flex flex-wrap gap-1.5">
                  {entry.files.map((f) => (
                    <span
                      key={f.id}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#DCEBD4]/14 bg-[#081713]/65 px-2.5 py-1 text-[11px] text-[#F6F8F3]"
                    >
                      <FileText className="h-3 w-3 text-[#9FD66F]" />
                      <span className="max-w-[180px] truncate">{f.name}</span>
                    </span>
                  ))}
                </div>

                {entry.note && (
                  <p className="mt-2.5 text-xs font-light leading-relaxed text-[#DCEBD4]/80">
                    “{entry.note}”
                  </p>
                )}
              </div>

              {/* Assistant processing / completed / error state */}
              <div className="flex items-start gap-3.5">
                <div
                  aria-hidden="true"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[#DCEBD4]/18 bg-[#10271D] text-[#9FD66F]"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                </div>

                <div className="min-w-0 flex-1 max-w-2xl">
                  {entry.status === 'processing' && entry.stages && (
                    <ProcessingStatus
                      stages={entry.stages}
                      activeStageIndex={entry.activeStageIndex ?? 0}
                      uploadProgress={activeSessionId === entry.id ? uploadProgress : 100}
                      isDemo={demoActive}
                      onCancel={handleCancelAnalysis}
                    />
                  )}

                  {entry.status === 'completed' && entry.result && (
                    <div className="rounded-2xl border border-[#DCEBD4]/16 bg-[#0A1A13] p-4 sm:p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold tracking-[0.12em] text-[#9FD66F] uppercase">
                          {entry.result.findingTitle}
                        </span>
                        {entry.result.isDemo && (
                          <span className="rounded-full border border-amber-300/35 bg-amber-950/40 px-2.5 py-0.5 text-[10px] font-medium text-amber-200">
                            Demo Mode
                          </span>
                        )}
                      </div>

                      {entry.result.commonName && (
                        <p className="mt-1 font-display text-base font-medium text-[#F6F8F3]">
                          {entry.result.commonName}
                          {entry.result.speciesName && (
                            <span className="ml-2 text-xs font-light italic text-[#DCEBD4]/65">
                              {entry.result.speciesName}
                            </span>
                          )}
                        </p>
                      )}

                      <p className="mt-2 text-xs font-light leading-relaxed text-[#DCEBD4]/78 sm:text-[13px]">
                        {entry.result.plainExplanation}
                      </p>

                      <div className="mt-4 flex flex-wrap items-center gap-3">
                        <button
                          type="button"
                          onClick={() => onOpenReport(entry)}
                          className="inline-flex items-center gap-1.5 rounded-full bg-[#F6F8F3] px-4 py-2 text-xs font-semibold text-[#081713] transition-colors hover:bg-[#DCEBD4]"
                        >
                          <span>Open full report</span>
                          <ExternalLink className="h-3.5 w-3.5" />
                        </button>
                        <span className="text-[11px] text-[#DCEBD4]/50">
                          {entry.files.length} source file{entry.files.length === 1 ? '' : 's'} attached
                        </span>
                      </div>
                    </div>
                  )}

                  {entry.status === 'error' && (
                    <div className="flex items-start gap-2.5 rounded-2xl border border-red-400/35 bg-red-950/30 p-4 text-xs text-red-100">
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-300" />
                      <div>
                        <p className="font-medium text-red-50">Analysis did not complete</p>
                        <p className="mt-1 leading-relaxed text-red-200/85">
                          {entry.errorMessage || 'Please try again or check backend connectivity.'}
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          ))}
        </AnimatePresence>

        <div ref={threadEndRef} />
      </div>

      {/* Persistent Observation Composer */}
      <div className="border-t border-[#DCEBD4]/12 bg-[#0A1A13] p-5 sm:p-6">
        <FileUpload
          files={draftFiles}
          onFilesSelected={(fl) => void handleFilesSelected(fl)}
          onRemoveFile={handleRemoveFile}
          validationErrors={validationErrors}
          onDismissError={(idx) =>
            setValidationErrors((prev) => prev.filter((_, i) => i !== idx))
          }
          disabled={isAnalysing}
          fileInputRef={fileInputRef}
        />

        {/* Optional observation note + '+' attachment button + Analyse CTA */}
        <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex flex-1 items-start gap-2.5 rounded-2xl border border-[#DCEBD4]/16 bg-[#081713]/85 px-3 py-2.5 focus-within:border-[#9FD66F]/55">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isAnalysing}
              title="Attach audio recordings, images or ecological data"
              aria-label="Attach files"
              className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[#DCEBD4]/20 bg-[#10271D] text-[#9FD66F] transition-colors hover:border-[#9FD66F]/60 hover:bg-[#1B3B2A] disabled:pointer-events-none disabled:opacity-45"
            >
              <Plus className="h-4 w-4" />
            </button>

            <textarea
              ref={composerRef}
              rows={2}
              value={note}
              onChange={(e) => setNote(e.target.value)}
              disabled={isAnalysing}
              placeholder="Add an optional observation note... (location, time, habitat, weather, or field remarks)"
              aria-label="Optional observation note"
              className="max-h-28 w-full resize-none bg-transparent pt-1 text-sm font-light leading-relaxed text-[#F6F8F3] placeholder:text-[#DCEBD4]/42 focus:outline-none disabled:opacity-60"
            />
          </div>

          <button
            type="button"
            onClick={() => void handleAnalyse()}
            disabled={isAnalysing}
            className="group inline-flex h-[52px] shrink-0 items-center justify-center gap-2 rounded-full bg-[#9FD66F] px-6 text-sm font-semibold text-[#081713] transition-all hover:bg-[#b1e089] active:scale-[0.98] disabled:pointer-events-none disabled:opacity-55"
          >
            <span>{isAnalysing ? 'Analysing…' : 'Analyse Evidence'}</span>
            {!isAnalysing && (
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            )}
          </button>
        </div>

        <p className="mt-3 text-[11px] font-light text-[#DCEBD4]/48">
          Examples: “Recorded near Doddabetta shola edge at 05:40, light mist, heavy canopy cover”
          · Submission works with or without notes.
        </p>
      </div>
    </div>
  );
};
