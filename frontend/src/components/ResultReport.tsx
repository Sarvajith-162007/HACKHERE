import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ChevronDown,
  Download,
  Info,
  RotateCcw,
  X,
  ArrowLeft,
  Compass,
  CheckCircle2,
  HelpCircle,
  AlertCircle,
  VolumeX,
} from 'lucide-react';
import type {
  EvidenceStatus,
  FindingCategory,
  PredictionResult,
  UploadedEvidenceFile,
} from '../types/prediction';
import { downloadPredictionReport } from '../services/predictionApi';
import { EvidencePreview } from './EvidencePreview';

interface ResultReportProps {
  result: PredictionResult | null;
  files: UploadedEvidenceFile[];
  onClose: () => void;
  onStartAnother: () => void;
}

const FINDING_STYLES: Record<
  FindingCategory,
  { badgeClass: string; accentBorder: string; icon: React.ComponentType<{ className?: string }> }
> = {
  KNOWN_SPECIES_DETECTED: {
    badgeClass: 'bg-[#EAF3E4] text-[#1B3B2A] border-[#C5DEC0]',
    accentBorder: 'border-l-[#1B3B2A]',
    icon: CheckCircle2,
  },
  POTENTIALLY_UNFAMILIAR: {
    badgeClass: 'bg-[#F4F2E8] text-[#4E461F] border-[#DFD8B8]',
    accentBorder: 'border-l-[#8B7A2B]',
    icon: Compass,
  },
  ENVIRONMENTAL_NOISE: {
    badgeClass: 'bg-[#F1F3F2] text-[#46534D] border-[#D4DDD8]',
    accentBorder: 'border-l-[#6B7A72]',
    icon: VolumeX,
  },
  AMBIGUOUS_OBSERVATION: {
    badgeClass: 'bg-[#F5F1EC] text-[#5C4426] border-[#E3D3BE]',
    accentBorder: 'border-l-[#9A6F38]',
    icon: HelpCircle,
  },
  INSUFFICIENT_EVIDENCE: {
    badgeClass: 'bg-[#F3F4F4] text-[#4A5550] border-[#D5DCDA]',
    accentBorder: 'border-l-[#7A8882]',
    icon: AlertCircle,
  },
};

const EVIDENCE_STATUS_META: Record<
  EvidenceStatus,
  { label: string; dotClass: string; textClass: string }
> = {
  confirmed: {
    label: 'Confirmed',
    dotClass: 'bg-[#1B3B2A]',
    textClass: 'text-[#1B3B2A]',
  },
  uncertain: {
    label: 'Uncertain',
    dotClass: 'bg-[#9A7B2E]',
    textClass: 'text-[#6E561B]',
  },
  missing: {
    label: 'Missing',
    dotClass: 'bg-[#9AA8A1]',
    textClass: 'text-[#5A6A62]',
  },
  noise: {
    label: 'Noise only',
    dotClass: 'bg-[#6F7E77]',
    textClass: 'text-[#4F5E57]',
  },
};

export const ResultReport: React.FC<ResultReportProps> = ({
  result,
  files,
  onClose,
  onStartAnother,
}) => {
  const [whyOpen, setWhyOpen] = useState(false);
  const [openAdvancedId, setOpenAdvancedId] = useState<string | null>(null);
  const evidenceRef = useRef<HTMLElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);

  // Reset collapsibles & lock body scroll when modal opens
  useEffect(() => {
    if (!result) return;
    setWhyOpen(false);
    setOpenAdvancedId(null);

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [result, onClose]);

  const scrollToOriginalFiles = () => {
    evidenceRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <AnimatePresence>
      {result && (
        <motion.div
          key="report-overlay"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="report-theme fixed inset-0 z-50 flex items-center justify-center bg-[#081713]/78 p-0 backdrop-blur-sm sm:p-5 lg:p-8"
          role="dialog"
          aria-modal="true"
          aria-labelledby="zenvia-report-title"
          onClick={onClose}
        >
          <motion.div
            key="report-dialog"
            initial={{ opacity: 0, y: 18, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 12, scale: 0.985 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="flex h-full w-full max-w-5xl flex-col overflow-hidden bg-white text-[#0E1F18] shadow-2xl sm:max-h-[92vh] sm:rounded-3xl"
          >
            {/* Top Report Bar */}
            <div className="flex shrink-0 items-center justify-between gap-4 border-b border-[#DCE5D8] bg-white px-5 py-4 sm:px-8">
              <div className="flex items-center gap-3 min-w-0">
                <button
                  type="button"
                  onClick={onClose}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-[#4A5F55] transition-colors hover:text-[#0E1F18]"
                >
                  <ArrowLeft className="h-4 w-4" />
                  <span className="hidden sm:inline">Return to predictions</span>
                </button>
                <span className="hidden h-4 w-px bg-[#DCE5D8] sm:block" aria-hidden="true" />
                <span className="truncate font-display text-xs font-medium tracking-[0.14em] text-[#4A5F55] uppercase">
                  Observation Report · {result.id.slice(-8)}
                </span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => downloadPredictionReport(result, files)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#DCE5D8] bg-white px-3.5 py-1.5 text-xs font-medium text-[#0E1F18] transition-colors hover:bg-[#F6F8F3]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Download report</span>
                </button>

                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close observation report"
                  className="flex h-8 w-8 items-center justify-center rounded-full text-[#4A5F55] transition-colors hover:bg-[#F6F8F3] hover:text-[#0E1F18]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Scrollable Clean White Report Body */}
            <div
              ref={scrollContainerRef}
              className="zenvia-scroll-light flex-1 overflow-y-auto px-5 py-7 sm:px-8 sm:py-9 lg:px-10"
            >
              {/* Clear Demo Mode banner whenever demo adapter produced this output */}
              {result.isDemo && (
                <div className="mb-7 flex items-start gap-2.5 rounded-xl border border-[#DFD8B8] bg-[#FAF8F0] px-4 py-3 text-xs leading-relaxed text-[#4E461F]">
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#8B7A2B]" />
                  <div>
                    <span className="font-semibold">DEMO MODE PREVIEW: </span>
                    {result.demoDisclaimer ||
                      'Simulated report structure shown because no live ML backend is configured. Do not treat as a real model prediction.'}
                  </div>
                </div>
              )}

              {/* Primary Two-Column Layout: Finding Summary + Original Evidence */}
              <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:gap-10">
                {/* LEFT / PRIMARY: What did ZENVIA find? */}
                <div className="space-y-8 lg:col-span-6">
                  {/* B. Simple Primary Result */}
                  {(() => {
                    const style = FINDING_STYLES[result.findingCategory];
                    const FindingIcon = style.icon;
                    return (
                      <section
                        className={`border-l-[3px] pl-5 ${style.accentBorder}`}
                        aria-labelledby="zenvia-report-title"
                      >
                        <div
                          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold tracking-[0.06em] uppercase ${style.badgeClass}`}
                        >
                          <FindingIcon className="h-3.5 w-3.5" />
                          <span>
                            {result.leftUnclassified ? 'Left Unclassified' : 'Primary Finding'}
                          </span>
                        </div>

                        <h2
                          id="zenvia-report-title"
                          className="font-display mt-3.5 text-2xl font-medium tracking-[-0.02em] text-[#0E1F18] sm:text-[28px]"
                        >
                          {result.findingTitle}
                        </h2>

                        {/* Species name only if genuinely identified */}
                        {(result.commonName || result.speciesName) && (
                          <div className="mt-2">
                            {result.commonName && (
                              <p className="text-lg font-medium text-[#1B3B2A]">
                                {result.commonName}
                              </p>
                            )}
                            {result.speciesName && (
                              <p className="text-sm italic text-[#4A5F55]">{result.speciesName}</p>
                            )}
                          </div>
                        )}

                        {/* Confidence / Uncertainty if supplied */}
                        {(result.confidenceLabel ||
                          result.confidenceValue !== undefined ||
                          result.uncertaintyLabel) && (
                          <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-[#4A5F55]">
                            {(result.confidenceLabel || result.confidenceValue !== undefined) && (
                              <span>
                                <strong className="font-medium text-[#0E1F18]">Confidence: </strong>
                                {result.confidenceLabel ??
                                  `${Math.round((result.confidenceValue ?? 0) * 100)}%`}
                              </span>
                            )}
                            {result.uncertaintyLabel && (
                              <span>
                                <strong className="font-medium text-[#0E1F18]">Status: </strong>
                                {result.uncertaintyLabel}
                              </span>
                            )}
                          </div>
                        )}

                        <p className="mt-4 text-[15px] leading-relaxed text-[#2C3E35]">
                          {result.plainExplanation}
                        </p>

                        {result.leftUnclassified && (
                          <p className="mt-3 text-xs leading-relaxed text-[#4A5F55]">
                            This observation has been intentionally left unclassified rather than
                            forced into an inaccurate species category.
                          </p>
                        )}
                      </section>
                    );
                  })()}

                  {/* C. Compact Evidence Summary Table */}
                  {result.evidenceSummary.length > 0 && (
                    <section aria-labelledby="evidence-summary-heading">
                      <h3
                        id="evidence-summary-heading"
                        className="text-[11px] font-semibold tracking-[0.14em] text-[#4A5F55] uppercase"
                      >
                        Evidence Summary
                      </h3>

                      <div className="mt-3 divide-y divide-[#DCE5D8] border-y border-[#DCE5D8]">
                        {result.evidenceSummary.map((row, idx) => {
                          const meta = EVIDENCE_STATUS_META[row.status];
                          return (
                            <div
                              key={`${row.modalityLabel}-${idx}`}
                              className="grid grid-cols-1 gap-1.5 py-3.5 sm:grid-cols-12 sm:gap-3"
                            >
                              <div className="flex items-center justify-between sm:col-span-4 sm:flex-col sm:items-start sm:gap-1">
                                <span className="text-[11px] font-semibold tracking-[0.08em] text-[#0E1F18]">
                                  {row.modalityLabel}
                                </span>
                                <span
                                  className={`inline-flex items-center gap-1.5 text-[11px] font-medium ${meta.textClass}`}
                                >
                                  <span
                                    className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`}
                                    aria-hidden="true"
                                  />
                                  {meta.label}
                                </span>
                              </div>
                              <p className="text-xs leading-relaxed text-[#4A5F55] sm:col-span-8 sm:text-[13px]">
                                {row.summary}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    </section>
                  )}

                  {/* E. Recommended Next Action */}
                  <section
                    aria-labelledby="next-action-heading"
                    className="rounded-2xl border border-[#DCE5D8] bg-[#F6F8F3] p-5"
                  >
                    <p
                      id="next-action-heading"
                      className="text-[11px] font-semibold tracking-[0.14em] text-[#1B3B2A] uppercase"
                    >
                      Recommended Next Step
                    </p>
                    <h3 className="font-display mt-1.5 text-base font-medium text-[#0E1F18]">
                      {result.recommendedAction.title}
                    </h3>
                    <p className="mt-1.5 text-[13px] leading-relaxed text-[#4A5F55]">
                      {result.recommendedAction.description}
                    </p>
                    {result.recommendedAction.isDiscoveryLead && (
                      <p className="mt-2.5 text-xs font-medium text-[#1B3B2A]">
                        An unknown result is a discovery lead, not a failed prediction.
                      </p>
                    )}
                  </section>
                </div>

                {/* RIGHT: What was observed? (Actual Submitted Evidence) */}
                <section
                  ref={evidenceRef}
                  className="space-y-4 lg:col-span-6"
                  aria-labelledby="submitted-evidence-heading"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h3
                      id="submitted-evidence-heading"
                      className="text-[11px] font-semibold tracking-[0.14em] text-[#4A5F55] uppercase"
                    >
                      Submitted Evidence
                    </h3>
                    <span className="text-[11px] text-[#4A5F55]">
                      {files.length} file{files.length === 1 ? '' : 's'}
                    </span>
                  </div>

                  <EvidencePreview files={files} fileFindings={result.fileFindings} />

                  {result.observationNote && (
                    <div className="rounded-xl border border-[#DCE5D8] bg-white px-4 py-3">
                      <p className="text-[10px] font-semibold tracking-[0.12em] text-[#4A5F55] uppercase">
                        Observation Note
                      </p>
                      <p className="mt-1 text-xs leading-relaxed text-[#0E1F18]">
                        {result.observationNote}
                      </p>
                    </div>
                  )}
                </section>
              </div>

              {/* D. Collapsible "Why this result?" */}
              {result.reasoning.length > 0 && (
                <section className="mt-10 border-t border-[#DCE5D8] pt-6">
                  <button
                    type="button"
                    onClick={() => setWhyOpen((prev) => !prev)}
                    aria-expanded={whyOpen}
                    className="flex w-full items-center justify-between py-2 text-left"
                  >
                    <span className="font-display text-lg font-medium text-[#0E1F18]">
                      Why this result?
                    </span>
                    <ChevronDown
                      className={`h-5 w-5 text-[#4A5F55] transition-transform duration-200 ${
                        whyOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </button>

                  <AnimatePresence initial={false}>
                    {whyOpen && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                        className="overflow-hidden"
                      >
                        <dl className="mt-3 space-y-4 pb-2">
                          {result.reasoning.map((pt, i) => (
                            <div
                              key={`${pt.aspect}-${i}`}
                              className="rounded-xl bg-[#F6F8F3] px-4 py-3.5"
                            >
                              <dt className="text-xs font-semibold text-[#0E1F18]">{pt.aspect}</dt>
                              <dd className="mt-1 text-[13px] leading-relaxed text-[#4A5F55]">
                                {pt.explanation}
                              </dd>
                            </div>
                          ))}
                        </dl>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </section>
              )}

              {/* F. Collapsible Advanced Details (only non-empty sections shown) */}
              {result.advancedDetails.filter((s) => s.items.length > 0 || s.summary).length > 0 && (
                <section className="mt-6 border-t border-[#DCE5D8] pt-6">
                  <p className="mb-3 text-[11px] font-semibold tracking-[0.14em] text-[#4A5F55] uppercase">
                    Scientific & Technical Details
                  </p>

                  <div className="divide-y divide-[#DCE5D8] rounded-xl border border-[#DCE5D8]">
                    {result.advancedDetails
                      .filter((s) => s.items.length > 0 || s.summary)
                      .map((section) => {
                        const isOpen = openAdvancedId === section.id;
                        return (
                          <div key={section.id}>
                            <button
                              type="button"
                              onClick={() =>
                                setOpenAdvancedId((prev) =>
                                  prev === section.id ? null : section.id
                                )
                              }
                              aria-expanded={isOpen}
                              className="flex w-full items-center justify-between px-4 py-3.5 text-left transition-colors hover:bg-[#F6F8F3]"
                            >
                              <span className="text-sm font-medium text-[#0E1F18]">
                                {section.title}
                              </span>
                              <ChevronDown
                                className={`h-4 w-4 text-[#4A5F55] transition-transform ${
                                  isOpen ? 'rotate-180' : ''
                                }`}
                              />
                            </button>

                            <AnimatePresence initial={false}>
                              {isOpen && (
                                <motion.div
                                  initial={{ height: 0, opacity: 0 }}
                                  animate={{ height: 'auto', opacity: 1 }}
                                  exit={{ height: 0, opacity: 0 }}
                                  transition={{ duration: 0.22 }}
                                  className="overflow-hidden"
                                >
                                  <div className="border-t border-[#DCE5D8]/70 bg-[#F6F8F3] px-4 py-4">
                                    {section.summary && (
                                      <p className="text-xs leading-relaxed text-[#4A5F55]">
                                        {section.summary}
                                      </p>
                                    )}
                                    {section.items.length > 0 && (
                                      <dl className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                                        {section.items.map((kv) => (
                                          <div
                                            key={kv.label}
                                            className="rounded-lg border border-[#DCE5D8] bg-white px-3 py-2"
                                          >
                                            <dt className="text-[10px] font-medium tracking-[0.06em] text-[#4A5F55] uppercase">
                                              {kv.label}
                                            </dt>
                                            <dd className="mt-0.5 text-xs font-medium text-[#0E1F18]">
                                              {kv.value}
                                            </dd>
                                          </div>
                                        ))}
                                      </dl>
                                    )}
                                  </div>
                                </motion.div>
                              )}
                            </AnimatePresence>
                          </div>
                        );
                      })}
                  </div>
                </section>
              )}
            </div>

            {/* Footer Actions */}
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-t border-[#DCE5D8] bg-[#F6F8F3] px-5 py-4 sm:px-8">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={scrollToOriginalFiles}
                  className="rounded-full border border-[#DCE5D8] bg-white px-4 py-2 text-xs font-medium text-[#0E1F18] transition-colors hover:bg-[#EAF3E4]"
                >
                  View original files
                </button>
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-full px-4 py-2 text-xs font-medium text-[#4A5F55] transition-colors hover:text-[#0E1F18]"
                >
                  Return to predictions
                </button>
              </div>

              <button
                type="button"
                onClick={onStartAnother}
                className="inline-flex items-center gap-1.5 rounded-full bg-[#1B3B2A] px-5 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-[#10271D]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Start another analysis</span>
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
