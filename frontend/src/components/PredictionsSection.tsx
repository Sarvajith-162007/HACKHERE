import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import type {
  AnalysisSessionEntry,
  BackendConnectionState,
} from '../types/prediction';
import {
  checkBackendHealth,
  getInitialConnectionState,
} from '../services/predictionApi';
import { ChatWorkspace } from './ChatWorkspace';

interface PredictionsSectionProps {
  history: AnalysisSessionEntry[];
  onAddSessionEntry: (entry: AnalysisSessionEntry) => void;
  onUpdateSessionEntry: (
    id: string,
    updater: (prev: AnalysisSessionEntry) => AnalysisSessionEntry
  ) => void;
  onOpenReport: (entry: AnalysisSessionEntry) => void;
  onResetComposerRef?: React.MutableRefObject<(() => void) | null>;
}

export const PredictionsSection: React.FC<PredictionsSectionProps> = ({
  history,
  onAddSessionEntry,
  onUpdateSessionEntry,
  onOpenReport,
  onResetComposerRef,
}) => {
  const [connection, setConnection] = useState<BackendConnectionState>(() =>
    getInitialConnectionState()
  );

  useEffect(() => {
    if (connection.mode !== 'live') return;
    const controller = new AbortController();
    void checkBackendHealth(controller.signal).then((ok) => {
      setConnection((prev) =>
        prev.mode === 'live' ? { ...prev, reachable: ok } : prev
      );
    });
    return () => controller.abort();
    // run once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <section
      id="predictions"
      className="relative border-t border-[#DCEBD4]/10 bg-[#081713] py-24 sm:py-28 lg:py-32"
    >
      <div className="mx-auto max-w-5xl px-5 sm:px-8 lg:px-10">
        {/* Heading & Connection Mode Indicator */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.25 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
          className="mb-10 flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between"
        >
          <div>
            <p className="font-display text-xs font-medium tracking-[0.24em] text-[#9FD66F] uppercase">
              Observation Workspace
            </p>
            <h2 className="font-display mt-3 text-3xl font-light tracking-[-0.02em] text-[#F6F8F3] sm:text-4xl lg:text-[42px]">
              Your Predictions
            </h2>
            <p className="mt-3 text-[15px] font-light text-[#DCEBD4]/76 sm:text-base">
              Upload your field evidence. Let ZENVIA investigate.
            </p>
          </div>

          {/* Honest backend / demo indicator */}
          {connection.mode === 'demo' ? (
            <div
              className="inline-flex w-fit items-center gap-2 rounded-full border border-amber-300/30 bg-amber-950/35 px-3.5 py-1.5 text-[11px] font-medium text-amber-100"
              title={connection.reason}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-amber-300" aria-hidden="true" />
              <span>Demo Mode · Preview adapter active</span>
            </div>
          ) : (
            <div className="inline-flex w-fit items-center gap-2 rounded-full border border-[#9FD66F]/35 bg-[#1B3B2A]/60 px-3.5 py-1.5 text-[11px] font-medium text-[#DCEBD4]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  connection.reachable === false ? 'bg-amber-300' : 'bg-[#9FD66F]'
                }`}
                aria-hidden="true"
              />
              <span>
                {connection.reachable === false
                  ? 'Backend configured (unreachable)'
                  : 'Live ML backend connected'}
              </span>
            </div>
          )}
        </motion.div>

        <ChatWorkspace
          history={history}
          onAddSessionEntry={onAddSessionEntry}
          onUpdateSessionEntry={onUpdateSessionEntry}
          onOpenReport={onOpenReport}
          onResetComposerRef={onResetComposerRef}
        />

        <p className="mt-5 text-center text-[11px] font-light text-[#DCEBD4]/46">
          Backend URL configurable via <code className="text-[#DCEBD4]/68">VITE_API_BASE_URL</code>.
          Open-set findings are never forced into predefined species categories.
        </p>
      </div>
    </section>
  );
};
