import React from 'react';
import { motion } from 'framer-motion';
import { Check, Loader2 } from 'lucide-react';
import type { ProcessingStage } from '../types/prediction';

interface ProcessingStatusProps {
  stages: ProcessingStage[];
  activeStageIndex: number;
  uploadProgress: number;
  isDemo: boolean;
  onCancel?: () => void;
}

export const ProcessingStatus: React.FC<ProcessingStatusProps> = ({
  stages,
  activeStageIndex,
  uploadProgress,
  isDemo,
  onCancel,
}) => {
  const safeIndex = Math.min(Math.max(activeStageIndex, 0), Math.max(stages.length - 1, 0));
  const currentStage = stages[safeIndex];
  const progressPercent =
    stages.length > 0 ? Math.round(((safeIndex + 0.55) / stages.length) * 100) : 10;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-2xl border border-[#9FD66F]/25 bg-[#0D2118] p-5"
      aria-live="polite"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Loader2 className="h-4 w-4 animate-spin text-[#9FD66F]" />
          <div>
            <p className="font-display text-sm font-medium text-[#F6F8F3]">
              {currentStage?.label || 'Analysing observation…'}
            </p>
            <p className="text-[11px] font-light text-[#DCEBD4]/65">
              {isDemo
                ? 'Demo preview mode · Simulating pipeline stages'
                : uploadProgress < 100
                  ? `Uploading evidence (${uploadProgress}%)`
                  : currentStage?.detail}
            </p>
          </div>
        </div>

        {onCancel && (
          <button
            type="button"
            onClick={onCancel}
            className="rounded-full border border-[#DCEBD4]/20 px-3 py-1 text-[11px] font-medium text-[#DCEBD4]/75 transition-colors hover:border-[#DCEBD4]/40 hover:text-[#F6F8F3]"
          >
            Cancel
          </button>
        )}
      </div>

      {/* Overall progress rail */}
      <div className="mt-4 h-1 w-full overflow-hidden rounded-full bg-[#1B3B2A]">
        <motion.div
          className="h-full rounded-full bg-[#9FD66F]"
          initial={{ width: '6%' }}
          animate={{ width: `${Math.min(progressPercent, 96)}%` }}
          transition={{ duration: 0.45, ease: 'easeOut' }}
        />
      </div>

      {/* Stage checklist */}
      <ul className="mt-4 space-y-2">
        {stages.map((stage, idx) => {
          const isCompleted = idx < safeIndex;
          const isActive = idx === safeIndex;

          return (
            <li
              key={stage.id}
              className={`flex items-start gap-2.5 text-xs transition-opacity ${
                isCompleted
                  ? 'text-[#DCEBD4]/82'
                  : isActive
                    ? 'text-[#F6F8F3]'
                    : 'text-[#DCEBD4]/38'
              }`}
            >
              <span
                className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                  isCompleted
                    ? 'border-[#9FD66F] bg-[#9FD66F]/20 text-[#9FD66F]'
                    : isActive
                      ? 'border-[#9FD66F] bg-[#081713]'
                      : 'border-[#DCEBD4]/20 bg-transparent'
                }`}
              >
                {isCompleted ? (
                  <Check className="h-2.5 w-2.5" />
                ) : isActive ? (
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#9FD66F]" />
                ) : null}
              </span>
              <span className={isActive ? 'font-medium' : 'font-light'}>{stage.label}</span>
            </li>
          );
        })}
      </ul>
    </motion.div>
  );
};
