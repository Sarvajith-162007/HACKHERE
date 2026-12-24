import React from 'react';
import { motion } from 'framer-motion';
import {
  AudioWaveform,
  FileSpreadsheet,
  Image as ImageIcon,
  X,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react';
import type { UploadedEvidenceFile } from '../types/prediction';
import { formatDuration, formatFileSize } from '../utils/fileHelpers';

interface FilePreviewProps {
  item: UploadedEvidenceFile;
  onRemove: (id: string) => void;
  disabled?: boolean;
}

export const FilePreview: React.FC<FilePreviewProps> = ({ item, onRemove, disabled }) => {
  const isError = item.status === 'error';

  const modalityBadge =
    item.modality === 'audio'
      ? { label: 'AUDIO', icon: AudioWaveform }
      : item.modality === 'image'
        ? { label: 'IMAGE', icon: ImageIcon }
        : { label: 'DATA', icon: FileSpreadsheet };

  const Icon = modalityBadge.icon;

  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 8, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, scale: 0.95 }}
      transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
      className={`group relative overflow-hidden rounded-xl border p-3 transition-colors ${
        isError
          ? 'border-red-400/40 bg-red-950/30'
          : 'border-[#DCEBD4]/14 bg-[#081713]/75 hover:border-[#DCEBD4]/26'
      }`}
    >
      <div className="flex items-start gap-3">
        {/* Visual thumbnail or modality tile */}
        {item.modality === 'image' && item.previewUrl && !isError ? (
          <img
            src={item.previewUrl}
            alt={item.name}
            className="h-12 w-12 shrink-0 rounded-lg border border-[#DCEBD4]/12 object-cover"
          />
        ) : (
          <div
            className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border ${
              isError
                ? 'border-red-400/30 bg-red-950/40 text-red-300'
                : 'border-[#DCEBD4]/14 bg-[#10271D] text-[#9FD66F]'
            }`}
          >
            {isError ? <AlertCircle className="h-5 w-5" /> : <Icon className="h-5 w-5" />}
          </div>
        )}

        {/* File info */}
        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-2">
            <p
              className="truncate text-[13px] font-medium text-[#F6F8F3]"
              title={item.name}
            >
              {item.name}
            </p>

            <button
              type="button"
              onClick={() => onRemove(item.id)}
              disabled={disabled}
              aria-label={`Remove ${item.name}`}
              className="shrink-0 rounded-md p-1 text-[#DCEBD4]/50 transition-colors hover:bg-[#1B3B2A] hover:text-[#F6F8F3] disabled:pointer-events-none disabled:opacity-40"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-[#DCEBD4]/60">
            <span className="font-medium tracking-[0.06em] text-[#9FD66F]/85 uppercase">
              {isError ? 'UNSUPPORTED' : `${modalityBadge.label} · ${item.extension.toUpperCase() || 'FILE'}`}
            </span>
            <span aria-hidden="true">·</span>
            <span>{formatFileSize(item.size)}</span>
            {item.audioDuration !== undefined && (
              <>
                <span aria-hidden="true">·</span>
                <span>{formatDuration(item.audioDuration)}</span>
              </>
            )}
            {item.tabularPreview && item.tabularPreview.columns.length > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span>
                  {item.tabularPreview.totalRows} row{item.tabularPreview.totalRows === 1 ? '' : 's'},{' '}
                  {item.tabularPreview.columns.length} col
                </span>
              </>
            )}
          </div>

          {/* Inline audio preview when ready */}
          {item.modality === 'audio' && item.previewUrl && !isError && (
            <audio
              controls
              preload="metadata"
              src={item.previewUrl}
              className="mt-2.5 h-8 w-full max-w-[300px] opacity-90"
              aria-label={`Preview audio ${item.name}`}
            />
          )}

          {/* Error message */}
          {isError && item.errorMessage && (
            <p className="mt-1.5 text-[11px] leading-snug text-red-200/90">
              {item.errorMessage}
            </p>
          )}

          {/* Upload / readiness progress */}
          {!isError && item.status === 'uploading' && (
            <div className="mt-2">
              <div className="h-1 w-full overflow-hidden rounded-full bg-[#1B3B2A]">
                <div
                  className="h-full rounded-full bg-[#9FD66F] transition-all duration-150"
                  style={{ width: `${item.uploadProgress}%` }}
                />
              </div>
              <p className="mt-1 text-[10px] text-[#DCEBD4]/50">
                Preparing preview… {item.uploadProgress}%
              </p>
            </div>
          )}

          {!isError && item.status === 'ready' && (
            <div className="mt-1.5 flex items-center gap-1 text-[10px] text-[#9FD66F]/80">
              <CheckCircle2 className="h-3 w-3" />
              <span>Ready for analysis</span>
            </div>
          )}
        </div>
      </div>
    </motion.div>
  );
};
