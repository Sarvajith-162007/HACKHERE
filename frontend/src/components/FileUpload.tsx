import React, { useRef, useState } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Upload, Plus, AlertTriangle, X } from 'lucide-react';
import { ACCEPT_ATTRIBUTE } from '../utils/fileHelpers';
import type { UploadedEvidenceFile } from '../types/prediction';
import { FilePreview } from './FilePreview';

interface FileUploadProps {
  files: UploadedEvidenceFile[];
  onFilesSelected: (fileList: FileList | File[]) => void;
  onRemoveFile: (id: string) => void;
  validationErrors: string[];
  onDismissError: (index: number) => void;
  disabled?: boolean;
  /** External trigger handle so the chat '+' icon button can open the same file picker */
  fileInputRef?: React.RefObject<HTMLInputElement | null>;
}

export const FileUpload: React.FC<FileUploadProps> = ({
  files,
  onFilesSelected,
  onRemoveFile,
  validationErrors,
  onDismissError,
  disabled,
  fileInputRef: externalRef,
}) => {
  const internalRef = useRef<HTMLInputElement | null>(null);
  const inputRef = externalRef ?? internalRef;
  const [isDragging, setIsDragging] = useState(false);

  const handleOpenPicker = () => {
    if (disabled) return;
    inputRef.current?.click();
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onFilesSelected(e.target.files);
    }
    e.target.value = '';
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFilesSelected(e.dataTransfer.files);
    }
  };

  return (
    <div className="space-y-3">
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={ACCEPT_ATTRIBUTE}
        onChange={handleInputChange}
        className="sr-only"
        aria-label="Upload wildlife recordings, camera-trap images, or ecological datasets"
      />

      {/* Drag-and-drop evidence area */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`rounded-2xl border border-dashed p-5 transition-all duration-200 ${
          isDragging
            ? 'border-[#9FD66F] bg-[#1B3B2A]/45'
            : files.length > 0
              ? 'border-[#DCEBD4]/18 bg-[#081713]/45'
              : 'border-[#DCEBD4]/22 bg-[#081713]/40 hover:border-[#9FD66F]/45'
        } ${disabled ? 'opacity-60' : ''}`}
      >
        {files.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-4 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-full border border-[#DCEBD4]/15 bg-[#10271D] text-[#9FD66F]">
              <Upload className="h-[18px] w-[18px]" />
            </div>
            <p className="mt-3 text-sm font-medium text-[#F6F8F3]">
              Drag and drop field evidence here
            </p>
            <p className="mt-1 max-w-md text-xs font-light leading-relaxed text-[#DCEBD4]/60">
              Audio (WAV, MP3, M4A, FLAC, OGG) · Images (JPG, PNG, WEBP) · Structured data (CSV,
              XLS, XLSX, JSON)
            </p>
            <button
              type="button"
              onClick={handleOpenPicker}
              disabled={disabled}
              className="mt-4 inline-flex items-center gap-1.5 rounded-full border border-[#DCEBD4]/24 bg-[#10271D] px-4 py-2 text-xs font-medium text-[#F6F8F3] transition-colors hover:border-[#9FD66F]/55 hover:bg-[#1B3B2A] disabled:pointer-events-none"
            >
              <Plus className="h-3.5 w-3.5 text-[#9FD66F]" />
              <span>Select files</span>
            </button>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <p className="text-xs font-medium text-[#DCEBD4]/75">
                {files.length} file{files.length === 1 ? '' : 's'} attached
              </p>
              <button
                type="button"
                onClick={handleOpenPicker}
                disabled={disabled}
                className="inline-flex items-center gap-1 rounded-full border border-[#DCEBD4]/18 px-3 py-1 text-[11px] font-medium text-[#9FD66F] transition-colors hover:border-[#9FD66F]/50 hover:bg-[#1B3B2A]/60 disabled:pointer-events-none"
              >
                <Plus className="h-3 w-3" />
                <span>Add more</span>
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <AnimatePresence initial={false}>
                {files.map((item) => (
                  <FilePreview
                    key={item.id}
                    item={item}
                    onRemove={onRemoveFile}
                    disabled={disabled}
                  />
                ))}
              </AnimatePresence>
            </div>
          </div>
        )}
      </div>

      {/* Validation feedback */}
      {validationErrors.length > 0 && (
        <div className="space-y-1.5" role="alert">
          {validationErrors.map((msg, idx) => (
            <div
              key={`${msg}-${idx}`}
              className="flex items-start gap-2 rounded-xl border border-amber-400/35 bg-amber-950/30 px-3.5 py-2.5 text-xs text-amber-100"
            >
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
              <p className="flex-1 leading-relaxed">{msg}</p>
              <button
                type="button"
                onClick={() => onDismissError(idx)}
                aria-label="Dismiss warning"
                className="text-amber-200/70 hover:text-amber-50"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
