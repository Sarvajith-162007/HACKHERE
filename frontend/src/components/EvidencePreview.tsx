import React, { useState } from 'react';
import {
  AudioWaveform,
  FileSpreadsheet,
  Image as ImageIcon,
  Maximize2,
  X,
} from 'lucide-react';
import type { FileSpecificFinding, UploadedEvidenceFile } from '../types/prediction';
import { formatFileSize } from '../utils/fileHelpers';
import { AudioWaveformPreview } from './AudioWaveformPreview';

interface EvidencePreviewProps {
  files: UploadedEvidenceFile[];
  fileFindings: FileSpecificFinding[];
}

export const EvidencePreview: React.FC<EvidencePreviewProps> = ({ files, fileFindings }) => {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [lightboxCaption, setLightboxCaption] = useState<string>('');

  if (files.length === 0) {
    return (
      <div className="rounded-xl border border-[#DCE5D8] bg-[#F6F8F3] p-5 text-sm text-[#4A5F55]">
        No source files were attached to this observation.
      </div>
    );
  }

  const safeIndex = Math.min(selectedIndex, files.length - 1);
  const activeFile = files[safeIndex];
  const associatedFinding = fileFindings.find(
    (ff) => ff.fileId === activeFile.id || ff.fileName === activeFile.name
  );

  return (
    <div className="space-y-4">
      {/* Compact file selector for multi-file evidence */}
      {files.length > 1 && (
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Submitted evidence files">
          {files.map((file, idx) => {
            const isSelected = idx === safeIndex;
            const Icon =
              file.modality === 'audio'
                ? AudioWaveform
                : file.modality === 'image'
                  ? ImageIcon
                  : FileSpreadsheet;
            return (
              <button
                key={file.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => setSelectedIndex(idx)}
                className={`inline-flex max-w-[220px] items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                  isSelected
                    ? 'border-[#1B3B2A] bg-[#1B3B2A] text-white'
                    : 'border-[#DCE5D8] bg-white text-[#4A5F55] hover:border-[#1B3B2A]/45 hover:text-[#0E1F18]'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">{file.name}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Active source evidence display */}
      <div className="space-y-3">
        {activeFile.modality === 'image' && activeFile.previewUrl && (
          <div className="space-y-3">
            <div
              className={`grid grid-cols-1 gap-3 ${
                associatedFinding?.processedArtifactUrl ? 'sm:grid-cols-2' : ''
              }`}
            >
              {/* Original uploaded image */}
              <div className="group relative overflow-hidden rounded-xl border border-[#DCE5D8] bg-[#F6F8F3]">
                <img
                  src={activeFile.previewUrl}
                  alt={`Submitted observation: ${activeFile.name}`}
                  className="max-h-[340px] w-full object-contain bg-[#0E1F18]/5"
                />

                {/* Optional backend-returned detection region boxes */}
                {associatedFinding?.detections?.map((det, i) => (
                  <div
                    key={`${det.label}-${i}`}
                    style={{
                      left: `${det.bbox.x * 100}%`,
                      top: `${det.bbox.y * 100}%`,
                      width: `${det.bbox.width * 100}%`,
                      height: `${det.bbox.height * 100}%`,
                    }}
                    className="pointer-events-none absolute rounded border-2 border-[#9FD66F]"
                  >
                    <span className="absolute -top-5 left-0 rounded bg-[#1B3B2A] px-1.5 py-0.5 text-[10px] font-medium text-white whitespace-nowrap">
                      {det.label}
                      {det.confidence !== undefined
                        ? ` ${Math.round(det.confidence * 100)}%`
                        : ''}
                    </span>
                  </div>
                ))}

                <button
                  type="button"
                  onClick={() => {
                    setLightboxUrl(activeFile.previewUrl ?? null);
                    setLightboxCaption(activeFile.name);
                  }}
                  aria-label={`Enlarge ${activeFile.name}`}
                  className="absolute right-2.5 bottom-2.5 inline-flex items-center gap-1 rounded-full bg-[#0E1F18]/80 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-sm transition-opacity hover:bg-[#0E1F18]"
                >
                  <Maximize2 className="h-3 w-3" />
                  <span>Enlarge</span>
                </button>
              </div>

              {/* Backend processed artifact (only shown if supplied) */}
              {associatedFinding?.processedArtifactUrl && (
                <div className="relative overflow-hidden rounded-xl border border-[#DCE5D8] bg-[#F6F8F3]">
                  <img
                    src={associatedFinding.processedArtifactUrl}
                    alt={associatedFinding.processedArtifactLabel || 'Model analysis output'}
                    className="max-h-[340px] w-full object-contain bg-[#0E1F18]/5"
                  />
                  <span className="absolute top-2.5 left-2.5 rounded-full bg-white/90 px-2.5 py-1 text-[10px] font-medium text-[#1B3B2A] shadow-sm">
                    {associatedFinding.processedArtifactLabel || 'Model visual output'}
                  </span>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#4A5F55]">
              <span className="font-medium text-[#0E1F18]">{activeFile.name}</span>
              <span>
                {activeFile.extension.toUpperCase()} · {formatFileSize(activeFile.size)}
              </span>
            </div>
          </div>
        )}

        {activeFile.modality === 'audio' && activeFile.previewUrl && (
          <div className="space-y-3">
            <AudioWaveformPreview
              file={activeFile.file}
              previewUrl={activeFile.previewUrl}
              fileName={activeFile.name}
            />

            {/* Optional backend-returned spectrogram alongside original recording */}
            {associatedFinding?.processedArtifactUrl && (
              <div className="overflow-hidden rounded-xl border border-[#DCE5D8] bg-[#F6F8F3] p-3">
                <p className="mb-2 text-[11px] font-medium text-[#0E1F18]">
                  {associatedFinding.processedArtifactLabel || 'Returned spectrogram'}
                </p>
                <img
                  src={associatedFinding.processedArtifactUrl}
                  alt={`Spectrogram for ${activeFile.name}`}
                  className="max-h-[220px] w-full rounded-lg object-contain bg-[#0E1F18]"
                />
              </div>
            )}
          </div>
        )}

        {activeFile.modality === 'data' && (
          <div className="space-y-3">
            <div className="rounded-xl border border-[#DCE5D8] bg-[#F6F8F3] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <FileSpreadsheet className="h-4 w-4 shrink-0 text-[#1B3B2A]" />
                  <span className="truncate text-xs font-medium text-[#0E1F18]">
                    {activeFile.name}
                  </span>
                </div>
                <span className="text-[11px] text-[#4A5F55]">
                  {activeFile.extension.toUpperCase()} · {formatFileSize(activeFile.size)}
                  {activeFile.tabularPreview?.sheetName
                    ? ` · Sheet: ${activeFile.tabularPreview.sheetName}`
                    : ''}
                </span>
              </div>

              {activeFile.tabularPreview && activeFile.tabularPreview.columns.length > 0 ? (
                <div className="mt-3 overflow-x-auto rounded-lg border border-[#DCE5D8] bg-white">
                  <table className="w-full border-collapse text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-[#DCE5D8] bg-[#F6F8F3]">
                        {activeFile.tabularPreview.columns.map((col) => (
                          <th
                            key={col}
                            className="px-3 py-2 font-semibold whitespace-nowrap text-[#0E1F18]"
                          >
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeFile.tabularPreview.rows.map((row, rIdx) => (
                        <tr
                          key={rIdx}
                          className="border-b border-[#DCE5D8]/60 last:border-b-0"
                        >
                          {activeFile.tabularPreview?.columns.map((col) => (
                            <td
                              key={col}
                              className="max-w-[180px] truncate px-3 py-2 text-[#4A5F55]"
                              title={String(row[col] ?? '')}
                            >
                              {row[col] === null || row[col] === undefined ? '—' : String(row[col])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {activeFile.tabularPreview.totalRows > activeFile.tabularPreview.rows.length && (
                    <p className="border-t border-[#DCE5D8] bg-[#F6F8F3] px-3 py-1.5 text-[10px] text-[#4A5F55]">
                      Showing {activeFile.tabularPreview.rows.length} of{' '}
                      {activeFile.tabularPreview.totalRows} submitted records.
                    </p>
                  )}
                </div>
              ) : (
                <p className="mt-2.5 text-xs text-[#4A5F55]">
                  {activeFile.tabularError || 'No tabular rows detected for preview.'}
                </p>
              )}
            </div>

            {/* Render chart ONLY when supported by returned backend analysis */}
            {associatedFinding?.chartSeries &&
              associatedFinding.chartSeries.points.length > 0 && (() => {
                const chartSeries = associatedFinding.chartSeries;
                const maxVal = Math.max(
                  ...chartSeries.points.map((p) => Math.abs(p.value)),
                  0.001
                );
                return (
                  <div className="rounded-xl border border-[#DCE5D8] bg-white p-4">
                    <p className="text-xs font-medium text-[#0E1F18]">{chartSeries.title}</p>
                    <div className="mt-3 space-y-2">
                      {chartSeries.points.map((pt) => (
                        <div key={pt.label} className="flex items-center gap-3 text-[11px]">
                          <span className="w-28 truncate text-[#4A5F55]">{pt.label}</span>
                          <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#EAF3E4]">
                            <div
                              className="h-full rounded-full bg-[#1B3B2A]"
                              style={{ width: `${(Math.abs(pt.value) / maxVal) * 100}%` }}
                            />
                          </div>
                          <span className="w-12 text-right font-medium text-[#0E1F18]">
                            {pt.value}
                            {chartSeries.unit ?? ''}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}
          </div>
        )}

        {/* Per-file association note */}
        {associatedFinding && (
          <div className="rounded-lg border-l-2 border-[#1B3B2A]/45 bg-[#F6F8F3] px-3.5 py-2.5 text-xs text-[#4A5F55]">
            <span className="font-semibold text-[#0E1F18]">{associatedFinding.statusLabel}: </span>
            {associatedFinding.note}
          </div>
        )}
      </div>

      {/* Image enlarge lightbox */}
      {lightboxUrl && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-black/85 p-5 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label={`Enlarged view of ${lightboxCaption}`}
          onClick={() => setLightboxUrl(null)}
        >
          <button
            type="button"
            onClick={() => setLightboxUrl(null)}
            aria-label="Close enlarged image"
            className="absolute top-5 right-5 flex h-10 w-10 items-center justify-center rounded-full bg-white/15 text-white transition-colors hover:bg-white/25"
          >
            <X className="h-5 w-5" />
          </button>
          <figure
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[90vh] max-w-5xl flex-col items-center gap-3"
          >
            <img
              src={lightboxUrl}
              alt={lightboxCaption}
              className="max-h-[82vh] w-auto rounded-lg object-contain"
            />
            <figcaption className="text-xs text-white/80">{lightboxCaption}</figcaption>
          </figure>
        </div>
      )}
    </div>
  );
};
