import * as XLSX from 'xlsx';
import type { EvidenceModality, TabularPreviewData, UploadedEvidenceFile } from '../types/prediction';

export const AUDIO_EXTENSIONS = ['wav', 'mp3', 'm4a', 'flac', 'ogg'] as const;
export const IMAGE_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp'] as const;
export const DATA_EXTENSIONS = ['csv', 'xls', 'xlsx', 'json'] as const;

export const ALL_SUPPORTED_EXTENSIONS = [
  ...AUDIO_EXTENSIONS,
  ...IMAGE_EXTENSIONS,
  ...DATA_EXTENSIONS,
] as const;

export const ACCEPT_ATTRIBUTE = [
  ...ALL_SUPPORTED_EXTENSIONS.map((ext) => `.${ext}`),
  'audio/*',
  'image/*',
  'text/csv',
  'application/json',
  'application/vnd.ms-excel',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
].join(',');

export const MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024; // 100 MB per file

export function getFileExtension(fileName: string): string {
  const parts = fileName.split('.');
  if (parts.length < 2) return '';
  return parts[parts.length - 1].toLowerCase().trim();
}

export function detectModality(file: File): EvidenceModality | null {
  const ext = getFileExtension(file.name);
  if ((AUDIO_EXTENSIONS as readonly string[]).includes(ext)) return 'audio';
  if ((IMAGE_EXTENSIONS as readonly string[]).includes(ext)) return 'image';
  if ((DATA_EXTENSIONS as readonly string[]).includes(ext)) return 'data';

  // Fallback on MIME type when extension is unusual
  if (file.type.startsWith('audio/')) return 'audio';
  if (file.type.startsWith('image/')) return 'image';
  if (
    file.type === 'text/csv' ||
    file.type === 'application/json' ||
    file.type === 'application/vnd.ms-excel' ||
    file.type === 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
  ) {
    return 'data';
  }
  return null;
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb < 10 ? 1 : 0)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(mb < 10 ? 2 : 1)} MB`;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export interface FileValidationResult {
  valid: boolean;
  modality?: EvidenceModality;
  error?: string;
}

export function validateEvidenceFile(file: File): FileValidationResult {
  const ext = getFileExtension(file.name);
  const modality = detectModality(file);

  if (!modality) {
    return {
      valid: false,
      error: `Unsupported file type "${ext ? `.${ext}` : file.type || 'unknown'}". Supported: WAV, MP3, M4A, FLAC, OGG, JPG, PNG, WEBP, CSV, XLS, XLSX, JSON.`,
    };
  }

  if (file.size === 0) {
    return {
      valid: false,
      error: `"${file.name}" appears to be empty (0 bytes).`,
    };
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      valid: false,
      error: `"${file.name}" exceeds the ${formatFileSize(MAX_FILE_SIZE_BYTES)} per-file limit.`,
    };
  }

  return { valid: true, modality };
}

function normalizeCellValue(val: unknown): string | number | boolean | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') {
    return val;
  }
  return JSON.stringify(val);
}

/**
 * Lightweight RFC-4180 aware CSV line parser for client-side preview.
 */
function parseCsvText(text: string): TabularPreviewData {
  const lines = text
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((line) => line.trim().length > 0);

  if (lines.length === 0) {
    return { columns: [], rows: [], totalRows: 0 };
  }

  const splitCsvLine = (line: string): string[] => {
    const cells: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const char = line[i];
      if (char === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (char === ',' && !inQuotes) {
        cells.push(current.trim());
        current = '';
      } else {
        current += char;
      }
    }
    cells.push(current.trim());
    return cells;
  };

  const headers = splitCsvLine(lines[0]).map((h, i) => h || `Column ${i + 1}`);
  const dataLines = lines.slice(1);
  const sampleRows = dataLines.slice(0, 8).map((line) => {
    const values = splitCsvLine(line);
    const row: Record<string, string | number | boolean | null> = {};
    headers.forEach((col, idx) => {
      row[col] = values[idx] ?? null;
    });
    return row;
  });

  return {
    columns: headers,
    rows: sampleRows,
    totalRows: dataLines.length,
  };
}

export async function parseTabularPreview(file: File): Promise<TabularPreviewData> {
  const ext = getFileExtension(file.name);

  if (ext === 'csv') {
    const text = await file.text();
    return parseCsvText(text);
  }

  if (ext === 'json') {
    const text = await file.text();
    const parsed: unknown = JSON.parse(text);
    if (Array.isArray(parsed)) {
      const objRows = parsed.slice(0, 8).map((item) => {
        if (item && typeof item === 'object' && !Array.isArray(item)) {
          const out: Record<string, string | number | boolean | null> = {};
          Object.entries(item as Record<string, unknown>).forEach(([k, v]) => {
            out[k] = normalizeCellValue(v);
          });
          return out;
        }
        return { value: normalizeCellValue(item) };
      });
      const colSet = new Set<string>();
      objRows.forEach((r) => Object.keys(r).forEach((k) => colSet.add(k)));
      return {
        columns: Array.from(colSet).slice(0, 12),
        rows: objRows,
        totalRows: parsed.length,
      };
    }

    if (parsed && typeof parsed === 'object') {
      const entries = Object.entries(parsed as Record<string, unknown>);
      return {
        columns: ['key', 'value'],
        rows: entries.slice(0, 8).map(([key, value]) => ({
          key,
          value: normalizeCellValue(value),
        })),
        totalRows: entries.length,
      };
    }

    return {
      columns: ['value'],
      rows: [{ value: normalizeCellValue(parsed) }],
      totalRows: 1,
    };
  }

  if (ext === 'xls' || ext === 'xlsx') {
    const buffer = await file.arrayBuffer();
    const workbook = XLSX.read(buffer, { type: 'array' });
    const firstSheetName = workbook.SheetNames[0];
    if (!firstSheetName) {
      return { columns: [], rows: [], totalRows: 0 };
    }
    const worksheet = workbook.Sheets[firstSheetName];
    const jsonRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(worksheet, {
      defval: null,
    });
    const colSet = new Set<string>();
    jsonRows.slice(0, 20).forEach((row) => {
      Object.keys(row).forEach((k) => colSet.add(k));
    });
    const columns = Array.from(colSet).slice(0, 12);
    return {
      columns,
      rows: jsonRows.slice(0, 8).map((row) => {
        const out: Record<string, string | number | boolean | null> = {};
        columns.forEach((col) => {
          out[col] = normalizeCellValue(row[col]);
        });
        return out;
      }),
      totalRows: jsonRows.length,
      sheetName: firstSheetName,
    };
  }

  return { columns: [], rows: [], totalRows: 0 };
}

export async function readAudioDuration(url: string): Promise<number | undefined> {
  return new Promise((resolve) => {
    const audio = document.createElement('audio');
    audio.preload = 'metadata';
    const cleanup = () => {
      audio.onloadedmetadata = null;
      audio.onerror = null;
    };
    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : undefined;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      cleanup();
      resolve(undefined);
    };
    audio.src = url;
  });
}

export async function prepareEvidenceFile(file: File): Promise<UploadedEvidenceFile> {
  const validation = validateEvidenceFile(file);
  const ext = getFileExtension(file.name);
  const id = `ev_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;

  if (!validation.valid || !validation.modality) {
    return {
      id,
      file,
      name: file.name,
      size: file.size,
      mimeType: file.type || 'application/octet-stream',
      extension: ext,
      modality: 'data',
      uploadProgress: 0,
      status: 'error',
      errorMessage: validation.error || 'Unsupported file.',
    };
  }

  const modality = validation.modality;
  const previewUrl =
    modality === 'image' || modality === 'audio'
      ? URL.createObjectURL(file)
      : undefined;

  const entry: UploadedEvidenceFile = {
    id,
    file,
    name: file.name,
    size: file.size,
    mimeType: file.type || 'application/octet-stream',
    extension: ext,
    modality,
    previewUrl,
    uploadProgress: 0,
    status: 'uploading',
  };

  if (modality === 'audio' && previewUrl) {
    entry.audioDuration = await readAudioDuration(previewUrl);
  }

  if (modality === 'data') {
    try {
      entry.tabularPreview = await parseTabularPreview(file);
    } catch {
      entry.tabularError = 'Preview unavailable, though the file can still be submitted.';
    }
  }

  return entry;
}

export function generateProcessingStages(
  files: UploadedEvidenceFile[],
  hasNote: boolean
): Array<{ id: 'preparing' | 'audio' | 'image' | 'data' | 'correlating' | 'generating'; label: string; detail: string }> {
  const modalities = new Set(files.map((f) => f.modality));
  const stages: Array<{ id: 'preparing' | 'audio' | 'image' | 'data' | 'correlating' | 'generating'; label: string; detail: string }> = [
    {
      id: 'preparing',
      label: 'Preparing evidence',
      detail: `Packaging ${files.length} submitted file${files.length === 1 ? '' : 's'}${hasNote ? ' and field notes' : ''} for inspection.`,
    },
  ];

  if (modalities.has('audio')) {
    stages.push({
      id: 'audio',
      label: 'Processing audio',
      detail: 'Evaluating recording quality, background noise and acoustic signal characteristics.',
    });
  }
  if (modalities.has('image')) {
    stages.push({
      id: 'image',
      label: 'Analysing images',
      detail: 'Checking image clarity, detecting animal presence and comparing visual patterns.',
    });
  }
  if (modalities.has('data')) {
    stages.push({
      id: 'data',
      label: 'Reading structured data',
      detail: 'Parsing submitted tabular records and aligning ecological attributes.',
    });
  }
  if (modalities.size > 1 || hasNote) {
    stages.push({
      id: 'correlating',
      label: 'Correlating ecological information',
      detail: 'Cross-checking signals across modalities alongside available context.',
    });
  }

  stages.push({
    id: 'generating',
    label: 'Generating the analysis report',
    detail: 'Compiling findings, uncertainty notes and recommended next steps.',
  });

  return stages;
}
