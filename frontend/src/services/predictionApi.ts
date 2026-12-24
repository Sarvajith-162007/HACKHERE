import type {
  ApiJobStatusResponse,
  ApiSubmitResponse,
  BackendConnectionState,
  EvidenceSummaryRow,
  FileSpecificFinding,
  ObservationMetadata,
  PredictionResult,
  ProcessingStage,
  UploadedEvidenceFile,
} from '../types/prediction';
import { formatFileSize } from '../utils/fileHelpers';

/**
 * Modular Backend API Configuration
 *
 * Reads base URL and endpoint overrides from Vite environment variables (.env).
 * If VITE_API_BASE_URL is unset or VITE_DEMO_MODE=true, the service clearly runs
 * in DEMO MODE so the frontend can be evaluated end-to-end without fabricating
 * real ML predictions.
 */
export const API_CONFIG = {
  baseUrl: (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, ''),
  predictEndpoint: import.meta.env.VITE_API_PREDICT_ENDPOINT || '/api/v1/predict',
  statusEndpoint: import.meta.env.VITE_API_STATUS_ENDPOINT || '/api/v1/jobs',
  reportEndpoint: import.meta.env.VITE_API_REPORT_ENDPOINT || '/api/v1/reports',
  healthEndpoint: import.meta.env.VITE_API_HEALTH_ENDPOINT || '/api/v1/health',
  forceDemo: String(import.meta.env.VITE_DEMO_MODE ?? '').toLowerCase() === 'true',
  pollIntervalMs: 1200,
  maxPollAttempts: 120,
} as const;

export function isDemoMode(): boolean {
  return API_CONFIG.forceDemo || !API_CONFIG.baseUrl;
}

export function getInitialConnectionState(): BackendConnectionState {
  if (API_CONFIG.forceDemo) {
    return {
      mode: 'demo',
      reason: 'Demo mode enabled via VITE_DEMO_MODE=true',
    };
  }
  if (!API_CONFIG.baseUrl) {
    return {
      mode: 'demo',
      reason: 'No backend endpoint configured (VITE_API_BASE_URL is unset)',
    };
  }
  return {
    mode: 'live',
    baseUrl: API_CONFIG.baseUrl,
    reachable: null,
  };
}

/**
 * Optional backend health check when VITE_API_BASE_URL is configured.
 */
export async function checkBackendHealth(signal?: AbortSignal): Promise<boolean> {
  if (isDemoMode()) return false;
  try {
    const response = await fetch(`${API_CONFIG.baseUrl}${API_CONFIG.healthEndpoint}`, {
      method: 'GET',
      signal,
    });
    return response.ok;
  } catch {
    return false;
  }
}

/**
 * Builds multipart/form-data payload for the backend ML inference API.
 * Adjust field names here if your backend contract uses different keys.
 */
export function buildPredictionFormData(
  files: UploadedEvidenceFile[],
  metadata: ObservationMetadata
): FormData {
  const formData = new FormData();

  files.forEach((entry) => {
    formData.append('files', entry.file, entry.name);
    formData.append(
      'file_manifest',
      JSON.stringify({
        id: entry.id,
        name: entry.name,
        modality: entry.modality,
        extension: entry.extension,
        size: entry.size,
      })
    );
  });

  if (metadata.note.trim()) {
    formData.append('observation_note', metadata.note.trim());
  }

  formData.append(
    'metadata',
    JSON.stringify({
      note: metadata.note.trim() || undefined,
      location: metadata.location?.trim() || undefined,
      recordedAt: metadata.recordedAt || undefined,
      habitat: metadata.habitat?.trim() || undefined,
      weather: metadata.weather?.trim() || undefined,
      submittedAt: new Date().toISOString(),
    })
  );

  return formData;
}

/**
 * Normalizes a live backend response into the strongly-typed PredictionResult contract.
 * Does NOT invent species names, confidence scores, or scientific claims if absent.
 */
function normalizeBackendResponse(
  raw: Record<string, unknown>,
  files: UploadedEvidenceFile[],
  note: string
): PredictionResult {
  if (
    typeof raw.findingTitle === 'string' &&
    typeof raw.findingCategory === 'string' &&
    Array.isArray(raw.evidenceSummary)
  ) {
    return {
      ...(raw as unknown as PredictionResult),
      id: typeof raw.id === 'string' ? raw.id : `rep_${Date.now()}`,
      timestamp:
        typeof raw.timestamp === 'string' ? raw.timestamp : new Date().toISOString(),
      isDemo: false,
      observationNote: note.trim() || (raw.observationNote as string | undefined),
      rawBackendPayload: raw,
    };
  }

  // Defensive mapping when an external backend returns a lighter JSON contract
  const fallbackCategory =
    typeof raw.category === 'string'
      ? (raw.category as PredictionResult['findingCategory'])
      : 'AMBIGUOUS_OBSERVATION';

  return {
    id: typeof raw.id === 'string' ? raw.id : `rep_${Date.now()}`,
    jobId: typeof raw.jobId === 'string' ? raw.jobId : undefined,
    timestamp: new Date().toISOString(),
    isDemo: false,
    findingCategory: fallbackCategory,
    findingTitle:
      typeof raw.title === 'string'
        ? raw.title
        : typeof raw.label === 'string'
          ? raw.label
          : 'ANALYSIS COMPLETED',
    speciesName: typeof raw.species === 'string' ? raw.species : undefined,
    commonName: typeof raw.common_name === 'string' ? raw.common_name : undefined,
    confidenceLabel:
      typeof raw.confidence_label === 'string' ? raw.confidence_label : undefined,
    confidenceValue:
      typeof raw.confidence === 'number' ? raw.confidence : undefined,
    uncertaintyLabel:
      typeof raw.uncertainty === 'string' ? raw.uncertainty : undefined,
    plainExplanation:
      typeof raw.explanation === 'string'
        ? raw.explanation
        : 'The backend returned a prediction payload for the submitted observation.',
    leftUnclassified: Boolean(raw.left_unclassified ?? raw.is_unknown ?? false),
    evidenceSummary: Array.isArray(raw.evidence_summary)
      ? (raw.evidence_summary as EvidenceSummaryRow[])
      : buildDefaultEvidenceSummary(files, note, false),
    reasoning: Array.isArray(raw.reasoning)
      ? (raw.reasoning as PredictionResult['reasoning'])
      : [],
    recommendedAction:
      raw.recommended_action && typeof raw.recommended_action === 'object'
        ? (raw.recommended_action as PredictionResult['recommendedAction'])
        : {
            title: 'Review returned analysis',
            description:
              'Inspect the submitted evidence alongside the backend output before logging this observation.',
          },
    fileFindings: Array.isArray(raw.file_findings)
      ? (raw.file_findings as FileSpecificFinding[])
      : files.map((f) => ({
          fileId: f.id,
          fileName: f.name,
          modality: f.modality,
          statusLabel: 'Processed by backend',
          note: `${formatFileSize(f.size)} · ${f.extension.toUpperCase()}`,
        })),
    advancedDetails: Array.isArray(raw.advanced_details)
      ? (raw.advanced_details as PredictionResult['advancedDetails'])
      : [],
    observationNote: note.trim() || undefined,
    rawBackendPayload: raw,
  };
}

function buildDefaultEvidenceSummary(
  files: UploadedEvidenceFile[],
  note: string,
  isDemo: boolean
): EvidenceSummaryRow[] {
  const audioFiles = files.filter((f) => f.modality === 'audio');
  const imageFiles = files.filter((f) => f.modality === 'image');
  const dataFiles = files.filter((f) => f.modality === 'data');

  const rows: EvidenceSummaryRow[] = [];

  if (audioFiles.length > 0) {
    rows.push({
      modalityLabel: 'AUDIO',
      status: isDemo ? 'uncertain' : 'confirmed',
      summary: isDemo
        ? `${audioFiles.length} recording${audioFiles.length === 1 ? '' : 's'} received. Live acoustic inference is not connected in demo mode.`
        : `${audioFiles.length} recording${audioFiles.length === 1 ? '' : 's'} analysed.`,
      sourceFileNames: audioFiles.map((f) => f.name),
    });
  }

  if (imageFiles.length > 0) {
    rows.push({
      modalityLabel: 'IMAGE',
      status: isDemo ? 'uncertain' : 'confirmed',
      summary: isDemo
        ? `${imageFiles.length} image${imageFiles.length === 1 ? '' : 's'} received. Live visual detection is not connected in demo mode.`
        : `${imageFiles.length} image${imageFiles.length === 1 ? '' : 's'} analysed.`,
      sourceFileNames: imageFiles.map((f) => f.name),
    });
  }

  if (dataFiles.length > 0) {
    rows.push({
      modalityLabel: 'ECOLOGICAL DATA',
      status: isDemo ? 'uncertain' : 'confirmed',
      summary: isDemo
        ? `${dataFiles.length} structured file${dataFiles.length === 1 ? '' : 's'} parsed locally for preview.`
        : `${dataFiles.length} structured dataset${dataFiles.length === 1 ? '' : 's'} processed.`,
      sourceFileNames: dataFiles.map((f) => f.name),
    });
  }

  if (note.trim()) {
    rows.push({
      modalityLabel: 'ECOLOGICAL CONTEXT',
      status: 'confirmed',
      summary: `Observation note attached: "${note.trim().slice(0, 140)}${note.trim().length > 140 ? '…' : ''}"`,
    });
  } else {
    rows.push({
      modalityLabel: 'ECOLOGICAL CONTEXT',
      status: 'missing',
      summary: 'No location, habitat or timing notes were supplied with this observation.',
    });
  }

  return rows;
}

/**
 * Generates a clearly labelled, representative DEMO MODE response.
 * Intentionally avoids fabricating invented species names or fake model accuracy metrics
 * so demo previews never masquerade as real ML predictions.
 */
function buildDemoPreviewResult(
  files: UploadedEvidenceFile[],
  note: string
): PredictionResult {
  const modalities = new Set(files.map((f) => f.modality));
  const hasMultipleModalities = modalities.size > 1;
  const hasNote = note.trim().length > 0;

  // Determine an honest, representative open-set demo state based on submitted evidence shape
  const fileFindings: FileSpecificFinding[] = files.map((f) => ({
    fileId: f.id,
    fileName: f.name,
    modality: f.modality,
    statusLabel: 'Queued (Demo preview)',
    note:
      f.modality === 'audio'
        ? `Audio file validated (${f.extension.toUpperCase()}, ${formatFileSize(f.size)}). Live spectrogram extraction runs when the backend is connected.`
        : f.modality === 'image'
          ? `Image validated (${f.extension.toUpperCase()}, ${formatFileSize(f.size)}). Live wildlife detection runs when the backend is connected.`
          : `Structured dataset validated (${f.extension.toUpperCase()}, ${formatFileSize(f.size)}). Sample rows are shown from your actual file.`,
  }));

  const isInsufficient = files.length === 1 && !hasNote && files[0].modality === 'data';

  if (isInsufficient) {
    return {
      id: `demo_${Date.now()}`,
      timestamp: new Date().toISOString(),
      isDemo: true,
      demoDisclaimer:
        'DEMO MODE — Representative preview only. Connect VITE_API_BASE_URL to receive real ML predictions.',
      findingCategory: 'INSUFFICIENT_EVIDENCE',
      findingTitle: 'INSUFFICIENT EVIDENCE',
      leftUnclassified: true,
      plainExplanation:
        'In this demo preview, only structured metadata was attached without matching audio or camera-trap imagery. When connected to the live model, ZENVIA avoids assigning a species label from incomplete evidence alone.',
      evidenceSummary: buildDefaultEvidenceSummary(files, note, true),
      reasoning: [
        {
          aspect: 'Open-set safeguard',
          explanation:
            'ZENVIA withholds species classification whenever the submitted evidence lacks primary acoustic or visual signals.',
        },
        {
          aspect: 'Demo adapter active',
          explanation:
            'No ML backend URL is configured (VITE_API_BASE_URL is unset), so this output illustrates the report structure rather than a real inference result.',
        },
      ],
      recommendedAction: {
        title: 'Pair this dataset with audio or imagery',
        description:
          'Upload corresponding wildlife recordings or camera-trap images and connect the inference API to evaluate species matches and unknown patterns.',
        isDiscoveryLead: false,
      },
      fileFindings,
      advancedDetails: [
        {
          id: 'model',
          title: 'Model & integration status',
          summary:
            'This frontend is wired to a modular multipart/form-data API service ready for your ML backend.',
          items: [
            { label: 'Execution mode', value: 'Demo adapter (client-side preview)' },
            { label: 'Expected endpoint', value: API_CONFIG.predictEndpoint },
            { label: 'Env configuration', value: 'VITE_API_BASE_URL' },
          ],
        },
      ],
      observationNote: note.trim() || undefined,
    };
  }

  return {
    id: `demo_${Date.now()}`,
    timestamp: new Date().toISOString(),
    isDemo: true,
    demoDisclaimer:
      'DEMO MODE — Representative preview only. No machine-learning inference was executed and no species prediction has been claimed.',
    findingCategory: 'POTENTIALLY_UNFAMILIAR',
    findingTitle: 'POTENTIALLY UNFAMILIAR OBSERVATION',
    uncertaintyLabel: 'Open-set evaluation awaiting live backend',
    leftUnclassified: true,
    plainExplanation:
      'This sample report demonstrates how ZENVIA presents an open-set observation without forcing an unfamiliar input into a predefined species category. Connect the ML backend to run actual acoustic, visual and ecological inference on your uploaded files.',
    evidenceSummary: buildDefaultEvidenceSummary(files, note, true),
    reasoning: [
      {
        aspect: 'Why it was left unclassified',
        explanation:
          'In Demo Mode, ZENVIA never fabricates a species identification or confidence score. This mirrors the platform’s real open-set principle: unfamiliar or unverified signals stay unclassified until evidence supports a match.',
      },
      {
        aspect: 'Evidence received',
        explanation: hasMultipleModalities
          ? 'Multiple evidence modalities were packaged together, preparing this observation for cross-modal correlation when the live pipeline is attached.'
          : 'Single-modality evidence was validated and displayed above exactly as uploaded.',
      },
      {
        aspect: 'Habitat & field context',
        explanation: hasNote
          ? 'Your field note was captured alongside the media so the backend can evaluate ecological plausibility.'
          : 'Adding location, habitat type or recording time helps the live pipeline assess ecological plausibility.',
      },
    ],
    recommendedAction: {
      title: hasNote
        ? 'Connect the backend or keep as a discovery lead'
        : 'Add ecological location information',
      description: hasNote
        ? 'An unknown result in ZENVIA is a discovery lead, not a failed prediction. When your inference endpoint is configured, this exact observation will be routed for species comparison and novelty scoring.'
        : 'Provide location, habitat or recording time notes so future analysis can compare this observation against expected regional biodiversity.',
      isDiscoveryLead: true,
    },
    fileFindings,
    advancedDetails: [
      ...(modalities.has('audio')
        ? [
            {
              id: 'acoustic' as const,
              title: 'Acoustic analysis and spectrogram',
              summary:
                'Returned spectrograms, noise separation metrics and call segments from the backend will appear here.',
              items: [
                { label: 'Submitted audio files', value: String(files.filter((f) => f.modality === 'audio').length) },
                { label: 'Spectrogram artifact', value: 'Supplied by live backend' },
              ],
            },
          ]
        : []),
      ...(modalities.has('image')
        ? [
            {
              id: 'visual' as const,
              title: 'Visual detection information',
              summary:
                'Bounding-box regions, animal presence checks and visual embeddings returned by the backend will appear here.',
              items: [
                { label: 'Submitted image files', value: String(files.filter((f) => f.modality === 'image').length) },
                { label: 'Detection overlays', value: 'Supplied by live backend' },
              ],
            },
          ]
        : []),
      {
        id: 'model',
        title: 'Model explanation & integration contract',
        summary:
          'Configure VITE_API_BASE_URL in your environment to switch from this Demo Mode adapter to your real inference endpoint.',
        items: [
          { label: 'Execution mode', value: 'Demo Mode (no fabricated predictions)' },
          { label: 'Predict endpoint', value: API_CONFIG.predictEndpoint },
          { label: 'Async status polling', value: `${API_CONFIG.statusEndpoint}/:jobId` },
        ],
      },
    ],
    observationNote: note.trim() || undefined,
  };
}

export interface RunPredictionOptions {
  files: UploadedEvidenceFile[];
  metadata: ObservationMetadata;
  stages: ProcessingStage[];
  onStageChange?: (stageIndex: number, stageLabel?: string) => void;
  onUploadProgress?: (percent: number) => void;
  signal?: AbortSignal;
}

/**
 * Primary prediction entry point used by the UI.
 * Transparently uses either the real backend (sync or async job polling) or
 * the clearly labelled Demo Mode adapter.
 */
export async function submitObservationAnalysis(
  options: RunPredictionOptions
): Promise<PredictionResult> {
  const { files, metadata, stages, onStageChange, onUploadProgress, signal } = options;

  if (files.length === 0) {
    throw new Error('Please upload at least one audio recording, image or structured dataset before analysing.');
  }

  // DEMO MODE path when no backend URL is configured
  if (isDemoMode()) {
    onUploadProgress?.(100);
    for (let i = 0; i < stages.length; i++) {
      if (signal?.aborted) throw new DOMException('Analysis cancelled', 'AbortError');
      onStageChange?.(i, stages[i].label);
      const stepMs = i === 0 ? 480 : 620;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(resolve, stepMs);
        signal?.addEventListener(
          'abort',
          () => {
            window.clearTimeout(timer);
            reject(new DOMException('Analysis cancelled', 'AbortError'));
          },
          { once: true }
        );
      });
    }
    return buildDemoPreviewResult(files, metadata.note);
  }

  // LIVE BACKEND path using multipart/form-data
  onStageChange?.(0, stages[0]?.label);
  const formData = buildPredictionFormData(files, metadata);
  const endpointUrl = `${API_CONFIG.baseUrl}${API_CONFIG.predictEndpoint}`;

  const submitPayload = await uploadMultipartWithProgress(
    endpointUrl,
    formData,
    onUploadProgress,
    signal
  );

  // Support both synchronous response and async job polling contract
  const typedSubmit = submitPayload as Partial<ApiSubmitResponse> & Record<string, unknown>;
  if (typedSubmit.mode === 'async' && typedSubmit.jobId) {
    return pollAsyncJob(typedSubmit.jobId, files, metadata.note, stages, onStageChange, signal);
  }

  if (typedSubmit.result && typeof typedSubmit.result === 'object') {
    onStageChange?.(stages.length - 1, stages[stages.length - 1]?.label);
    return normalizeBackendResponse(
      typedSubmit.result as unknown as Record<string, unknown>,
      files,
      metadata.note
    );
  }

  onStageChange?.(stages.length - 1, stages[stages.length - 1]?.label);
  return normalizeBackendResponse(typedSubmit, files, metadata.note);
}

function uploadMultipartWithProgress(
  url: string,
  formData: FormData,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url, true);
    xhr.setRequestHeader('Accept', 'application/json');

    if (signal) {
      signal.addEventListener(
        'abort',
        () => {
          xhr.abort();
          reject(new DOMException('Analysis cancelled', 'AbortError'));
        },
        { once: true }
      );
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        const pct = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      onProgress?.(100);
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const parsed = JSON.parse(xhr.responseText || '{}') as Record<string, unknown>;
          resolve(parsed);
        } catch {
          reject(new Error('The backend responded with invalid JSON.'));
        }
      } else {
        let message = `Server returned status ${xhr.status}`;
        try {
          const errJson = JSON.parse(xhr.responseText) as { error?: string; message?: string; detail?: string };
          message = errJson.error || errJson.message || errJson.detail || message;
        } catch {
          // keep fallback status message
        }
        reject(new Error(message));
      }
    };

    xhr.onerror = () => {
      reject(
        new Error(
          `Could not reach the ZENVIA backend at ${API_CONFIG.baseUrl}. Check that the server is running and CORS is enabled.`
        )
      );
    };

    xhr.send(formData);
  });
}

async function pollAsyncJob(
  jobId: string,
  files: UploadedEvidenceFile[],
  note: string,
  stages: ProcessingStage[],
  onStageChange?: (stageIndex: number, stageLabel?: string) => void,
  signal?: AbortSignal
): Promise<PredictionResult> {
  const statusUrl = `${API_CONFIG.baseUrl}${API_CONFIG.statusEndpoint}/${encodeURIComponent(jobId)}`;

  for (let attempt = 0; attempt < API_CONFIG.maxPollAttempts; attempt++) {
    if (signal?.aborted) throw new DOMException('Analysis cancelled', 'AbortError');

    const response = await fetch(statusUrl, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    });

    if (!response.ok) {
      throw new Error(`Failed to check analysis status (HTTP ${response.status}).`);
    }

    const job = (await response.json()) as ApiJobStatusResponse;

    if (job.stage) {
      const idx = stages.findIndex((s) => s.id === job.stage);
      if (idx >= 0) {
        onStageChange?.(idx, job.stageMessage || stages[idx].label);
      }
    }

    if (job.status === 'completed' && job.result) {
      return normalizeBackendResponse(
        job.result as unknown as Record<string, unknown>,
        files,
        note
      );
    }

    if (job.status === 'failed') {
      throw new Error(job.error || 'The backend analysis job failed.');
    }

    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(resolve, API_CONFIG.pollIntervalMs);
      signal?.addEventListener(
        'abort',
        () => {
          window.clearTimeout(timer);
          reject(new DOMException('Analysis cancelled', 'AbortError'));
        },
        { once: true }
      );
    });
  }

  throw new Error('Analysis timed out while waiting for the backend job to finish.');
}

/**
 * Exports a clean downloadable JSON analysis report containing findings, evidence metadata,
 * reasoning and (when live) raw backend payload.
 */
export function downloadPredictionReport(result: PredictionResult, files: UploadedEvidenceFile[]): void {
  const reportPayload = {
    platform: 'ZENVIA — Beyond the Canopy',
    reportId: result.id,
    generatedAt: result.timestamp,
    mode: result.isDemo ? 'DEMO_MODE' : 'LIVE_BACKEND',
    disclaimer: result.demoDisclaimer,
    finding: {
      category: result.findingCategory,
      title: result.findingTitle,
      speciesName: result.speciesName ?? null,
      commonName: result.commonName ?? null,
      confidenceLabel: result.confidenceLabel ?? null,
      uncertaintyLabel: result.uncertaintyLabel ?? null,
      leftUnclassified: result.leftUnclassified,
      explanation: result.plainExplanation,
    },
    submittedEvidence: files.map((f) => ({
      name: f.name,
      modality: f.modality,
      extension: f.extension,
      sizeBytes: f.size,
    })),
    observationNote: result.observationNote ?? null,
    evidenceSummary: result.evidenceSummary,
    reasoning: result.reasoning,
    recommendedAction: result.recommendedAction,
    advancedDetails: result.advancedDetails,
    rawBackendPayload: result.rawBackendPayload ?? undefined,
  };

  const blob = new Blob([JSON.stringify(reportPayload, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `zenvia-report-${result.id}.json`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
