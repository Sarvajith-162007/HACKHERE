/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_API_PREDICT_ENDPOINT?: string;
  readonly VITE_API_STATUS_ENDPOINT?: string;
  readonly VITE_API_REPORT_ENDPOINT?: string;
  readonly VITE_API_HEALTH_ENDPOINT?: string;
  readonly VITE_DEMO_MODE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
