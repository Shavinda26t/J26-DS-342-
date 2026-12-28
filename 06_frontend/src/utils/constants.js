export const COMPONENT_NAMES = ['Behavioral Drift', 'Digital Twin', 'Causal XAI', 'Safe RL'];

// HDD Data Collector installer (12_hdd_collector). Published as a GitHub
// Release asset; "latest/download" always points at the newest release.
export const COLLECTOR_DOWNLOAD_URL =
  import.meta.env.VITE_COLLECTOR_DOWNLOAD_URL ||
  'https://github.com/Shavinda26t/J26-DS-342-/releases/latest/download/HDDCollector-Setup.exe';
