/**
 * Drop-in replacement for the Electron preload bridge (`window.crabinfer`).
 *
 * Every method maps 1:1 to a Tauri command in `src-tauri/src/commands.rs`;
 * push-style channels (`on*`) map to Tauri events with the same names the
 * Electron IPC used. Components and hooks are unchanged from the Electron demo.
 */

import { invoke } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import type {
  CrabInferAPI,
  DownloadProgress,
  AppSettings,
  AgentToolExecution,
} from './types'

/**
 * Subscribe to a Tauri event and return a synchronous unsubscribe function,
 * matching the Electron `ipcRenderer.on` / `removeListener` contract.
 * `listen` is async, so an unsubscribe issued before it resolves is deferred.
 */
function subscribe<T>(event: string, handler: (payload: T) => void): () => void {
  let unlisten: UnlistenFn | null = null
  let cancelled = false
  listen<T>(event, (e) => handler(e.payload)).then((fn) => {
    if (cancelled) fn()
    else unlisten = fn
  })
  return () => {
    cancelled = true
    unlisten?.()
  }
}

type Msg = { role: string; content: string }

const api: CrabInferAPI = {
  // Device
  getDeviceInfo: () => invoke('device_info'),

  // Models
  getModelCatalog: () => invoke('models_catalog'),
  getRecommendedModels: () => invoke('models_recommended'),
  downloadModel: (catalogId: string) => invoke('models_download', { catalogId }),
  onDownloadProgress: (callback: (progress: DownloadProgress) => void) =>
    subscribe<DownloadProgress>('models:download-progress', callback),
  isModelDownloaded: (catalogId: string) => invoke('models_is_downloaded', { catalogId }),
  getModelPath: (catalogId: string) => invoke('models_path', { catalogId }),

  // Inference
  loadModel: (modelPath: string) => invoke('inference_load', { modelPath }),
  unloadModel: () => invoke('inference_unload'),
  isModelLoaded: () => invoke('inference_is_loaded'),
  getBackend: () => invoke('inference_backend'),
  complete: (messages: Msg[], maxTokens: number) =>
    invoke('inference_complete', { messages, maxTokens }),
  streamStart: (messages: Msg[], maxTokens: number) =>
    invoke('inference_stream_start', { messages, maxTokens }),
  onStreamToken: (callback: (token: string, done: boolean) => void) =>
    subscribe<{ text: string; done: boolean }>('inference:stream-token', (p) =>
      callback(p.text, p.done)
    ),
  stopInference: () => invoke('inference_stop'),
  getLastStats: () => invoke('inference_last_stats'),

  // Agent
  agentRun: (message: string, maxRounds?: number) =>
    invoke('agent_run', { message, maxRounds: maxRounds ?? null }),
  agentGetTools: () => invoke('agent_get_tools'),
  agentGetStatus: () => invoke('agent_get_status'),
  agentClearConversation: () => invoke('agent_clear_conversation'),
  agentGetConversation: () => invoke('agent_get_conversation'),
  onAgentToolExecuted: (callback: (exec: AgentToolExecution) => void) =>
    subscribe<AgentToolExecution>('agent:tool-executed', callback),
  onAgentConversationCleared: (callback: () => void) =>
    subscribe<null>('agent:conversation-cleared', () => callback()),

  // Facts/Memory
  agentAddFact: (key: string, value: string) => invoke('agent_add_fact', { key, value }),
  agentRemoveFact: (key: string) => invoke('agent_remove_fact', { key }),
  agentGetFacts: () => invoke('agent_get_facts'),

  // Settings
  getSettings: () => invoke('settings_get'),
  saveSettings: (settings: AppSettings) => invoke('settings_save', { settings }),

  // Window
  getVersion: () => invoke('app_version'),
}

window.crabinfer = api
