import { useState, useCallback, useEffect, useRef } from 'react'
import type { ChatMessage, LoadInfo } from '../types'

let messageIdCounter = 0
function nextId() {
  return `msg-${++messageIdCounter}-${Date.now()}`
}

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [modelLoaded, setModelLoaded] = useState(false)
  const [loadInfo, setLoadInfo] = useState<LoadInfo | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const streamBufferRef = useRef('')

  // Check model status on mount
  useEffect(() => {
    window.crabinfer.isModelLoaded().then(setModelLoaded)
    // Rebuilds the backend badge after a webview reload.
    window.crabinfer.getBackend().then(setLoadInfo)
  }, [])

  // Listen for stream tokens
  useEffect(() => {
    const unsub = window.crabinfer.onStreamToken((token, done) => {
      streamBufferRef.current += token
      const content = streamBufferRef.current

      setMessages((prev) => {
        const last = prev[prev.length - 1]
        if (last?.role === 'assistant') {
          return [...prev.slice(0, -1), { ...last, content }]
        }
        return prev
      })

      if (done) {
        setIsStreaming(false)
        // Fetch stats
        window.crabinfer.getLastStats().then((stats) => {
          if (stats) {
            setMessages((prev) => {
              const last = prev[prev.length - 1]
              if (last?.role === 'assistant') {
                return [...prev.slice(0, -1), { ...last, stats }]
              }
              return prev
            })
          }
        })
      }
    })
    return unsub
  }, [])

  const loadModel = useCallback(async (modelPath: string) => {
    setLoadError(null)
    try {
      const info = await window.crabinfer.loadModel(modelPath)
      setLoadInfo(info)
      setModelLoaded(true)
      return info
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setLoadError(msg)
      setLoadInfo(null)
      // A failed load also drops the previously loaded model; ask the backend.
      setModelLoaded(await window.crabinfer.isModelLoaded())
      // Rethrow so ModelSelector can reset its per-row state.
      throw err
    }
  }, [])

  const unloadModel = useCallback(async () => {
    await window.crabinfer.unloadModel()
    setModelLoaded(false)
    setLoadInfo(null)
  }, [])

  const clearLoadError = useCallback(() => setLoadError(null), [])

  const sendMessage = useCallback(
    async (content: string) => {
      if (!modelLoaded || isStreaming) return

      const userMsg: ChatMessage = {
        id: nextId(),
        role: 'user',
        content,
        timestamp: Date.now(),
      }

      const assistantMsg: ChatMessage = {
        id: nextId(),
        role: 'assistant',
        content: '',
        timestamp: Date.now(),
      }

      setMessages((prev) => [...prev, userMsg, assistantMsg])
      setIsStreaming(true)
      streamBufferRef.current = ''

      const systemMsg = {
        role: 'system',
        content: 'You are a helpful AI assistant running locally via CrabInfer. Be concise and helpful.',
      }
      const apiMessages = [
        systemMsg,
        ...[...messages, userMsg].map((m) => ({
          role: m.role,
          content: m.content,
        })),
      ]

      try {
        // No UI timeout: the backend always emits a final `done` token, and
        // Stop is the way to end a long reply.
        await window.crabinfer.streamStart(apiMessages, 1024)
      } catch (err) {
        console.error('Inference error:', err)
        setIsStreaming(false)
        setMessages((prev) => {
          const last = prev[prev.length - 1]
          if (last?.role === 'assistant') {
            return [
              ...prev.slice(0, -1),
              { ...last, content: `Error: ${err instanceof Error ? err.message : String(err)}` },
            ]
          }
          return prev
        })
      }
    },
    [messages, modelLoaded, isStreaming]
  )

  const stopInference = useCallback(() => {
    window.crabinfer.stopInference()
    setIsStreaming(false)
  }, [])

  const clearMessages = useCallback(() => {
    setMessages([])
  }, [])

  return {
    messages,
    isStreaming,
    modelLoaded,
    loadInfo,
    loadError,
    clearLoadError,
    sendMessage,
    clearMessages,
    loadModel,
    unloadModel,
    stopInference,
  }
}
