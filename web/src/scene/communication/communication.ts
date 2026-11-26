export type AgentId = 'sender' | 'receiver'

/** Display units for a wave encoding. These settings do not describe a measured physical signal. */
export interface WaveVisualParameters {
  /** Peak displacement in world units, scaled by the visual intensity. */
  amplitude: number
  /** Visual cycles per second. */
  frequency: number
  /** Spatial period in world units. */
  wavelength: number
  /** Starting offset in radians. */
  phase: number
  /** Fraction of the wave strength lost across the full channel, from 0 to 1. */
  attenuation: number
  /** Strength of the visual irregularity, from 0 to 1. */
  noise: number
}

export type WaveVisualOverrides = Readonly<Partial<WaveVisualParameters>>

/** Render input from a producer that supplies episode provenance and validates token IDs. */
export interface CommunicationEvent {
  id: string
  /** Absolute playback time in seconds. */
  timestamp: number
  /** Full source, travel and target sequence in seconds. */
  duration: number
  sourceAgentId: AgentId
  targetAgentId: AgentId
  tokenIds: readonly number[]
  /** Normalized activation strength supplied by the display adapter. */
  intensity?: number
  /** Normalized channel noise, when defined by the data producer. */
  channelNoise?: number
  sourceRegion?: string
  targetRegion?: string
  visual?: WaveVisualOverrides
  /** Absolute playback time in seconds at which propagation stops and the release begins. */
  interruptedAt?: number
}

export interface ChannelSample {
  eventId: string
  sourceAgentId: AgentId
  targetAgentId: AgentId
  /** Seconds since the event began. Held at the interruption time during release. */
  elapsed: number
  /** Normalized progress from the source anchor to the target anchor. */
  progress: number
  opacity: number
  visual: WaveVisualParameters
}

export interface AgentActivationSample {
  eventId: string
  tokenIds: readonly number[]
  agentId: AgentId
  stage: 'source' | 'target'
  region: string
  /** Normalized progress through this agent's activation stage. */
  progress: number
  strength: number
}

export interface CommunicationFrame {
  channels: readonly ChannelSample[]
  activations: readonly AgentActivationSample[]
}

const EMPTY_SAMPLES: readonly never[] = Object.freeze([])
const IDLE_FRAME: CommunicationFrame = Object.freeze({ channels: EMPTY_SAMPLES, activations: EMPTY_SAMPLES })

const CHANNEL_START = 0.2
const SOURCE_END = 0.3
const TARGET_START = 0.7
const CHANNEL_END = 0.8
const INTERRUPT_RELEASE = 0.3

function clamp(value: number, min = 0, max = 1): number {
  return Math.min(max, Math.max(min, value))
}

function finiteOr(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) ? value : fallback
}

function smoothstep(value: number): number {
  const t = clamp(value)
  return t * t * (3 - 2 * t)
}

function envelope(progress: number, ramp: number): number {
  return smoothstep(progress / ramp) * smoothstep((1 - progress) / ramp)
}

function isAgentId(value: string): value is AgentId {
  return value === 'sender' || value === 'receiver'
}

function mapWaveVisualParameters(event: CommunicationEvent, intensity: number): WaveVisualParameters {
  const visual = event.visual
  return {
    amplitude: clamp(finiteOr(visual?.amplitude, 0.075)) * intensity,
    frequency: clamp(finiteOr(visual?.frequency, 1.35), 0, 24),
    wavelength: clamp(finiteOr(visual?.wavelength, 0.5), 0.01, 8),
    phase: finiteOr(visual?.phase, 0),
    attenuation: clamp(finiteOr(visual?.attenuation, 0.25)),
    noise: clamp(finiteOr(visual?.noise, finiteOr(event.channelNoise, 0))),
  }
}

/** Sample the current display state directly from playback time. Safe to pause, seek and overlap events. */
export function sampleCommunication(events: readonly CommunicationEvent[], time: number): CommunicationFrame {
  if (!Number.isFinite(time) || events.length === 0) return IDLE_FRAME

  const channels: ChannelSample[] = []
  const activations: AgentActivationSample[] = []

  for (const event of events) {
    const { id: eventId, timestamp, duration, sourceAgentId, targetAgentId } = event
    if (!Number.isFinite(timestamp) || !Number.isFinite(duration) || duration <= 0 ||
      !isAgentId(sourceAgentId) || !isAgentId(targetAgentId) || sourceAgentId === targetAgentId) continue

    const interruptedAt = finiteOr(event.interruptedAt, Infinity)
    const elapsed = Math.min(time, interruptedAt) - timestamp
    if (elapsed <= 0 || elapsed >= duration) continue

    const intensity = clamp(finiteOr(event.intensity, 0.8))
    const release = 1 - smoothstep((time - interruptedAt) / INTERRUPT_RELEASE)
    const activeStrength = intensity * release
    if (activeStrength <= 0) continue

    const timeline = elapsed / duration
    const sourceProgress = timeline / SOURCE_END
    const sourceStrength = envelope(sourceProgress, 0.24) * activeStrength
    if (sourceStrength > 0) {
      activations.push({
        eventId, tokenIds: event.tokenIds, agentId: sourceAgentId, stage: 'source', region: event.sourceRegion || 'temple',
        progress: sourceProgress, strength: sourceStrength,
      })
    }

    const channelProgress = (timeline - CHANNEL_START) / (CHANNEL_END - CHANNEL_START)
    const opacity = envelope(channelProgress, 0.18) * activeStrength
    if (opacity > 0) {
      channels.push({
        eventId, sourceAgentId, targetAgentId, elapsed, progress: channelProgress,
        opacity, visual: mapWaveVisualParameters(event, intensity),
      })
    }

    const targetProgress = (timeline - TARGET_START) / (1 - TARGET_START)
    const targetStrength = envelope(targetProgress, 0.24) * activeStrength
    if (targetStrength > 0) {
      activations.push({
        eventId, tokenIds: event.tokenIds, agentId: targetAgentId, stage: 'target', region: event.targetRegion || 'cheek',
        progress: targetProgress, strength: targetStrength,
      })
    }
  }

  return channels.length > 0 || activations.length > 0 ? { channels, activations } : IDLE_FRAME
}
