import assert from 'node:assert/strict'
import test from 'node:test'
import { sampleCommunication } from '../src/scene/communication/communication.ts'

const forwardEvent = Object.freeze({
  id: 'forward',
  timestamp: 10,
  duration: 4,
  sourceAgentId: 'sender',
  targetAgentId: 'receiver',
  tokenIds: Object.freeze([2, 5]),
})
const idle = { channels: [], activations: [] }

test('an event activates its source, crosses the channel and activates its target before becoming idle', () => {
  const events = [forwardEvent]
  assert.deepEqual(sampleCommunication(events, 9), idle)
  assert.deepEqual(sampleCommunication(events, 10), idle)

  const source = sampleCommunication(events, 10.4)
  assert.deepEqual(source.channels, [])
  assert.equal(source.activations.length, 1)
  assert.equal(source.activations[0].agentId, 'sender')
  assert.equal(source.activations[0].stage, 'source')
  assert.equal(source.activations[0].region, 'temple')
  assert.ok(source.activations[0].strength > 0)

  assert.ok(sampleCommunication(events, 11).activations.some(({ stage }) => stage === 'source'))
  const crossing = sampleCommunication(events, 12)
  assert.deepEqual(crossing.activations, [])
  assert.equal(crossing.channels.length, 1)
  assert.ok(Math.abs(crossing.channels[0].progress - 0.5) < 1e-10)
  assert.ok(crossing.channels[0].opacity > 0)
  assert.ok(sampleCommunication(events, 13).activations.some(({ stage }) => stage === 'target'))

  const target = sampleCommunication(events, 13.6)
  assert.deepEqual(target.channels, [])
  assert.equal(target.activations.length, 1)
  assert.equal(target.activations[0].agentId, 'receiver')
  assert.equal(target.activations[0].stage, 'target')
  assert.equal(target.activations[0].region, 'cheek')
  assert.ok(target.activations[0].strength > 0)
  assert.deepEqual(sampleCommunication(events, 14), idle)
  assert.deepEqual(sampleCommunication([], 12), idle)
})

test('the handoff windows overlap with a zero-strength boundary for each stage', () => {
  const events = [{ ...forwardEvent, timestamp: 0, duration: 10 }]
  assert.deepEqual(sampleCommunication(events, 2).channels, [])
  assert.equal(sampleCommunication(events, 2.5).channels.length, 1)
  assert.equal(sampleCommunication(events, 2.5).activations[0].stage, 'source')
  assert.deepEqual(sampleCommunication(events, 3).activations, [])
  assert.deepEqual(sampleCommunication(events, 7).activations, [])
  assert.equal(sampleCommunication(events, 7.5).channels.length, 1)
  assert.equal(sampleCommunication(events, 7.5).activations[0].stage, 'target')
  assert.deepEqual(sampleCommunication(events, 8).channels, [])
})

test('overlapping reverse events preserve direction, event identity and configured regions', () => {
  const reverseEvent = {
    ...forwardEvent,
    id: 'reverse',
    sourceAgentId: 'receiver',
    targetAgentId: 'sender',
    sourceRegion: 'brow',
    targetRegion: 'jaw',
  }
  const events = [forwardEvent, reverseEvent]
  const { channels } = sampleCommunication(events, 12)
  assert.deepEqual(channels.map(({ eventId, sourceAgentId, targetAgentId }) => [eventId, sourceAgentId, targetAgentId]), [
    ['forward', 'sender', 'receiver'],
    ['reverse', 'receiver', 'sender'],
  ])
  assert.equal(channels[0].progress, channels[1].progress)
  assert.ok(channels[1].progress > sampleCommunication(events, 11.5).channels[1].progress)
  assert.equal(sampleCommunication(events, 10.4).activations[1].region, 'brow')
  assert.equal(sampleCommunication(events, 13.6).activations[1].region, 'jaw')
})

test('seeking backward or sampling paused time reproduces the exact same frame', () => {
  const events = Object.freeze([forwardEvent])
  const initial = sampleCommunication(events, 11.25)
  assert.equal(initial.channels.length, 1)
  sampleCommunication(events, 20)
  sampleCommunication(events, 10.1)
  assert.deepEqual(sampleCommunication(events, 11.25), initial)
  assert.deepEqual(sampleCommunication(events, 11.25), initial)
})

test('interruption holds in-flight progress and fades smoothly to idle', () => {
  const interrupted = [{ ...forwardEvent, interruptedAt: 11 }]
  const original = sampleCommunication([forwardEvent], 11)
  const atStop = sampleCommunication(interrupted, 11)
  assert.deepEqual(atStop, original)
  assert.deepEqual(sampleCommunication(interrupted, 10.5), sampleCommunication([forwardEvent], 10.5))
  assert.equal(atStop.channels.length, 1)
  assert.equal(atStop.activations.length, 1)
  assert.ok(atStop.channels[0].opacity > 0)
  assert.ok(atStop.activations[0].strength > 0)

  const fading = sampleCommunication(interrupted, 11.15)
  assert.equal(fading.channels[0].progress, atStop.channels[0].progress)
  assert.equal(fading.channels[0].elapsed, atStop.channels[0].elapsed)
  assert.equal(fading.activations[0].progress, atStop.activations[0].progress)
  assert.ok(fading.channels[0].opacity > 0 && fading.channels[0].opacity < atStop.channels[0].opacity)
  assert.ok(fading.activations[0].strength > 0 && fading.activations[0].strength < atStop.activations[0].strength)
  assert.deepEqual(sampleCommunication(interrupted, 11.31), idle)
  assert.deepEqual(sampleCommunication(interrupted, 13.6), idle)
  assert.deepEqual(sampleCommunication([{ ...forwardEvent, interruptedAt: 10 }], 12), idle)
})

test('display settings affect the wave and leave raw token identity outside the visual mapping', () => {
  const channels = sampleCommunication([forwardEvent], 12).channels
  assert.equal(channels.length, 1)
  const base = channels[0]
  const changedTokens = sampleCommunication([{ ...forwardEvent, tokenIds: [7, 3] }], 12).channels[0]
  assert.deepEqual(base, changedTokens)

  const adjusted = sampleCommunication([{
    ...forwardEvent,
    channelNoise: 0.6,
    visual: { amplitude: 0.12, frequency: 2.1, wavelength: 0.9, phase: 0.8, attenuation: 0.4 },
  }], 12).channels[0]
  assert.ok(adjusted.visual.amplitude > base.visual.amplitude)
  assert.equal(adjusted.visual.frequency, 2.1)
  assert.equal(adjusted.visual.wavelength, 0.9)
  assert.equal(adjusted.visual.phase, 0.8)
  assert.equal(adjusted.visual.attenuation, 0.4)
  assert.ok(adjusted.visual.noise > base.visual.noise)

  const quiet = sampleCommunication([{ ...forwardEvent, intensity: 0.2 }], 12).channels[0]
  assert.ok(quiet.opacity < base.opacity)
  assert.ok(quiet.visual.amplitude < base.visual.amplitude)
  assert.deepEqual(sampleCommunication([{ ...forwardEvent, intensity: 0 }], 12), idle)
})

test('invalid timeline values cannot emit or poison another concurrent event', () => {
  const valid = sampleCommunication([forwardEvent], 12)
  assert.equal(valid.channels.length, 1)
  const events = [
    { ...forwardEvent, id: 'bad-timestamp', timestamp: Number.NaN },
    { ...forwardEvent, id: 'bad-duration', duration: 0 },
    { ...forwardEvent, id: 'bad-direction', targetAgentId: 'sender' },
    forwardEvent,
  ]
  assert.deepEqual(sampleCommunication(events, Number.NaN), idle)
  assert.deepEqual(sampleCommunication(events, 12), valid)
  const badOptions = { ...forwardEvent, intensity: Number.NaN, visual: { frequency: Infinity } }
  assert.deepEqual(sampleCommunication([badOptions], 12), valid)
})
