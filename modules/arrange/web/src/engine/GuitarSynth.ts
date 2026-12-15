import { NoteEvent, lowerBoundNotes } from '../types'

/**
 * Pure Web Audio API plucked-guitar synthesizer for auditioning transcribed MIDI notes.
 * Zero external audio files; uses filtered triangle + 2nd/3rd harmonics with natural exponential decay.
 */
export class GuitarSynth {
  private ctx: AudioContext | null = null
  private masterGain: GainNode | null = null
  private compressor: DynamicsCompressorNode | null = null
  private activeNodes: Set<{ stop: () => void }> = new Set()
  private volume = 0.55

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      if (!AC) return null
      const ctx = new AC()
      const comp = ctx.createDynamicsCompressor()
      comp.threshold.value = -14
      comp.knee.value = 18
      comp.ratio.value = 4
      comp.attack.value = 0.004
      comp.release.value = 0.12

      const master = ctx.createGain()
      master.gain.value = this.volume

      master.connect(comp)
      comp.connect(ctx.destination)

      this.ctx = ctx
      this.masterGain = master
      this.compressor = comp
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {})
    }
    return this.ctx
  }

  ensureStarted() {
    this.ensureContext()
  }

  setVolume(v: number) {
    this.volume = Math.max(0, Math.min(1, v))
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02)
    }
  }

  pluck(midi: number, durationSec = 0.5, velocity = 0.72, delaySec = 0) {
    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || !Number.isFinite(midi)) return

    const now = ctx.currentTime + Math.max(0, delaySec)
    const freq = 440 * Math.pow(2, (midi - 69) / 12)
    if (freq < 55 || freq > 4200) return

    const decay = Math.max(0.28, Math.min(durationSec * 1.15, 2.0))
    const vel = Math.max(0.2, Math.min(1, velocity))

    // Lowpass filter that brightens on attack and warms on decay (plucked string behavior)
    const filter = ctx.createBiquadFilter()
    filter.type = 'lowpass'
    filter.Q.value = 1.1
    const startCutoff = Math.min(4600, Math.max(900, freq * 6.5))
    const endCutoff = Math.max(420, Math.min(1800, freq * 1.85))
    filter.frequency.setValueAtTime(startCutoff, now)
    filter.frequency.exponentialRampToValueAtTime(endCutoff, now + Math.min(decay * 0.75, 0.9))

    // Main envelope gain
    const env = ctx.createGain()
    const peak = 0.24 * vel
    env.gain.setValueAtTime(0.0001, now)
    env.gain.linearRampToValueAtTime(peak, now + 0.004)
    env.gain.exponentialRampToValueAtTime(peak * 0.42, now + Math.min(0.11, decay * 0.35))
    env.gain.exponentialRampToValueAtTime(0.0006, now + decay)

    // Fundamental (warm triangle)
    const osc1 = ctx.createOscillator()
    osc1.type = 'triangle'
    osc1.frequency.setValueAtTime(freq, now)
    const g1 = ctx.createGain()
    g1.gain.value = 0.68

    // 2nd harmonic (body)
    const osc2 = ctx.createOscillator()
    osc2.type = 'sine'
    osc2.frequency.setValueAtTime(freq * 2, now)
    const g2 = ctx.createGain()
    g2.gain.setValueAtTime(0.24, now)
    g2.gain.exponentialRampToValueAtTime(0.04, now + Math.min(decay * 0.6, 0.55))

    // 3rd harmonic (pluck transient)
    const osc3 = ctx.createOscillator()
    osc3.type = 'sine'
    osc3.frequency.setValueAtTime(freq * 3, now)
    const g3 = ctx.createGain()
    g3.gain.setValueAtTime(0.08, now)
    g3.gain.exponentialRampToValueAtTime(0.001, now + 0.09)

    osc1.connect(g1)
    osc2.connect(g2)
    osc3.connect(g3)
    g1.connect(filter)
    g2.connect(filter)
    g3.connect(filter)
    filter.connect(env)
    env.connect(this.masterGain)

    const stopAt = now + decay + 0.04
    let stopped = false
    const cleanup = () => {
      if (stopped) return
      stopped = true
      this.activeNodes.delete(handle)
      try {
        osc1.disconnect()
        osc2.disconnect()
        osc3.disconnect()
        g1.disconnect()
        g2.disconnect()
        g3.disconnect()
        filter.disconnect()
        env.disconnect()
      } catch {
        // ignore already disconnected
      }
    }

    const handle = {
      stop: () => {
        if (stopped || !this.ctx) return
        const t = this.ctx.currentTime
        try {
          env.gain.cancelScheduledValues(t)
          env.gain.setValueAtTime(Math.max(0.0001, env.gain.value), t)
          env.gain.exponentialRampToValueAtTime(0.0001, t + 0.03)
          osc1.stop(t + 0.04)
          osc2.stop(t + 0.04)
          osc3.stop(t + 0.04)
        } catch {
          // ignore
        }
        cleanup()
      },
    }

    this.activeNodes.add(handle)
    osc1.onended = cleanup

    osc1.start(now)
    osc2.start(now)
    osc3.start(now)
    osc1.stop(stopAt)
    osc2.stop(stopAt)
    osc3.stop(stopAt)
  }

  /**
   * Called from the 60/120fps rAF loop during playback.
   * Triggers all notes whose onset crossed between prevT and currT.
   */
  triggerWindow(
    notes: NoteEvent[],
    prevT: number,
    currT: number,
    showAllNotes: boolean,
    speed: number
  ) {
    if (currT <= prevT || currT - prevT > 0.25 || notes.length === 0) return
    const startIdx = lowerBoundNotes(notes, prevT)
    let count = 0
    for (let i = startIdx; i < notes.length; i++) {
      const n = notes[i]
      if (n.t >= currT) break
      if (n.t < prevT) continue
      if (!showAllNotes && n.role === 'rhythm') continue
      if (count >= 6) break
      const conf = n.confidence != null ? n.confidence : 0.8
      const vel = 0.45 + 0.45 * Math.max(0, Math.min(1, conf))
      const dur = (n.dur || 0.35) / Math.max(0.5, speed)
      this.pluck(n.pitch, dur, vel, count * 0.004)
      count++
    }
  }

  stopAll() {
    for (const h of Array.from(this.activeNodes)) {
      h.stop()
    }
    this.activeNodes.clear()
  }

  dispose() {
    this.stopAll()
    if (this.ctx) {
      this.ctx.close().catch(() => {})
      this.ctx = null
      this.masterGain = null
      this.compressor = null
    }
  }
}
