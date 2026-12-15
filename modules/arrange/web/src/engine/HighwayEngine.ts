import {
  NoteEvent,
  BarInfo,
  SectionInfo,
  ChordSpan,
  LoopRange,
  STRING_COLORS,
  STRING_NAMES,
  SECTION_COLORS,
  lowerBoundNotes,
} from '../types'
import { SheetTheme } from './FretboardEngine'

export interface HighwayOptions {
  showAllNotes: boolean
  mirrorStrings: boolean
  pixelsPerSecond: number
  theme: SheetTheme
}

export interface HighwayHitResult {
  note: NoteEvent
  x: number
  y: number
}

const CREAM_STRING_COLORS = [
  '#0284C7',
  '#059669',
  '#D97706',
  '#EA580C',
  '#DB2777',
  '#7C3AED',
] as const

const CREAM_SECTION_COLORS = [
  '#0284C7',
  '#059669',
  '#7C3AED',
  '#D97706',
  '#DB2777',
  '#EA580C',
] as const

/**
 * Soundslice / Songsterr-inspired horizontal 6-string scrolling Tab Highway.
 * Supports both Warm Cream Sheet and Dark Studio themes.
 */
export class HighwayEngine {
  private canvas: HTMLCanvasElement
  private ctx: CanvasRenderingContext2D
  private width = 0
  private height = 0
  private dpr = 1

  private notes: NoteEvent[] = []
  private bars: BarInfo[] = []
  private sections: SectionInfo[] = []
  private chords: ChordSpan[] = []
  private loop: LoopRange | null = null
  private opts: HighwayOptions = {
    showAllNotes: true,
    mirrorStrings: false,
    pixelsPerSecond: 165,
    theme: 'cream',
  }

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    const ctx = canvas.getContext('2d', { alpha: false })
    if (!ctx) throw new Error('2D context unavailable')
    this.ctx = ctx
  }

  setData(notes: NoteEvent[], bars: BarInfo[], sections: SectionInfo[], chords: ChordSpan[]) {
    this.notes = notes
    this.bars = bars
    this.sections = sections
    this.chords = chords
  }

  setOptions(opts: Partial<HighwayOptions>) {
    this.opts = { ...this.opts, ...opts }
  }

  setLoop(loop: LoopRange | null) {
    this.loop = loop
  }

  resize(width: number, height: number) {
    if (width <= 0 || height <= 0) return
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.width = width
    this.height = height
    this.canvas.width = Math.round(width * this.dpr)
    this.canvas.height = Math.round(height * this.dpr)
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
  }

  getPlayheadX(): number {
    return Math.round(Math.min(Math.max(this.width * 0.2, 110), 210))
  }

  private getLayout() {
    const secY = 8
    const secH = 20
    const chordY = secY + secH + 8
    const chordH = 28
    const tabTop = chordY + chordH + 20
    const tabBot = this.height - 22
    const strGap = (tabBot - tabTop) / 5
    const strY = (s: number) => tabTop + (this.opts.mirrorStrings ? 6 - s : s - 1) * strGap
    return { secY, secH, chordY, chordH, tabTop, tabBot, strGap, strY }
  }

  timeFromClientX(clientX: number, currentTime: number): number {
    const rect = this.canvas.getBoundingClientRect()
    const x = clientX - rect.left
    const playheadX = this.getPlayheadX()
    return Math.max(0, currentTime + (x - playheadX) / this.opts.pixelsPerSecond)
  }

  hitTestNote(clientX: number, clientY: number, t: number): HighwayHitResult | null {
    if (this.width <= 0 || this.height <= 0 || this.notes.length === 0) return null
    const rect = this.canvas.getBoundingClientRect()
    const mx = clientX - rect.left
    const my = clientY - rect.top
    if (mx < 36 || mx > this.width || my < 0 || my > this.height) return null

    const { strY } = this.getLayout()
    const pps = this.opts.pixelsPerSecond
    const playheadX = this.getPlayheadX()
    const xOf = (sec: number) => playheadX + (sec - t) * pps
    const tMin = t - playheadX / pps - 1.2
    const tMax = t + (this.width - playheadX) / pps + 1.2
    const startIdx = lowerBoundNotes(this.notes, tMin - 1.0)

    let best: HighwayHitResult | null = null
    let bestDist = Infinity
    for (let i = startIdx; i < this.notes.length; i++) {
      const n = this.notes[i]
      if (n.t > tMax) break
      if (!this.opts.showAllNotes && n.role === 'rhythm') continue
      if (n.string == null || n.fret == null || n.string < 1 || n.string > 6) continue

      const x = xOf(n.t)
      const yy = strY(n.string)
      const txt = String(n.fret)
      const pillW = Math.max(24, txt.length * 8 + 12)
      const pillH = 24
      if (
        mx >= x - pillW * 0.5 - 4 &&
        mx <= x + pillW * 0.5 + 4 &&
        my >= yy - pillH * 0.5 - 4 &&
        my <= yy + pillH * 0.5 + 4
      ) {
        const d = Math.hypot(mx - x, my - yy)
        if (d < bestDist) {
          bestDist = d
          best = { note: n, x, y: yy }
        }
      }
    }
    return best
  }

  private roundRect(x: number, y: number, w: number, h: number, r: number) {
    const g = this.ctx
    g.beginPath()
    if (g.roundRect) g.roundRect(x, y, w, h, r)
    else g.rect(x, y, w, h)
  }

  draw(t: number) {
    if (this.width <= 0 || this.height <= 0) return
    const g = this.ctx
    const W = this.width
    const H = this.height
    const isCream = this.opts.theme === 'cream'
    const strColors = isCream ? CREAM_STRING_COLORS : STRING_COLORS
    const secColors = isCream ? CREAM_SECTION_COLORS : SECTION_COLORS
    const pps = this.opts.pixelsPerSecond
    const playheadX = this.getPlayheadX()
    const xOf = (sec: number) => playheadX + (sec - t) * pps
    const tMin = t - playheadX / pps - 1.2
    const tMax = t + (W - playheadX) / pps + 1.2

    const { secY, secH, chordY, chordH, tabTop, tabBot, strY } = this.getLayout()

    // Background
    g.fillStyle = isCream ? '#F6F1E7' : '#0C1018'
    g.fillRect(0, 0, W, H)

    // Subtle past-playhead shading
    g.fillStyle = isCream ? 'rgba(92, 74, 52, 0.055)' : 'rgba(0, 0, 0, 0.22)'
    g.fillRect(0, 0, playheadX, H)

    // Loop region
    if (this.loop && this.loop.b > this.loop.a) {
      const xa = xOf(this.loop.a)
      const xb = xOf(this.loop.b)
      if (xb > 0 && xa < W) {
        g.fillStyle = this.loop.enabled
          ? isCream
            ? 'rgba(217, 119, 6, 0.1)'
            : 'rgba(251, 191, 36, 0.08)'
          : 'rgba(148, 163, 184, 0.06)'
        g.fillRect(Math.max(0, xa), 0, Math.min(W, xb) - Math.max(0, xa), H)
        g.strokeStyle = this.loop.enabled ? (isCream ? '#D97706' : '#FBBF24') : 'rgba(148, 163, 184, 0.4)'
        g.lineWidth = 1.5
        if (!this.loop.enabled) g.setLineDash([4, 4])
        g.beginPath()
        g.moveTo(xa, 0)
        g.lineTo(xa, H)
        g.moveTo(xb, 0)
        g.lineTo(xb, H)
        g.stroke()
        g.setLineDash([])
      }
    }

    // Section ribbons
    g.font = '600 10.5px "Inter", sans-serif'
    g.textBaseline = 'middle'
    g.textAlign = 'left'
    for (let i = 0; i < this.sections.length; i++) {
      const sec = this.sections[i]
      if (sec.t_end < tMin || sec.t > tMax) continue
      const x0 = Math.max(xOf(sec.t), 4)
      const x1 = Math.min(xOf(sec.t_end), W - 4)
      if (x1 - x0 < 8) continue
      const color = secColors[i % secColors.length]
      g.save()
      g.globalAlpha = isCream ? 0.14 : 0.16
      g.fillStyle = color
      this.roundRect(x0 + 1, secY, x1 - x0 - 2, secH, 5)
      g.fill()
      g.globalAlpha = 0.95
      g.fillStyle = color
      const label = sec.label + (sec.repeats && sec.repeats > 1 ? ` · ${sec.occurrence}/${sec.repeats}` : '')
      if (x1 - x0 > g.measureText(label).width + 14) {
        g.fillText(label, Math.max(x0 + 8, 44), secY + secH * 0.5 + 0.5)
      }
      g.restore()
    }

    // Bar lines & bar numbers
    g.font = '600 10px "JetBrains Mono", ui-monospace, monospace'
    g.textBaseline = 'alphabetic'
    g.textAlign = 'left'
    for (let i = 0; i < this.bars.length; i++) {
      const b = this.bars[i]
      if (b.t_end < tMin) continue
      if (b.t > tMax) break
      const x = Math.round(xOf(b.t)) + 0.5
      if (x >= 36 && x <= W) {
        g.strokeStyle = isCream ? 'rgba(82, 68, 52, 0.18)' : 'rgba(148, 163, 184, 0.16)'
        g.lineWidth = 1
        g.beginPath()
        g.moveTo(x, chordY)
        g.lineTo(x, tabBot + 8)
        g.stroke()
        g.fillStyle = isCream ? 'rgba(82, 68, 52, 0.5)' : 'rgba(148, 163, 184, 0.45)'
        g.fillText(String(i + 1), x + 4, tabTop - 8)
      }
    }

    // Chord pills
    g.textBaseline = 'middle'
    g.textAlign = 'left'
    for (let i = 0; i < this.chords.length; i++) {
      const ch = this.chords[i]
      if (ch.t_end < tMin) continue
      if (ch.t > tMax) break
      if (!ch.name || ch.name === 'N.C.') continue
      const x0 = xOf(ch.t) + 2
      const x1 = xOf(ch.t_end) - 2
      const w = Math.max(4, x1 - x0)
      const isNow = ch.t <= t && t < ch.t_end
      const past = ch.t_end <= t

      g.save()
      g.globalAlpha = past ? 0.38 : 1
      g.fillStyle = isCream
        ? isNow
          ? 'rgba(180, 83, 9, 0.14)'
          : 'rgba(82, 68, 52, 0.06)'
        : isNow
          ? 'rgba(56, 189, 248, 0.16)'
          : 'rgba(255, 255, 255, 0.04)'
      this.roundRect(x0, chordY, w, chordH, 7)
      g.fill()
      if (isNow) {
        g.strokeStyle = isCream ? 'rgba(180, 83, 9, 0.55)' : 'rgba(56, 189, 248, 0.65)'
        g.lineWidth = 1.25
        g.stroke()
      }
      g.font = '700 13px "Inter", sans-serif'
      const tw = g.measureText(ch.name).width
      if (w > tw + 12) {
        const lx = isNow ? Math.min(Math.max(x0 + 8, playheadX + 8), x1 - tw - 8) : x0 + 8
        g.fillStyle = isCream ? (isNow ? '#292018' : '#574A3D') : isNow ? '#F8FAFC' : 'rgba(226, 232, 240, 0.72)'
        g.fillText(ch.name, lx, chordY + chordH * 0.5 + 0.5)
      }
      g.restore()
    }

    // 6 horizontal tab staff lines
    for (let s = 1; s <= 6; s++) {
      const yy = Math.round(strY(s)) + 0.5
      g.strokeStyle = isCream ? 'rgba(72, 58, 44, 0.28)' : strColors[s - 1]
      g.globalAlpha = isCream ? 1 : 0.24
      g.lineWidth = 1 + (s - 1) * 0.2
      g.beginPath()
      g.moveTo(34, yy)
      g.lineTo(W, yy)
      g.stroke()
    }
    g.globalAlpha = 1

    // Notes with sustain tails
    const startIdx = lowerBoundNotes(this.notes, tMin - 1.0)
    g.font = '700 11.5px "JetBrains Mono", ui-monospace, monospace'
    g.textAlign = 'center'
    g.textBaseline = 'middle'

    for (let i = startIdx; i < this.notes.length; i++) {
      const n = this.notes[i]
      if (n.t > tMax) break
      if (!this.opts.showAllNotes && n.role === 'rhythm') continue
      if (n.string == null || n.fret == null || n.string < 1 || n.string > 6) continue

      const x = xOf(n.t)
      const dur = Math.max(0.06, Math.min(n.dur || 0.22, 2.5))
      const tailW = Math.max(0, dur * pps)
      if (x + tailW < 30 || x > W + 30) continue

      const yy = strY(n.string)
      const color = strColors[n.string - 1]
      const isNow = t >= n.t - 0.03 && t <= n.t + Math.max(0.16, dur)
      const past = n.t + Math.max(0.16, dur) < t
      const lowConf = n.confidence != null && n.confidence < 0.4

      g.save()
      // Sustain tail bar
      if (tailW > 14) {
        g.fillStyle = past ? (isCream ? '#94A3B8' : color) : color
        g.globalAlpha = (past ? 0.16 : 0.26) * (lowConf ? 0.6 : 1)
        this.roundRect(x, yy - 4.5, tailW, 9, 4.5)
        g.fill()
      }

      // Note pill (gray when past, vibrant color when active/upcoming!)
      const txt = String(n.fret)
      const pillW = Math.max(24, txt.length * 8 + 12)
      const pillH = isNow ? 24 : 20

      if (isNow) {
        g.fillStyle = color
        g.globalAlpha = 0.24
        this.roundRect(x - pillW * 0.5 - 4, yy - pillH * 0.5 - 4, pillW + 8, pillH + 8, 9)
        g.fill()
      }

      g.globalAlpha = past ? 0.55 : lowConf ? 0.78 : 1
      this.roundRect(x - pillW * 0.5, yy - pillH * 0.5, pillW, pillH, 6)
      if (past) {
        g.fillStyle = isCream ? '#8C8275' : '#475569'
        g.fill()
        g.fillStyle = '#FFFFFF'
      } else if (lowConf) {
        g.fillStyle = isCream ? '#F6F1E7' : '#0C1018'
        g.fill()
        g.strokeStyle = color
        g.lineWidth = 1.5
        g.setLineDash([3, 2])
        g.stroke()
        g.setLineDash([])
        g.fillStyle = color
      } else {
        g.fillStyle = color
        g.fill()
        if (isNow) {
          g.strokeStyle = isCream ? '#1C1917' : '#FFFFFF'
          g.lineWidth = 1.8
          g.stroke()
        }
        g.fillStyle = isCream ? '#FFFFFF' : '#090B10'
      }
      g.fillText(txt, x, yy + 0.5)
      g.restore()
    }

    // Soft left-edge gradient fade right next to the string label strip so scrolled-past notes fade smoothly
    const bgHex = isCream ? '#F6F1E7' : '#0C1018'
    const bgZero = isCream ? 'rgba(246, 241, 231, 0)' : 'rgba(12, 16, 24, 0)'
    const fadeW = 46
    const leftFade = g.createLinearGradient(36, 0, 36 + fadeW, 0)
    leftFade.addColorStop(0, bgHex)
    leftFade.addColorStop(0.35, isCream ? 'rgba(246, 241, 231, 0.78)' : 'rgba(12, 16, 24, 0.78)')
    leftFade.addColorStop(1, bgZero)
    g.fillStyle = leftFade
    g.fillRect(36, 0, fadeW, H)

    // Left string label rail
    g.fillStyle = bgHex
    g.fillRect(0, 0, 36, H)
    g.strokeStyle = isCream ? 'rgba(82, 68, 52, 0.14)' : 'rgba(255, 255, 255, 0.06)'
    g.lineWidth = 1
    g.beginPath()
    g.moveTo(36.5, tabTop - 16)
    g.lineTo(36.5, tabBot + 16)
    g.stroke()
    g.font = '700 11.5px "JetBrains Mono", ui-monospace, monospace'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    for (let s = 1; s <= 6; s++) {
      g.fillStyle = strColors[s - 1]
      g.fillText(STRING_NAMES[s - 1], 18, strY(s) + 0.5)
    }

    // Playhead line
    const phColor = isCream ? '#B45309' : '#38BDF8'
    const beam = g.createLinearGradient(playheadX - 24, 0, playheadX + 6, 0)
    beam.addColorStop(0, isCream ? 'rgba(180, 83, 9, 0)' : 'rgba(56, 189, 248, 0)')
    beam.addColorStop(0.82, isCream ? 'rgba(180, 83, 9, 0.12)' : 'rgba(56, 189, 248, 0.14)')
    beam.addColorStop(1, isCream ? 'rgba(180, 83, 9, 0)' : 'rgba(56, 189, 248, 0)')
    g.fillStyle = beam
    g.fillRect(playheadX - 24, secY, 30, H - secY - 8)

    g.strokeStyle = phColor
    g.lineWidth = 2
    g.beginPath()
    g.moveTo(playheadX + 0.5, secY)
    g.lineTo(playheadX + 0.5, tabBot + 12)
    g.stroke()

    g.fillStyle = phColor
    g.beginPath()
    g.moveTo(playheadX + 0.5, secY + 7)
    g.lineTo(playheadX - 5, secY)
    g.lineTo(playheadX + 6, secY)
    g.closePath()
    g.fill()
  }
}
