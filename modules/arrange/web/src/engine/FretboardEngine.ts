import {
  NoteEvent,
  BarInfo,
  STRING_COLORS,
  STRING_NAMES,
  lowerBoundNotes,
  midiToName,
} from '../types'

export type GuitarStyle = 'lespaul' | 'acoustic'
export type SheetTheme = 'cream' | 'dark'

export interface FretboardOptions {
  showAllNotes: boolean
  showUpcoming: boolean
  mirrorStrings: boolean
  showNoteNames: boolean
  showChordShape: boolean
  guitarStyle: GuitarStyle
  theme: SheetTheme
}

export interface ActiveNoteSummary {
  string: number
  fret: number
  pitch: number
}

const SINGLE_INLAYS = new Set([3, 5, 7, 9, 15, 17, 19])
const LP_TRAPEZOIDS = new Set([3, 5, 7, 9, 12, 15, 17, 19])

// Deeper, higher-contrast string colors tuned for warm cream paper + dark fretboards
const CREAM_STRING_COLORS = [
  '#0284C7', // 1: e - Cobalt Sky
  '#059669', // 2: B - Emerald
  '#D97706', // 3: G - Rich Amber
  '#EA580C', // 4: D - Burnt Orange
  '#DB2777', // 5: A - Magenta Rose
  '#7C3AED', // 6: E - Deep Violet
] as const

/**
 * Full-Guitar 60/120fps Canvas engine.
 * Renders a realistic horizontal guitar (Headstock -> Fretboard -> Body + Pickups/Soundhole + Bridge)
 * modeled after Matheus's Wine Red Single-Cut ("Les Paul" style) and Matte Black Cutaway Acoustic,
 * with generic "TutorTab" branding, on a warm cream sheet or dark studio canvas.
 */
export class FretboardEngine {
  private canvas: HTMLCanvasElement
  private ctx: CanvasRenderingContext2D
  private bgCanvas: HTMLCanvasElement
  private bgCtx: CanvasRenderingContext2D

  private width = 0
  private height = 0
  private dpr = 1
  private nFrets = 17
  private fretX: number[] = []
  private nutX = 110
  private neckEndX = 760
  private bridgeX = 960
  private neckTop = 44
  private neckBot = 176
  private strTop = 54
  private strBot = 166

  private smoothHandFret = 3
  private handVisible = 0

  private sprites: Record<string, HTMLImageElement> = {}
  private lastDrawT = 0

  private notes: NoteEvent[] = []
  private bars: BarInfo[] = []
  private opts: FretboardOptions = {
    showAllNotes: true,
    showUpcoming: true,
    mirrorStrings: false,
    showNoteNames: true,
    showChordShape: true,
    guitarStyle: 'lespaul',
    theme: 'cream',
  }

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    const ctx = canvas.getContext('2d', { alpha: false })
    if (!ctx) throw new Error('2D context unavailable')
    this.ctx = ctx
    this.bgCanvas = document.createElement('canvas')
    const bgCtx = this.bgCanvas.getContext('2d', { alpha: false })
    if (!bgCtx) throw new Error('Offscreen 2D context unavailable')
    this.bgCtx = bgCtx
    this.loadSprites()
  }

  private loadSprites() {
    const names = ['lespaul_head', 'lespaul_body', 'acoustic_head', 'acoustic_body']
    for (const name of names) {
      const img = new Image()
      img.onload = () => {
        this.rebuildBackground()
        this.draw(this.lastDrawT)
      }
      img.src = `./guitars/${name}.png`
      this.sprites[name] = img
    }
  }

  setData(notes: NoteEvent[], bars: BarInfo[]) {
    this.notes = notes
    this.bars = bars
    let maxF = 17
    for (let i = 0; i < notes.length; i++) {
      const f = notes[i].fret
      if (f != null && f > maxF) maxF = Math.min(21, f + 1)
    }
    if (maxF !== this.nFrets) {
      this.nFrets = maxF
      this.rebuildBackground()
    }
  }

  setOptions(opts: FretboardOptions) {
    const needsBg =
      opts.mirrorStrings !== this.opts.mirrorStrings ||
      opts.guitarStyle !== this.opts.guitarStyle ||
      opts.theme !== this.opts.theme
    this.opts = { ...opts }
    if (needsBg) this.rebuildBackground()
  }

  resize(width: number, height: number) {
    if (width <= 0 || height <= 0) return
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.width = width
    this.height = height
    this.canvas.width = Math.round(width * this.dpr)
    this.canvas.height = Math.round(height * this.dpr)
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)

    this.bgCanvas.width = this.canvas.width
    this.bgCanvas.height = this.canvas.height
    this.bgCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    this.rebuildBackground()
  }

  private palette() {
    return this.opts.theme === 'cream' ? CREAM_STRING_COLORS : STRING_COLORS
  }

  private computeGeometry() {
    const W = this.width
    const H = this.height
    const midY = H * 0.52

    // Neck height proportioned nicely inside the full guitar body
    const neckH = Math.max(92, Math.min(132, H * 0.44))
    this.neckTop = midY - neckH * 0.5
    this.neckBot = midY + neckH * 0.5
    this.strTop = this.neckTop + 11
    this.strBot = this.neckBot - 11

    // Horizontal zones: [0..13%] headstock | [13%..68%] fretboard | [68%..100%] guitar body
    this.nutX = Math.max(96, Math.min(156, W * 0.13))
    this.neckEndX = Math.max(this.nutX + 260, W * 0.68)
    this.bridgeX = Math.min(W - 56, this.neckEndX + (W - this.neckEndX) * 0.64)

    const neckW = this.neckEndX - this.nutX
    const n = this.nFrets
    const raw: number[] = [0]
    for (let f = 1; f <= n; f++) {
      const logPos = 1 - Math.pow(2, -f / 15)
      const linPos = f / n
      raw.push(logPos * 0.52 + linPos * 0.48)
    }
    const maxRaw = raw[n] || 1
    this.fretX = raw.map((v) => this.nutX + (v / maxRaw) * neckW)
  }

  private fretCenterX(f: number): number {
    if (f <= 0) return this.nutX - 18
    const idx = Math.min(f, this.nFrets)
    return (this.fretX[idx - 1] + this.fretX[idx]) * 0.5
  }

  private strY(s: number): number {
    const gap = (this.strBot - this.strTop) / 5
    const idx = this.opts.mirrorStrings ? 6 - s : s - 1
    return this.strTop + idx * gap
  }

  private rebuildBackground() {
    if (this.width <= 0 || this.height <= 0) return
    this.computeGeometry()
    const g = this.bgCtx
    const W = this.width
    const H = this.height
    const isCream = this.opts.theme === 'cream'

    // 1. Warm Cream Sheet or Dark Studio background
    if (isCream) {
      const bgGrad = g.createLinearGradient(0, 0, 0, H)
      bgGrad.addColorStop(0, '#F8F4EB')
      bgGrad.addColorStop(0.5, '#F4EEE2')
      bgGrad.addColorStop(1, '#EFE7D8')
      g.fillStyle = bgGrad
      g.fillRect(0, 0, W, H)

      // Ultra-subtle warm paper grain lines
      g.fillStyle = 'rgba(120, 100, 74, 0.025)'
      for (let y = 0; y < H; y += 6) {
        g.fillRect(0, y, W, 1)
      }
    } else {
      g.fillStyle = '#0C1018'
      g.fillRect(0, 0, W, H)
    }

    // 2. Guitar Body & Headstock (photorealistic sprites when loaded, vector fallback otherwise)
    if (this.opts.guitarStyle === 'lespaul') {
      if (!this.drawSpriteBody(g, 'lespaul', 0.501, 0.221, 0.589)) this.drawLesPaulBody(g)
      if (!this.drawSpriteHeadstock(g, 'lespaul', 0.497, 0.405)) this.drawLesPaulHeadstock(g)
    } else {
      if (!this.drawSpriteBody(g, 'acoustic', 0.501, 0.225, 0.600)) this.drawAcousticBody(g)
      if (!this.drawSpriteHeadstock(g, 'acoustic', 0.456, 0.422)) this.drawAcousticHeadstock(g)
    }

    // 3. Fretboard Neck (center)
    this.drawFretboardNeck(g)

    // 4. Top fret numbers rail
    g.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    const numY = Math.max(14, this.neckTop - 14)
    g.fillStyle = isCream ? 'rgba(68, 58, 48, 0.65)' : 'rgba(148, 163, 184, 0.55)'
    g.fillText('0', this.nutX, numY)
    for (let f = 1; f <= this.nFrets; f++) {
      const isMarker = f === 3 || f === 5 || f === 7 || f === 9 || f === 12 || f === 15 || f === 17
      g.fillStyle = isCream
        ? isMarker
          ? '#2C241E'
          : 'rgba(92, 79, 66, 0.45)'
        : isMarker
          ? 'rgba(226, 232, 240, 0.88)'
          : 'rgba(148, 163, 184, 0.38)'
      g.fillText(String(f), this.fretCenterX(f), numY)
    }
  }

  private drawSpriteBody(
    g: CanvasRenderingContext2D,
    style: 'lespaul' | 'acoustic',
    midYRatio: number,
    neckEndRatio: number,
    bridgeRatio: number
  ): boolean {
    const img = this.sprites[`${style}_body`]
    if (!img || !img.complete || img.naturalWidth === 0) return false
    const W = this.width
    const H = this.height
    const midY = (this.neckTop + this.neckBot) * 0.5
    const aspect = img.naturalWidth / img.naturalHeight
    // Fit cleanly inside canvas height and right-side zone without clipping
    const maxH = H - 10
    const maxW = (W - this.neckEndX - 10) / (1 - neckEndRatio)
    const bodyH = Math.min(maxH, maxW / aspect)
    const bodyW = bodyH * aspect
    const bodyLeft = this.neckEndX - bodyW * neckEndRatio
    const bodyTop = midY - bodyH * midYRatio
    // Align mathematical bridgeX directly to the real saddle on the guitar sprite!
    this.bridgeX = bodyLeft + bodyW * bridgeRatio

    g.save()
    g.shadowColor = this.opts.theme === 'cream' ? 'rgba(28, 18, 12, 0.24)' : 'rgba(0, 0, 0, 0.55)'
    g.shadowBlur = 16
    g.shadowOffsetX = 2
    g.shadowOffsetY = 6
    g.drawImage(img, bodyLeft, bodyTop, bodyW, bodyH)
    g.restore()
    return true
  }

  private drawSpriteHeadstock(
    g: CanvasRenderingContext2D,
    style: 'lespaul' | 'acoustic',
    midYRatio: number,
    neckHRatio: number
  ): boolean {
    const img = this.sprites[`${style}_head`]
    if (!img || !img.complete || img.naturalWidth === 0) return false
    const midY = (this.neckTop + this.neckBot) * 0.5
    const neckH = this.neckBot - this.neckTop
    const aspect = img.naturalWidth / img.naturalHeight
    const maxW = Math.max(60, this.nutX - 8)
    const targetH = neckH / neckHRatio
    const headH = Math.min(this.height - 16, targetH, maxW / aspect)
    const headW = headH * aspect
    const headLeft = this.nutX - headW + 2
    const headTop = midY - headH * midYRatio

    g.save()
    g.shadowColor = this.opts.theme === 'cream' ? 'rgba(28, 18, 12, 0.20)' : 'rgba(0, 0, 0, 0.5)'
    g.shadowBlur = 10
    g.shadowOffsetY = 4
    g.drawImage(img, headLeft, headTop, headW, headH)
    g.restore()

    // Subtle generic "TutorTab" headstock script
    g.save()
    g.fillStyle = style === 'lespaul' ? 'rgba(238, 212, 152, 0.88)' : 'rgba(238, 234, 226, 0.82)'
    g.font = 'italic 600 9.5px Georgia, serif'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText('TutorTab', headLeft + headW * 0.44, midY + (style === 'acoustic' ? 5 : -1))
    g.restore()
    return true
  }

  private drawLesPaulHeadstock(g: CanvasRenderingContext2D) {
    const midY = (this.neckTop + this.neckBot) * 0.5
    const hsRight = this.nutX - 2
    const hsLeft = Math.max(12, this.nutX - 96)
    const hsW = hsRight - hsLeft
    const halfH = (this.neckBot - this.neckTop) * 0.58

    // Soft contact shadow on cream paper
    g.save()
    g.fillStyle = 'rgba(28, 20, 14, 0.16)'
    g.beginPath()
    g.moveTo(hsRight, this.neckTop + 3)
    g.lineTo(hsLeft + 8, midY - halfH + 4)
    g.quadraticCurveTo(hsLeft - 4, midY + 4, hsLeft + 8, midY + halfH + 4)
    g.lineTo(hsRight, this.neckBot + 3)
    g.closePath()
    g.fill()

    // 3+3 Chrome Tuning Pegs (3 top, 3 bottom)
    for (let i = 0; i < 3; i++) {
      const tx = hsLeft + 18 + i * ((hsW - 32) / 2.2)
      const topY = midY - halfH - 9
      const botY = midY + halfH + 9
      // Peg stems
      g.strokeStyle = '#94A3B8'
      g.lineWidth = 3
      g.beginPath()
      g.moveTo(tx, midY - halfH + 4)
      g.lineTo(tx, topY)
      g.moveTo(tx, midY + halfH - 4)
      g.lineTo(tx, botY)
      g.stroke()
      // Chrome kidney buttons
      g.fillStyle = '#CBD5E1'
      g.strokeStyle = '#475569'
      g.lineWidth = 1
      g.beginPath()
      g.ellipse(tx, topY - 2, 7.5, 4.5, 0, 0, Math.PI * 2)
      g.fill()
      g.stroke()
      g.beginPath()
      g.ellipse(tx, botY + 2, 7.5, 4.5, 0, 0, Math.PI * 2)
      g.fill()
      g.stroke()
    }

    // Gloss Black 3+3 Open-Book Headstock
    const hsGrad = g.createLinearGradient(hsLeft, midY - halfH, hsRight, midY + halfH)
    hsGrad.addColorStop(0, '#1D1F24')
    hsGrad.addColorStop(0.5, '#111317')
    hsGrad.addColorStop(1, '#090A0C')
    g.fillStyle = hsGrad
    g.beginPath()
    g.moveTo(hsRight, this.neckTop + 2)
    g.lineTo(hsLeft + 10, midY - halfH)
    g.quadraticCurveTo(hsLeft + 2, midY - halfH * 0.4, hsLeft + 6, midY)
    g.quadraticCurveTo(hsLeft + 2, midY + halfH * 0.4, hsLeft + 10, midY + halfH)
    g.lineTo(hsRight, this.neckBot - 2)
    g.closePath()
    g.fill()
    g.strokeStyle = 'rgba(255,255,255,0.12)'
    g.lineWidth = 1
    g.stroke()

    // Tuning posts on face
    for (let i = 0; i < 3; i++) {
      const tx = hsLeft + 18 + i * ((hsW - 32) / 2.2)
      g.fillStyle = '#94A3B8'
      g.beginPath()
      g.arc(tx, midY - halfH * 0.62, 3.2, 0, Math.PI * 2)
      g.arc(tx, midY + halfH * 0.62, 3.2, 0, Math.PI * 2)
      g.fill()
    }

    // Generic gold brand script ("TutorTab")
    g.fillStyle = 'rgba(234, 206, 148, 0.85)'
    g.font = 'italic 600 10px Georgia, serif'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText('TutorTab', hsLeft + hsW * 0.44, midY - 1)
    g.fillStyle = 'rgba(226, 232, 240, 0.45)'
    g.font = '600 7px "Inter", sans-serif'
    g.fillText('CLASSIC', hsLeft + hsW * 0.44, midY + 9)
    g.restore()
  }

  private drawAcousticHeadstock(g: CanvasRenderingContext2D) {
    const midY = (this.neckTop + this.neckBot) * 0.5
    const hsRight = this.nutX - 2
    const hsLeft = Math.max(10, this.nutX - 98)
    const hsW = hsRight - hsLeft
    const halfH = (this.neckBot - this.neckTop) * 0.5

    g.save()
    // 6-in-line Chrome Tuners along the top edge (matching Matheus's matte black cutaway acoustic!)
    for (let i = 0; i < 6; i++) {
      const tx = hsLeft + 14 + i * ((hsW - 22) / 5.2)
      const topY = midY - halfH - 9
      g.strokeStyle = '#94A3B8'
      g.lineWidth = 2.4
      g.beginPath()
      g.moveTo(tx, midY - halfH + 3)
      g.lineTo(tx, topY)
      g.stroke()
      g.fillStyle = '#CBD5E1'
      g.strokeStyle = '#475569'
      g.lineWidth = 1
      g.beginPath()
      g.ellipse(tx, topY - 2, 5.2, 3.6, 0, 0, Math.PI * 2)
      g.fill()
      g.stroke()
    }

    // Swept 6-in-line Black Headstock silhouette
    const hsGrad = g.createLinearGradient(hsLeft, midY - halfH, hsRight, midY + halfH)
    hsGrad.addColorStop(0, '#1C1E22')
    hsGrad.addColorStop(1, '#0C0D10')
    g.fillStyle = hsGrad
    g.beginPath()
    g.moveTo(hsRight, this.neckTop + 2)
    g.lineTo(hsLeft + 18, midY - halfH - 2)
    g.quadraticCurveTo(hsLeft - 2, midY - halfH * 0.5, hsLeft + 2, midY + halfH * 0.45)
    g.quadraticCurveTo(hsLeft + 8, midY + halfH * 0.95, hsLeft + 34, midY + halfH * 0.72)
    g.quadraticCurveTo(hsRight - 22, this.neckBot + 2, hsRight, this.neckBot - 2)
    g.closePath()
    g.fill()
    g.strokeStyle = 'rgba(255,255,255,0.1)'
    g.lineWidth = 1
    g.stroke()

    // 6 inline tuner posts
    for (let i = 0; i < 6; i++) {
      const tx = hsLeft + 14 + i * ((hsW - 22) / 5.2)
      g.fillStyle = '#94A3B8'
      g.beginPath()
      g.arc(tx, midY - halfH * 0.52, 2.6, 0, Math.PI * 2)
      g.fill()
    }

    // Generic silver/cream script ("TutorTab")
    g.fillStyle = 'rgba(241, 235, 224, 0.8)'
    g.font = 'italic 600 9.5px Georgia, serif'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText('TutorTab', hsLeft + hsW * 0.48, midY + 8)
    g.restore()
  }

  private drawLesPaulBody(g: CanvasRenderingContext2D) {
    const W = this.width
    const H = this.height
    const midY = (this.neckTop + this.neckBot) * 0.5
    const bodyLeft = this.neckEndX - 18
    const bodyRight = W - 18
    const bw = Math.max(200, bodyRight - bodyLeft)
    const bodyH = Math.min(H - 16, (this.neckBot - this.neckTop) * 2.55)
    const halfH = bodyH * 0.5

    // Helper for proportional Les Paul single-cutaway path
    const traceLesPaul = (dx = 0, dy = 0) => {
      const L = bodyLeft + dx
      const M = midY + dy
      g.beginPath()
      // Start at upper neck joint
      g.moveTo(L + bw * 0.05, this.neckTop - 2 + dy)
      // Upper bout shoulder -> waist -> upper lower-bout curve
      g.bezierCurveTo(L + bw * 0.04, M - halfH * 0.88, L + bw * 0.22, M - halfH * 0.94, L + bw * 0.36, M - halfH * 0.76)
      // Classic Les Paul waist dip
      g.bezierCurveTo(L + bw * 0.44, M - halfH * 0.65, L + bw * 0.50, M - halfH * 0.68, L + bw * 0.58, M - halfH * 0.84)
      // Wide lower bout (top) to tail
      g.bezierCurveTo(L + bw * 0.72, M - halfH * 1.05, L + bw * 0.98, M - halfH * 0.92, L + bw * 1.00, M - halfH * 0.24)
      // Tail curve
      g.bezierCurveTo(L + bw * 1.01, M, L + bw * 1.01, M + halfH * 0.12, L + bw * 1.00, M + halfH * 0.26)
      // Wide lower bout (bottom) back to waist
      g.bezierCurveTo(L + bw * 0.98, M + halfH * 0.92, L + bw * 0.72, M + halfH * 1.05, L + bw * 0.58, M + halfH * 0.84)
      // Lower waist dip -> iconic pointed single-cutaway horn
      g.bezierCurveTo(L + bw * 0.48, M + halfH * 0.66, L + bw * 0.36, M + halfH * 0.86, L + bw * 0.16, M + halfH * 0.88)
      // Sharp Les Paul cutaway horn tip
      g.bezierCurveTo(L + bw * 0.04, M + halfH * 0.88, L + bw * 0.01, M + halfH * 0.68, L + bw * 0.10, M + halfH * 0.54)
      // Deep cutaway scoop back into neck heel
      g.bezierCurveTo(L + bw * 0.16, M + halfH * 0.44, L + bw * 0.17, this.neckBot + 10 + dy, L + bw * 0.06, this.neckBot + 2 + dy)
      g.closePath()
    }

    g.save()
    // Contact shadow on cream sheet
    g.fillStyle = 'rgba(28, 14, 12, 0.18)'
    traceLesPaul(3, 6)
    g.fill()

    // Deep glossy Wine Red archtop finish (matching Matheus's Wine Red Les Paul!)
    const bodyGrad = g.createRadialGradient(
      bodyLeft + bw * 0.58,
      midY - halfH * 0.18,
      bw * 0.06,
      bodyLeft + bw * 0.54,
      midY,
      bw * 0.72
    )
    bodyGrad.addColorStop(0, '#7B192E')
    bodyGrad.addColorStop(0.45, '#590E20')
    bodyGrad.addColorStop(0.82, '#3B0714')
    bodyGrad.addColorStop(1, '#26030B')
    g.fillStyle = bodyGrad
    traceLesPaul(0, 0)
    g.fill()

    // Subtle glossy carved-top specular sheen
    g.save()
    traceLesPaul(0, 0)
    g.clip()
    const sheen = g.createLinearGradient(bodyLeft, midY - halfH, bodyLeft + bw * 0.7, midY + halfH * 0.4)
    sheen.addColorStop(0, 'rgba(255, 225, 232, 0.14)')
    sheen.addColorStop(0.32, 'rgba(255, 225, 232, 0.02)')
    sheen.addColorStop(1, 'rgba(0, 0, 0, 0.18)')
    g.fillStyle = sheen
    g.fillRect(bodyLeft - 10, midY - halfH - 10, bw + 20, bodyH + 20)
    g.restore()

    // Unmistakable Les Paul Cream Body Binding
    g.strokeStyle = '#EFE3C6'
    g.lineWidth = 2.6
    traceLesPaul(0, 0)
    g.stroke()
    g.strokeStyle = 'rgba(72, 48, 30, 0.35)'
    g.lineWidth = 0.8
    traceLesPaul(0, 0)
    g.stroke()

    // Cream Pickguard (classic Les Paul shape hugging treble side below pickups)
    const p1X = bodyLeft + bw * 0.21
    const p2X = bodyLeft + bw * 0.43
    g.fillStyle = '#F3E8CE'
    g.strokeStyle = '#C2B292'
    g.lineWidth = 1.1
    g.beginPath()
    g.moveTo(p1X - 14, this.neckBot + 2)
    g.lineTo(p2X + 16, this.neckBot + 3)
    g.bezierCurveTo(p2X + 24, midY + halfH * 0.56, p2X + 4, midY + halfH * 0.72, p1X + 4, midY + halfH * 0.66)
    g.bezierCurveTo(p1X - 18, midY + halfH * 0.58, p1X - 20, this.neckBot + 16, p1X - 14, this.neckBot + 2)
    g.closePath()
    g.fill()
    g.stroke()

    // Cream Rhythm/Treble Toggle Switch on upper bout shoulder
    const swX = bodyLeft + bw * 0.19
    const swY = midY - halfH * 0.60
    g.fillStyle = '#EFE3C6'
    g.beginPath()
    g.arc(swX, swY, 10.5, 0, Math.PI * 2)
    g.fill()
    g.strokeStyle = '#8F7F63'
    g.lineWidth = 1
    g.stroke()
    g.fillStyle = '#D8DFEA'
    g.beginPath()
    g.arc(swX, swY, 4.5, 0, Math.PI * 2)
    g.fill()
    g.fillStyle = '#EFE3C6'
    g.beginPath()
    g.arc(swX - 2, swY - 2, 2.2, 0, Math.PI * 2)
    g.fill()

    // Two Open-Coil Black Humbuckers in Cream Pickup Rings (matching Matheus's photo!)
    const drawHumbucker = (cx: number) => {
      const rw = Math.min(36, bw * 0.13)
      const rh = this.neckBot - this.neckTop + 10
      // Cream mounting bezel
      g.fillStyle = '#F1E6CA'
      g.strokeStyle = '#B4A383'
      g.lineWidth = 1.1
      g.beginPath()
      g.roundRect(cx - rw * 0.5, midY - rh * 0.5, rw, rh, 3.5)
      g.fill()
      g.stroke()
      // Dual black bobbins
      const bwBob = (rw - 10) * 0.5
      const bh = rh - 10
      g.fillStyle = '#15171B'
      g.beginPath()
      g.roundRect(cx - bwBob - 1, midY - bh * 0.5, bwBob, bh, 2.5)
      g.roundRect(cx + 1, midY - bh * 0.5, bwBob, bh, 2.5)
      g.fill()
      // 6 chrome pole-piece screws per bobbin
      for (let s = 1; s <= 6; s++) {
        const py = this.strY(s)
        g.fillStyle = '#D1D9E6'
        g.beginPath()
        g.arc(cx - bwBob * 0.5 - 1, py, 1.7, 0, Math.PI * 2)
        g.arc(cx + bwBob * 0.5 + 1, py, 1.7, 0, Math.PI * 2)
        g.fill()
      }
    }
    drawHumbucker(p1X)
    drawHumbucker(p2X)

    // Chrome Tune-o-Matic Bridge + Stopbar Tailpiece with Mounting Studs
    const brX = this.bridgeX
    const brH = this.neckBot - this.neckTop + 8
    const chromeGrad = g.createLinearGradient(brX - 7, 0, brX + 7, 0)
    chromeGrad.addColorStop(0, '#94A3B8')
    chromeGrad.addColorStop(0.5, '#F1F5F9')
    chromeGrad.addColorStop(1, '#64748B')
    g.fillStyle = chromeGrad
    g.strokeStyle = '#334155'
    g.lineWidth = 1
    g.beginPath()
    g.roundRect(brX - 6, midY - brH * 0.5, 12, brH, 2.5)
    g.fill()
    g.stroke()

    const tpX = Math.min(bodyRight - 20, brX + bw * 0.10)
    if (tpX > brX + 14) {
      g.fillStyle = chromeGrad
      g.beginPath()
      g.roundRect(tpX - 5.5, midY - brH * 0.48, 11, brH * 0.96, 5)
      g.fill()
      g.stroke()
      // Tailpiece mounting studs
      g.fillStyle = '#E2E8F0'
      g.beginPath()
      g.arc(tpX, midY - brH * 0.44, 4, 0, Math.PI * 2)
      g.arc(tpX, midY + brH * 0.44, 4, 0, Math.PI * 2)
      g.fill()
      g.stroke()
    }

    // 4 Gold/Amber Top-Hat Speed Knobs in authentic 2x2 Les Paul diamond
    const knobCoords = [
      [bodyLeft + bw * 0.58, midY + halfH * 0.48],
      [bodyLeft + bw * 0.72, midY + halfH * 0.40],
      [bodyLeft + bw * 0.63, midY + halfH * 0.74],
      [bodyLeft + bw * 0.77, midY + halfH * 0.65],
    ]
    for (const [kx, ky] of knobCoords) {
      if (kx > bodyRight - 12 || ky > H - 12) continue
      const kg = g.createRadialGradient(kx - 2.5, ky - 2.5, 1, kx, ky, 9.5)
      kg.addColorStop(0, '#FCE09B')
      kg.addColorStop(0.55, '#C87A1E')
      kg.addColorStop(1, '#5E3208')
      g.fillStyle = kg
      g.beginPath()
      g.arc(kx, ky, 9, 0, Math.PI * 2)
      g.fill()
      g.strokeStyle = 'rgba(255, 240, 200, 0.55)'
      g.lineWidth = 1
      g.stroke()
      // Inner top-hat cap
      g.fillStyle = 'rgba(255, 232, 175, 0.35)'
      g.beginPath()
      g.arc(kx, ky, 4.5, 0, Math.PI * 2)
      g.fill()
    }
    g.restore()
  }

  private drawAcousticBody(g: CanvasRenderingContext2D) {
    const W = this.width
    const H = this.height
    const midY = (this.neckTop + this.neckBot) * 0.5
    const bodyLeft = this.neckEndX - 14
    const bodyRight = W - 18
    const bw = Math.max(200, bodyRight - bodyLeft)
    const bodyH = Math.min(H - 14, (this.neckBot - this.neckTop) * 2.62)
    const halfH = bodyH * 0.5

    // Proportional Matte Black Fender California Venetian Cutaway Dreadnought
    const traceAcoustic = (dx = 0, dy = 0) => {
      const L = bodyLeft + dx
      const M = midY + dy
      g.beginPath()
      // Upper dreadnought shoulder (square-rounded)
      g.moveTo(L + bw * 0.03, this.neckTop - 2 + dy)
      g.bezierCurveTo(L + bw * 0.02, M - halfH * 0.84, L + bw * 0.16, M - halfH * 0.90, L + bw * 0.34, M - halfH * 0.80)
      // Gentle acoustic waist
      g.bezierCurveTo(L + bw * 0.44, M - halfH * 0.74, L + bw * 0.50, M - halfH * 0.78, L + bw * 0.60, M - halfH * 0.92)
      // Broad lower bout (top) to flat-rounded end
      g.bezierCurveTo(L + bw * 0.76, M - halfH * 1.04, L + bw * 0.99, M - halfH * 0.94, L + bw * 1.00, M - halfH * 0.34)
      // Tail edge
      g.bezierCurveTo(L + bw * 1.01, M, L + bw * 1.01, M + halfH * 0.16, L + bw * 1.00, M + halfH * 0.34)
      // Broad lower bout (bottom)
      g.bezierCurveTo(L + bw * 0.99, M + halfH * 0.94, L + bw * 0.76, M + halfH * 1.04, L + bw * 0.60, M + halfH * 0.92)
      // Gentle waist into Venetian cutaway horn (treble side)
      g.bezierCurveTo(L + bw * 0.46, M + halfH * 0.78, L + bw * 0.34, M + halfH * 0.88, L + bw * 0.22, M + halfH * 0.84)
      // Rounded Venetian cutaway curve back to neck heel
      g.bezierCurveTo(L + bw * 0.13, M + halfH * 0.80, L + bw * 0.11, M + halfH * 0.56, L + bw * 0.17, M + halfH * 0.46)
      g.bezierCurveTo(L + bw * 0.21, this.neckBot + 14 + dy, L + bw * 0.14, this.neckBot + 4 + dy, L + bw * 0.04, this.neckBot + 2 + dy)
      g.closePath()
    }

    g.save()
    // Soft ambient shadow on cream sheet
    g.fillStyle = 'rgba(20, 18, 16, 0.18)'
    traceAcoustic(3, 6)
    g.fill()

    // Satin Matte Charcoal-Black Finish (NO white outer binding, matching Matheus's Fender California!)
    const bodyGrad = g.createLinearGradient(bodyLeft, midY - halfH, bodyRight, midY + halfH)
    bodyGrad.addColorStop(0, '#23252A')
    bodyGrad.addColorStop(0.45, '#151619')
    bodyGrad.addColorStop(1, '#0C0D10')
    g.fillStyle = bodyGrad
    traceAcoustic(0, 0)
    g.fill()

    // Ultra-subtle satin dark edge bevel
    g.strokeStyle = 'rgba(255, 255, 255, 0.09)'
    g.lineWidth = 1.2
    traceAcoustic(0, 0)
    g.stroke()

    // Soundhole + Subtle Cream/Dark Rosette + Warm Natural Spruce Interior
    const shX = bodyLeft + bw * 0.32
    const shR = Math.min(48, (this.neckBot - this.neckTop) * 0.44)
    g.strokeStyle = 'rgba(220, 206, 182, 0.48)'
    g.lineWidth = 1.6
    g.beginPath()
    g.arc(shX, midY, shR + 7, 0, Math.PI * 2)
    g.stroke()
    g.strokeStyle = 'rgba(220, 206, 182, 0.28)'
    g.lineWidth = 1
    g.beginPath()
    g.arc(shX, midY, shR + 3.5, 0, Math.PI * 2)
    g.stroke()

    // Natural spruce wood interior (lighter warm tan like his photo!)
    const inGrad = g.createRadialGradient(shX - 6, midY - 4, 4, shX, midY, shR)
    inGrad.addColorStop(0, '#9A7D5B')
    inGrad.addColorStop(0.65, '#614830')
    inGrad.addColorStop(1, '#261A0F')
    g.fillStyle = inGrad
    g.beginPath()
    g.arc(shX, midY, shR, 0, Math.PI * 2)
    g.fill()

    // Oval interior acoustic label ("TutorTab / California Series")
    g.fillStyle = 'rgba(235, 222, 198, 0.72)'
    g.font = 'italic 600 9px Georgia, serif'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText('TutorTab', shX - 1, midY - 6)
    g.font = '500 6.5px "Inter", sans-serif'
    g.fillStyle = 'rgba(235, 222, 198, 0.55)'
    g.fillText('ACOUSTIC', shX - 1, midY + 5)

    // Gloss black teardrop pickguard below soundhole
    g.fillStyle = 'rgba(255, 255, 255, 0.05)'
    g.strokeStyle = 'rgba(255, 255, 255, 0.14)'
    g.lineWidth = 1
    g.beginPath()
    g.moveTo(shX - 16, midY + shR + 5)
    g.quadraticCurveTo(shX + 34, midY + shR + 2, shX + 52, midY + shR + 28)
    g.quadraticCurveTo(shX + 18, midY + shR + 50, shX - 22, midY + shR + 26)
    g.closePath()
    g.fill()
    g.stroke()

    // Sculpted Fender California Walnut "Viking" Bridge + Cream Saddle + 6 White Pins
    const brX = this.bridgeX
    const brH = this.neckBot - this.neckTop + 34
    const brGrad = g.createLinearGradient(brX - 14, midY - brH * 0.5, brX + 18, midY + brH * 0.5)
    brGrad.addColorStop(0, '#8A5A3A')
    brGrad.addColorStop(0.5, '#6B4228')
    brGrad.addColorStop(1, '#492B19')
    g.fillStyle = brGrad
    g.beginPath()
    // Winged sculpted Viking bridge profile
    g.moveTo(brX - 11, midY - brH * 0.5)
    g.quadraticCurveTo(brX + 12, midY - brH * 0.44, brX + 16, midY - brH * 0.24)
    g.lineTo(brX + 16, midY + brH * 0.24)
    g.quadraticCurveTo(brX + 12, midY + brH * 0.44, brX - 11, midY + brH * 0.5)
    g.lineTo(brX - 13, midY + brH * 0.34)
    g.lineTo(brX - 13, midY - brH * 0.34)
    g.closePath()
    g.fill()
    g.strokeStyle = 'rgba(245, 220, 190, 0.28)'
    g.lineWidth = 1
    g.stroke()

    // Ivory bone saddle strip
    g.fillStyle = '#F5EFE0'
    g.fillRect(brX - 6, this.strTop - 5, 3.6, this.strBot - this.strTop + 10)

    // 6 Crisp White Bridge Pins
    for (let s = 1; s <= 6; s++) {
      const py = this.strY(s)
      g.fillStyle = '#FAF6EE'
      g.strokeStyle = '#3B2214'
      g.lineWidth = 1
      g.beginPath()
      g.arc(brX + 7, py, 3.2, 0, Math.PI * 2)
      g.fill()
      g.stroke()
    }
    g.restore()
  }

  private drawFretboardNeck(g: CanvasRenderingContext2D) {
    const isLP = this.opts.guitarStyle === 'lespaul'
    const neckH = this.neckBot - this.neckTop
    const neckW = this.neckEndX - this.nutX

    // Subtle neck drop shadow on cream paper
    g.fillStyle = 'rgba(28, 20, 14, 0.14)'
    g.fillRect(this.nutX, this.neckTop + 5, neckW, neckH)

    // Wood gradient: Dark Rosewood (Les Paul) vs Warm Walnut (Acoustic)
    const woodGrad = g.createLinearGradient(0, this.neckTop, 0, this.neckBot)
    if (isLP) {
      woodGrad.addColorStop(0, '#2B1B15')
      woodGrad.addColorStop(0.5, '#20130E')
      woodGrad.addColorStop(1, '#160C08')
    } else {
      woodGrad.addColorStop(0, '#6B4229')
      woodGrad.addColorStop(0.5, '#59351F')
      woodGrad.addColorStop(1, '#432716')
    }
    g.fillStyle = woodGrad
    g.fillRect(this.nutX, this.neckTop, neckW, neckH)

    // Subtle longitudinal wood grain
    g.save()
    g.beginPath()
    g.rect(this.nutX, this.neckTop, neckW, neckH)
    g.clip()
    for (let i = 0; i < 20; i++) {
      const y = this.neckTop + ((i * 11.3) % neckH)
      g.strokeStyle = i % 2 === 0 ? 'rgba(255, 215, 175, 0.04)' : 'rgba(0, 0, 0, 0.14)'
      g.lineWidth = 1 + (i % 2) * 0.6
      g.beginPath()
      g.moveTo(this.nutX, y)
      g.lineTo(this.neckEndX, y + ((i % 3) - 1) * 2)
      g.stroke()
    }
    g.restore()

    // Neck binding (crisp cream binding on Les Paul, subtle wood edge on Acoustic)
    if (isLP) {
      g.fillStyle = '#EFE4CC'
      g.fillRect(this.nutX, this.neckTop, neckW, 2.5)
      g.fillRect(this.nutX, this.neckBot - 2.5, neckW, 2.5)
    } else {
      g.fillStyle = 'rgba(242, 224, 198, 0.25)'
      g.fillRect(this.nutX, this.neckTop, neckW, 1.5)
      g.fillRect(this.nutX, this.neckBot - 1.5, neckW, 1.5)
    }

    // Inlays: Mother-of-pearl trapezoids (Les Paul) vs classic dots (Acoustic)
    const midY = (this.neckTop + this.neckBot) * 0.5
    const gap = (this.strBot - this.strTop) / 5
    for (let f = 1; f <= this.nFrets; f++) {
      const cx = this.fretCenterX(f)
      const fw = this.fretX[f] - this.fretX[f - 1]
      if (isLP && LP_TRAPEZOIDS.has(f)) {
        const tw = Math.min(fw * 0.44, 15)
        const thL = neckH * 0.52
        const thR = neckH * 0.44
        const pearl = g.createLinearGradient(cx - tw, midY - thL * 0.5, cx + tw, midY + thL * 0.5)
        pearl.addColorStop(0, 'rgba(242, 238, 228, 0.42)')
        pearl.addColorStop(0.5, 'rgba(255, 255, 255, 0.54)')
        pearl.addColorStop(1, 'rgba(216, 208, 194, 0.36)')
        g.fillStyle = pearl
        g.beginPath()
        g.moveTo(cx - tw * 0.5, midY - thL * 0.5)
        g.lineTo(cx + tw * 0.5, midY - thR * 0.5)
        g.lineTo(cx + tw * 0.5, midY + thR * 0.5)
        g.lineTo(cx - tw * 0.5, midY + thL * 0.5)
        g.closePath()
        g.fill()
      } else if (!isLP) {
        if (f === 12) {
          this.drawDotInlay(g, cx, this.strTop + gap * 1.5)
          this.drawDotInlay(g, cx, this.strTop + gap * 3.5)
        } else if (SINGLE_INLAYS.has(f)) {
          this.drawDotInlay(g, cx, midY)
        }
      }
    }

    // Metallic fret wires
    for (let f = 1; f <= this.nFrets; f++) {
      const x = Math.round(this.fretX[f]) + 0.5
      g.strokeStyle = 'rgba(0, 0, 0, 0.4)'
      g.lineWidth = 2.2
      g.beginPath()
      g.moveTo(x + 1, this.neckTop + 2)
      g.lineTo(x + 1, this.neckBot - 2)
      g.stroke()

      g.strokeStyle = f === 12 ? 'rgba(244, 244, 248, 0.72)' : 'rgba(226, 232, 240, 0.56)'
      g.lineWidth = f === 12 ? 2 : 1.4
      g.beginPath()
      g.moveTo(x, this.neckTop + 2)
      g.lineTo(x, this.neckBot - 2)
      g.stroke()
    }

    // Bevelled bone/ivory nut
    const nutGrad = g.createLinearGradient(this.nutX - 4, 0, this.nutX + 3, 0)
    nutGrad.addColorStop(0, '#D6CBB8')
    nutGrad.addColorStop(0.5, '#FAF4E8')
    nutGrad.addColorStop(1, '#B8AA93')
    g.fillStyle = nutGrad
    g.fillRect(this.nutX - 4, this.neckTop, 7, neckH)
  }

  private drawDotInlay(g: CanvasRenderingContext2D, cx: number, cy: number) {
    g.beginPath()
    g.arc(cx, cy, 4.4, 0, Math.PI * 2)
    g.fillStyle = 'rgba(244, 236, 222, 0.52)'
    g.fill()
  }

  draw(t: number): ActiveNoteSummary[] {
    this.lastDrawT = t
    if (this.width <= 0 || this.height <= 0) return []
    const g = this.ctx
    const W = this.width
    const H = this.height
    const colors = this.palette()
    const isCream = this.opts.theme === 'cream'

    // 1. Single fast blit of cached full guitar + cream paper background
    g.drawImage(this.bgCanvas, 0, 0, W, H)

    // 2. Three-state note classification + Held-Shape Anchors
    const lookahead = 0.6
    const shapeWindow = 1.1
    const startIdx = lowerBoundNotes(this.notes, t - 1.6)
    const active: { n: NoteEvent; age: number }[] = []
    const lingering: { n: NoteEvent; fade: number }[] = []
    const upcoming: { n: NoteEvent; dt: number }[] = []
    const stringEnergy = [0, 0, 0, 0, 0, 0, 0]
    const stringActiveFret = [0, 0, 0, 0, 0, 0, 0]

    const repeatCounts = new Map<string, { s: number; f: number; count: number }>()
    const activeKeys = new Set<string>()
    const lingerKeys = new Set<string>()

    for (let i = startIdx; i < this.notes.length; i++) {
      const n = this.notes[i]
      if (n.t > t + shapeWindow) break
      if (!this.opts.showAllNotes && n.role === 'rhythm') continue
      if (n.string == null || n.fret == null || n.string < 1 || n.string > 6) continue

      if (Math.abs(n.t - t) <= shapeWindow) {
        const rk = `${n.string}:${n.fret}`
        const prev = repeatCounts.get(rk)
        if (prev) prev.count++
        else repeatCounts.set(rk, { s: n.string, f: n.fret, count: 1 })
      }

      const activeDur = Math.max(0.16, Math.min(n.dur || 0.24, 0.34))
      const lingerEnd = Math.max(0.95, Math.min((n.dur || 0.28) + 0.75, 1.5))

      if (t >= n.t - 0.025 && t <= n.t + activeDur) {
        const age = Math.max(0, t - n.t)
        active.push({ n, age })
        activeKeys.add(`${n.string}:${n.fret}`)
        const energy = Math.exp(-age * 8.5)
        if (energy > stringEnergy[n.string]) {
          stringEnergy[n.string] = energy
          stringActiveFret[n.string] = n.fret
        }
      } else if (t > n.t + activeDur && t <= n.t + lingerEnd) {
        const fade = 1 - (t - (n.t + activeDur)) / Math.max(0.1, lingerEnd - activeDur)
        const lk = `${n.string}:${n.fret}`
        if (!activeKeys.has(lk)) {
          lingering.push({ n, fade: Math.max(0, Math.min(1, fade)) })
          lingerKeys.add(lk)
        }
      } else if (this.opts.showUpcoming && n.t > t - 0.025 && n.t <= t + lookahead) {
        upcoming.push({ n, dt: Math.max(0, n.t - t) })
      }
    }

    // 3. Smooth sliding 4-fret Hand-Position Zone
    let frettedSum = 0
    let frettedCount = 0
    for (let i = 0; i < active.length; i++) {
      const f = active[i].n.fret!
      if (f > 0) {
        frettedSum += f
        frettedCount++
      }
    }
    if (frettedCount > 0) {
      const targetFret = Math.max(1, Math.min(this.nFrets - 3, Math.round(frettedSum / frettedCount) - 1))
      this.smoothHandFret += (targetFret - this.smoothHandFret) * 0.14
      this.handVisible = Math.min(1, this.handVisible + 0.12)
    } else {
      this.handVisible = Math.max(0, this.handVisible - 0.035)
    }
    if (this.handVisible > 0.02) {
      const fLo = Math.max(1, Math.floor(this.smoothHandFret))
      const fHi = Math.min(this.nFrets, fLo + 3)
      const x0 = this.fretX[fLo - 1]
      const x1 = this.fretX[fHi]
      g.save()
      g.globalAlpha = this.handVisible * 0.1
      g.fillStyle = isCream ? '#D97706' : '#38BDF8'
      g.fillRect(x0, this.neckTop + 2, x1 - x0, this.neckBot - this.neckTop - 4)
      g.globalAlpha = this.handVisible * 0.45
      g.fillRect(x0, this.neckBot - 2.5, x1 - x0, 2.5)
      g.restore()
    }

    // 4. All 6 Guitar Strings running from Nut all the way to the Bridge!
    //    When plucked, the speaking segment (from active fret -> bridge) glows and vibrates!
    for (let s = 1; s <= 6; s++) {
      const yy = this.strY(s)
      const energy = stringEnergy[s]
      const color = colors[s - 1]
      const baseWidth = 0.95 + (s - 1) * 0.36
      const isAcoustic = this.opts.guitarStyle === 'acoustic'
      const idleColor =
        s >= 4
          ? isAcoustic
            ? 'rgba(218, 178, 126, 0.72)' // bronze wound acoustic bass strings
            : 'rgba(210, 214, 222, 0.65)' // nickel wound electric bass strings
          : 'rgba(232, 236, 242, 0.62)'

      // Subtle string shadow
      g.strokeStyle = 'rgba(0, 0, 0, 0.36)'
      g.lineWidth = baseWidth + 0.6
      g.beginPath()
      g.moveTo(this.nutX, yy + 1.5)
      g.lineTo(this.bridgeX, yy + 1.5)
      g.stroke()

      if (energy > 0.05) {
        const fretStart = stringActiveFret[s] > 0 ? this.fretCenterX(stringActiveFret[s]) : this.nutX
        // Non-vibrating segment left of fretted finger
        if (fretStart > this.nutX) {
          g.strokeStyle = idleColor
          g.lineWidth = baseWidth
          g.beginPath()
          g.moveTo(this.nutX, yy)
          g.lineTo(fretStart, yy)
          g.stroke()
        }
        // Glowing vibrating speaking segment (fret -> bridge!)
        const amp = energy * 2.8 * Math.sin(t * 175 + s * 1.4)
        const midX = (fretStart + this.bridgeX) * 0.5

        g.save()
        g.globalAlpha = energy * 0.32
        g.strokeStyle = color
        g.lineWidth = baseWidth + 5.5
        g.beginPath()
        g.moveTo(fretStart, yy)
        g.quadraticCurveTo(midX, yy + amp, this.bridgeX, yy)
        g.stroke()
        g.restore()

        g.strokeStyle = color
        g.lineWidth = baseWidth + energy * 1.2
        g.beginPath()
        g.moveTo(fretStart, yy)
        g.quadraticCurveTo(midX, yy + amp, this.bridgeX, yy)
        g.stroke()
      } else {
        g.strokeStyle = idleColor
        g.lineWidth = baseWidth
        g.beginPath()
        g.moveTo(this.nutX, yy)
        g.lineTo(this.bridgeX, yy)
        g.stroke()
      }

      // Crisp string name pill right next to the nut (headstock side)
      g.font = '700 10.5px "JetBrains Mono", ui-monospace, monospace'
      g.textAlign = 'center'
      g.textBaseline = 'middle'
      g.fillStyle = energy > 0.08 ? color : 'rgba(226, 232, 240, 0.72)'
      g.fillText(STRING_NAMES[s - 1], this.nutX - 10, yy + 0.5)
    }

    // 4.5. Held Chord Shape Layer ("Campfire / Fingerpicking Shape"):
    //      Draws the current bar's detected chord voicing (curBar.chord.frets) as steady,
    //      calmly anchored finger guides so the player immediately sees ONE easy left-hand
    //      shape while individual plucked strings flash bright inside it!
    if (this.opts.showChordShape && this.bars.length > 0) {
      let curBar: BarInfo | null = null
      for (let i = 0; i < this.bars.length; i++) {
        if (this.bars[i].t <= t && t < this.bars[i].t_end) {
          curBar = this.bars[i]
          break
        }
      }
      const frets = curBar?.chord?.frets
      if (Array.isArray(frets) && frets.length === 6) {
        // frets array is low-E (index 0 -> string 6) to high-e (index 5 -> string 1)
        const frettedPts: { x: number; y: number; s: number; f: number }[] = []
        for (let idx = 0; idx < 6; idx++) {
          const f = frets[idx]
          if (f == null || f < 0 || f > this.nFrets) continue
          const s = 6 - idx
          const cx = this.fretCenterX(f)
          const cy = this.strY(s)
          if (f > 0) frettedPts.push({ x: cx, y: cy, s, f })

          const rk = `${s}:${f}`
          if (activeKeys.has(rk)) continue // active bright note renders on top

          g.save()
          if (f === 0) {
            // Subtle open-string chord tone ring at the nut
            g.globalAlpha = 0.42
            g.strokeStyle = isCream ? '#E2D6C2' : '#94A3B8'
            g.lineWidth = 1.6
            g.beginPath()
            g.arc(cx, cy, 8, 0, Math.PI * 2)
            g.stroke()
          } else {
            // Steady "hold finger here" anchor disc (calm warm slate/ivory, unmistakable shape!)
            g.globalAlpha = 0.72
            g.fillStyle = isCream ? 'rgba(248, 244, 235, 0.22)' : 'rgba(226, 232, 240, 0.16)'
            g.beginPath()
            g.arc(cx, cy, 12.5, 0, Math.PI * 2)
            g.fill()
            g.strokeStyle = isCream ? 'rgba(248, 244, 235, 0.78)' : 'rgba(226, 232, 240, 0.65)'
            g.lineWidth = 2
            g.stroke()
            g.fillStyle = '#FAF6EE'
            g.font = '700 10px "JetBrains Mono", ui-monospace, monospace'
            g.textAlign = 'center'
            g.textBaseline = 'middle'
            g.fillText(String(f), cx, cy + 0.5)
          }
          g.restore()
        }

        // Subtle connecting bracket / chord name tag above the held shape!
        if (curBar?.chord?.name && curBar.chord.name !== 'N.C.' && frettedPts.length > 0) {
          const avgX = frettedPts.reduce((acc, p) => acc + p.x, 0) / frettedPts.length
          const tagY = Math.max(13, this.neckTop - 28)
          const label = `Hold ${curBar.chord.name}`
          g.save()
          g.font = '700 10.5px "Inter", sans-serif'
          const tw = g.measureText(label).width + 14
          const bx = Math.max(this.nutX + 4, Math.min(this.neckEndX - tw - 4, avgX - tw * 0.5))
          g.fillStyle = isCream ? 'rgba(38, 32, 26, 0.88)' : 'rgba(56, 189, 248, 0.2)'
          g.beginPath()
          if (g.roundRect) g.roundRect(bx, tagY - 9, tw, 18, 9)
          else g.rect(bx, tagY - 9, tw, 18)
          g.fill()
          g.fillStyle = isCream ? '#FAF6EE' : '#BAE6FD'
          g.textAlign = 'center'
          g.textBaseline = 'middle'
          g.fillText(label, bx + tw * 0.5, tagY + 0.5)
          g.restore()
        }
      }
    }

    // 5. Held-Shape Anchors (steady repeated frets in ±1.1s — e.g. Blackbird / fingerpicking)
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    repeatCounts.forEach(({ s, f, count }, rk) => {
      if (count < 2 || f < 0 || f > this.nFrets) return
      if (activeKeys.has(rk) || lingerKeys.has(rk)) return
      const cx = this.fretCenterX(f)
      const cy = this.strY(s)
      g.save()
      g.globalAlpha = 0.52
      g.fillStyle = '#475569'
      g.beginPath()
      g.arc(cx, cy, 9.5, 0, Math.PI * 2)
      g.fill()
      g.strokeStyle = 'rgba(226, 232, 240, 0.7)'
      g.lineWidth = 1.4
      g.stroke()
      g.fillStyle = '#F8FAFC'
      g.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace'
      g.fillText(String(f), cx, cy + 0.5)
      g.restore()
    })

    // 6. Lingering / Just-Played notes (medium 10px, neutral gray — no bright color)
    const drawnLinger = new Set<string>()
    for (let i = 0; i < lingering.length; i++) {
      const { n, fade } = lingering[i]
      const f = n.fret!
      const s = n.string!
      if (f < 0 || f > this.nFrets) continue
      const lk = `${s}:${f}`
      if (activeKeys.has(lk) || drawnLinger.has(lk)) continue
      drawnLinger.add(lk)

      const cx = this.fretCenterX(f)
      const cy = this.strY(s)
      const r = 10
      g.save()
      g.globalAlpha = 0.32 + fade * 0.52
      if (f === 0) {
        g.fillStyle = '#1E293B'
        g.beginPath()
        g.arc(cx, cy, r, 0, Math.PI * 2)
        g.fill()
        g.strokeStyle = '#94A3B8'
        g.lineWidth = 2
        g.stroke()
        g.fillStyle = '#E2E8F0'
      } else {
        g.fillStyle = '#64748B'
        g.beginPath()
        g.arc(cx, cy, r, 0, Math.PI * 2)
        g.fill()
        g.strokeStyle = 'rgba(241, 245, 249, 0.7)'
        g.lineWidth = 1.4
        g.stroke()
        g.fillStyle = '#FFFFFF'
      }
      g.font = '700 10px "JetBrains Mono", ui-monospace, monospace'
      g.fillText(String(f), cx, cy + 0.5)
      g.restore()
    }

    // 7. Upcoming preview notes (smaller 7–9px, translucent with smooth countdown arc)
    for (let i = 0; i < upcoming.length; i++) {
      const { n, dt } = upcoming[i]
      const f = n.fret!
      const s = n.string!
      if (f < 0 || f > this.nFrets) continue
      const prox = Math.max(0, Math.min(1, 1 - dt / lookahead))
      const cx = this.fretCenterX(f)
      const cy = this.strY(s)
      const color = colors[s - 1]
      const r = 6.8 + prox * 2.2

      g.save()
      g.globalAlpha = 0.16 + prox * 0.24
      g.fillStyle = color
      g.beginPath()
      g.arc(cx, cy, r, 0, Math.PI * 2)
      g.fill()

      g.globalAlpha = 0.38 + prox * 0.48
      g.strokeStyle = color
      g.lineWidth = 1.6
      g.beginPath()
      g.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + prox * Math.PI * 2)
      g.stroke()

      g.globalAlpha = 0.65 + prox * 0.35
      g.fillStyle = '#FFFFFF'
      g.font = '600 8.5px "JetBrains Mono", ui-monospace, monospace'
      g.fillText(String(f), cx, cy + 0.5)
      g.restore()
    }

    // 8. Active sounding notes (largest 13.5px, 100% opaque, glossy vibrant color + pulse)
    const summary: ActiveNoteSummary[] = []
    for (let i = 0; i < active.length; i++) {
      const { n, age } = active[i]
      const f = n.fret!
      const s = n.string!
      if (f < 0 || f > this.nFrets) continue
      summary.push({ string: s, fret: f, pitch: n.pitch })

      const cx = this.fretCenterX(f)
      const cy = this.strY(s)
      const color = colors[s - 1]
      const lowConf = n.confidence != null && n.confidence < 0.4

      g.save()
      if (age < 0.16) {
        const k = age / 0.16
        g.globalAlpha = (1 - k) * 0.6
        g.strokeStyle = color
        g.lineWidth = 2.6 * (1 - k * 0.5)
        g.beginPath()
        g.arc(cx, cy, 13.5 + k * 14, 0, Math.PI * 2)
        g.stroke()
      }

      g.globalAlpha = lowConf ? 0.16 : 0.32
      g.fillStyle = color
      g.beginPath()
      g.arc(cx, cy, 19, 0, Math.PI * 2)
      g.fill()

      g.globalAlpha = lowConf ? 0.8 : 1
      const dotR = 13.5
      g.beginPath()
      g.arc(cx, cy, dotR, 0, Math.PI * 2)
      if (f === 0) {
        g.fillStyle = '#181410'
        g.fill()
        g.lineWidth = 3.4
        g.strokeStyle = color
        g.stroke()
        g.fillStyle = '#FFFFFF'
      } else {
        g.fillStyle = color
        g.fill()
        g.lineWidth = 2.2
        g.strokeStyle = '#FFFFFF'
        g.stroke()
        g.fillStyle = 'rgba(255, 255, 255, 0.28)'
        g.beginPath()
        g.ellipse(cx, cy - 5, 6.5, 3, 0, 0, Math.PI * 2)
        g.fill()
        g.fillStyle = '#FFFFFF'
      }

      g.font = '800 12px "JetBrains Mono", ui-monospace, monospace'
      g.fillText(String(f), cx, cy + (this.opts.showNoteNames && f > 0 ? -1.5 : 0.5))

      if (this.opts.showNoteNames && n.pitch && f > 0) {
        const nm = midiToName(n.pitch)
        g.font = '700 7.2px "Inter", sans-serif'
        g.fillStyle = 'rgba(255, 255, 255, 0.88)'
        g.fillText(nm, cx, cy + 7.5)
      }
      g.restore()
    }

    return summary
  }
}
