export type DetectorId = 'kong' | 'listening_model' | 'basic_pitch'

export interface LibraryVariant {
  detector: DetectorId
  pipeline?: string
  created?: string
  notes: number
  url: string
  checkpoint?: string
}

export type StemMode = 'mix' | 'guitar_plus_other' | 'drums_plus_bass'

export interface MarkedMoment {
  id: string
  t: number
  label: string
}

export interface LibraryItem {
  id: string
  title: string
  sample?: boolean
  duration: number
  audio: boolean
  has_video?: boolean
  stems?: string[]
  variants: LibraryVariant[]
  default: DetectorId
  detector: DetectorId
  url: string
  notes: number
}

export interface LibraryResponse {
  items: LibraryItem[]
  transcribe: boolean
  detectors: DetectorId[]
  default_detector: DetectorId
}

export interface NoteEvent {
  t: number
  dur: number
  pitch: number
  string: number | null
  fret: number | null
  confidence?: number
  t_q?: number
  role?: 'lead' | 'rhythm'
  /** 'strum': synthesized from the chord model's voicing at an audio strum onset; 'detector': the note detector */
  source?: 'detector' | 'strum'
}

export interface BarChord {
  name: string
  shape_name?: string
  capo?: number
  frets?: (number | null)[] | null
  shape_source?: string
  confidence?: number
}

export interface BarInfo {
  t: number
  t_end: number
  beats?: number
  meter?: number | null
  role?: 'lead' | 'rhythm'
  p_lead?: number
  section?: string
  chord?: BarChord | null
  strums?: number[]
}

export interface SectionInfo {
  t: number
  t_end: number
  bar_start?: number
  bar_end?: number
  label: string
  occurrence?: number
  repeats?: number
}

export interface ChordSpan {
  t: number
  t_end: number
  name: string
  confidence?: number
  source?: string
}

export interface Transcription {
  schema: string
  video_id: string
  title: string
  duration: number
  notes: NoteEvent[]
  raw_notes?: NoteEvent[]
  beats: number[]
  downbeats?: number[]
  bars: BarInfo[]
  sections: SectionInfo[]
  chords: ChordSpan[]
  pipeline?: {
    version?: string
    detector?: { name?: string; run?: string }
  }
}

export interface JobStatus {
  id?: string
  key?: string
  state: 'queued' | 'fetching' | 'separating' | 'detecting' | 'fingering' | 'beats' | 'chords' | 'arranging' | 'done' | 'failed'
  stage?: string
  detail?: string
  error?: string
}

export interface LoopRange {
  a: number
  b: number
  enabled: boolean
}

export const DETECTOR_LABELS: Record<string, string> = {
  kong: 'Kong Ensemble',
  listening_model: 'Listening Model',
  basic_pitch: 'Basic Pitch',
}

export const STRING_NAMES = ['e', 'B', 'G', 'D', 'A', 'E'] as const

// High-contrast luminous studio string palette (string 1 = high e .. string 6 = low E)
export const STRING_COLORS = [
  '#38BDF8', // 1: e - Sky Cyan
  '#34D399', // 2: B - Emerald Mint
  '#FBBF24', // 3: G - Warm Amber
  '#FB923C', // 4: D - Tangerine
  '#F472B6', // 5: A - Rose Pink
  '#A78BFA', // 6: E - Soft Violet
] as const

export const SECTION_COLORS = [
  '#38BDF8',
  '#34D399',
  '#A78BFA',
  '#FBBF24',
  '#F472B6',
  '#FB923C',
] as const

const PITCH_CLASSES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

export function midiToName(midi: number): string {
  if (!Number.isFinite(midi)) return ''
  const pc = PITCH_CLASSES[((Math.round(midi) % 12) + 12) % 12]
  const oct = Math.floor(Math.round(midi) / 12) - 1
  return `${pc}${oct}`
}

export function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00'
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${m}:${s < 10 ? '0' : ''}${s}`
}

export function formatTimePrecise(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0'
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  const d = Math.floor((sec % 1) * 10)
  return `${m}:${s < 10 ? '0' : ''}${s}.${d}`
}

export function lowerBoundNotes(notes: NoteEvent[], t: number): number {
  let lo = 0
  let hi = notes.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (notes[mid].t < t) lo = mid + 1
    else hi = mid
  }
  return lo
}
