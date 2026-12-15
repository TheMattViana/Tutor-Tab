import React, { useRef, useState } from 'react'
import {
  Play,
  Pause,
  RotateCcw,
  RotateCw,
  Repeat,
  Volume2,
  VolumeX,
  ZoomIn,
  ZoomOut,
  Minus,
  Plus,
  Bookmark,
  Guitar,
  Headphones,
} from 'lucide-react'
import {
  SectionInfo,
  LoopRange,
  StemMode,
  MarkedMoment,
  SECTION_COLORS,
  formatTime,
  formatTimePrecise,
} from '../types'
import { SheetTheme } from '../engine/FretboardEngine'

interface TransportDockProps {
  theme: SheetTheme
  playing: boolean
  currentTime: number
  duration: number
  speed: number
  volume: number
  muted: boolean
  syncOffsetMs: number
  loop: LoopRange | null
  sections: SectionInfo[]
  availableStems: string[]
  stemMode: StemMode
  synthEnabled: boolean
  soloSynth: boolean
  markedMoments: MarkedMoment[]
  onTogglePlay: () => void
  onSeek: (t: number) => void
  onSkip: (delta: number) => void
  onSpeedChange: (speed: number) => void
  onVolumeChange: (vol: number) => void
  onToggleMute: () => void
  onSyncOffsetChange: (ms: number) => void
  onToggleLoop: () => void
  onSetLoopPoint: (which: 'a' | 'b') => void
  onZoomDelta: (delta: number) => void
  onStemModeChange: (mode: StemMode) => void
  onToggleSynth: () => void
  onToggleSoloSynth: () => void
  onAddMark: () => void
  onRemoveMark: (id: string) => void
}

const SPEEDS = [0.5, 0.65, 0.75, 0.9, 1.0]

export const TransportDock: React.FC<TransportDockProps> = ({
  theme,
  playing,
  currentTime,
  duration,
  speed,
  volume,
  muted,
  syncOffsetMs,
  loop,
  sections,
  availableStems,
  stemMode,
  synthEnabled,
  soloSynth,
  markedMoments,
  onTogglePlay,
  onSeek,
  onSkip,
  onSpeedChange,
  onVolumeChange,
  onToggleMute,
  onSyncOffsetChange,
  onToggleLoop,
  onSetLoopPoint,
  onZoomDelta,
  onStemModeChange,
  onToggleSynth,
  onToggleSoloSynth,
  onAddMark,
  onRemoveMark,
}) => {
  const trackRef = useRef<HTMLDivElement>(null)
  const [hoverTime, setHoverTime] = useState<number | null>(null)
  const [hoverX, setHoverX] = useState(0)

  const pct = duration > 0 ? Math.max(0, Math.min(100, (currentTime / duration) * 100)) : 0

  const timeFromEvent = (e: React.MouseEvent) => {
    const el = trackRef.current
    if (!el || duration <= 0) return 0
    const rect = el.getBoundingClientRect()
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    return frac * duration
  }

  const isCream = theme === 'cream'
  const hasGuitarStem = availableStems.includes('guitar_plus_other')
  const hasBandStem = availableStems.includes('drums_plus_bass')
  const showStemSwitcher = hasGuitarStem || hasBandStem

  return (
    <footer className="shrink-0 px-3 pb-3 pt-1">
      <div
        className={`backdrop-blur-xl border rounded-2xl px-4 py-2.5 flex flex-col gap-2 ${
          isCream
            ? 'bg-[#F8F4EB]/95 border-[#D6CBB8] shadow-[0_10px_30px_-10px_rgba(45,32,18,0.16)]'
            : 'bg-[#111622]/90 border-white/[0.08] shadow-[0_12px_40px_-10px_rgba(0,0,0,0.75)]'
        }`}
      >
        {/* Section-colored scrub timeline with Marked Moment pins */}
        <div
          ref={trackRef}
          onClick={(e) => onSeek(timeFromEvent(e))}
          onMouseMove={(e) => {
            const el = trackRef.current
            if (!el) return
            const rect = el.getBoundingClientRect()
            setHoverX(e.clientX - rect.left)
            setHoverTime(timeFromEvent(e))
          }}
          onMouseLeave={() => setHoverTime(null)}
          className="relative h-5 flex items-center cursor-pointer group select-none"
        >
          {/* Base rail */}
          <div
            className={`relative w-full h-1.5 rounded-full overflow-hidden group-hover:h-2 transition-all ${
              isCream ? 'bg-[#DFD5C3]' : 'bg-white/[0.08]'
            }`}
          >
            {/* Section color segments */}
            {duration > 0 &&
              sections.map((sec, idx) => {
                const left = (sec.t / duration) * 100
                const width = Math.max(0.4, ((sec.t_end - sec.t) / duration) * 100)
                return (
                  <div
                    key={`${sec.label}-${idx}`}
                    style={{
                      left: `${left}%`,
                      width: `${width}%`,
                      backgroundColor: SECTION_COLORS[idx % SECTION_COLORS.length],
                    }}
                    className="absolute top-0 bottom-0 opacity-25"
                  />
                )
              })}

            {/* Loop range highlight */}
            {loop && duration > 0 && loop.b > loop.a && (
              <div
                style={{
                  left: `${(loop.a / duration) * 100}%`,
                  width: `${((loop.b - loop.a) / duration) * 100}%`,
                }}
                className={`absolute top-0 bottom-0 ${
                  loop.enabled ? 'bg-amber-500/55' : 'bg-slate-400/25'
                }`}
              />
            )}

            {/* Played fill */}
            <div
              style={{ width: `${pct}%` }}
              className={`absolute top-0 bottom-0 left-0 ${
                isCream
                  ? 'bg-gradient-to-r from-[#6F172B] to-[#B45309]'
                  : 'bg-gradient-to-r from-sky-500 to-cyan-300'
              }`}
            />
          </div>

          {/* Marked Moment bookmark pins */}
          {duration > 0 &&
            markedMoments.map((mark) => {
              const leftPct = Math.max(0, Math.min(100, (mark.t / duration) * 100))
              return (
                <button
                  key={mark.id}
                  type="button"
                  style={{ left: `${leftPct}%` }}
                  onClick={(e) => {
                    e.stopPropagation()
                    if (e.altKey || e.shiftKey) {
                      onRemoveMark(mark.id)
                    } else {
                      onSeek(mark.t)
                    }
                  }}
                  onContextMenu={(e) => {
                    e.preventDefault()
                    e.stopPropagation()
                    onRemoveMark(mark.id)
                  }}
                  title={`${mark.label} (${formatTimePrecise(mark.t)}) — Click to jump · Right-click to remove`}
                  className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 z-10 w-3 h-5 flex items-center justify-center group/pin"
                >
                  <span
                    className={`w-2 h-2 rotate-45 rounded-[1.5px] transition-transform group-hover/pin:scale-125 ${
                      isCream
                        ? 'bg-[#6F172B] ring-1 ring-[#F8F4EB] shadow-sm'
                        : 'bg-amber-400 ring-1 ring-[#090B10] shadow-[0_0_8px_rgba(251,191,36,0.8)]'
                    }`}
                  />
                </button>
              )
            })}

          {/* Playhead thumb */}
          <div
            style={{ left: `${pct}%` }}
            className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-3 h-3 rounded-full scale-90 group-hover:scale-110 transition-transform pointer-events-none z-20 ${
              isCream
                ? 'bg-[#26201A] ring-2 ring-[#F8F4EB] shadow'
                : 'bg-white shadow-[0_0_10px_rgba(56,189,248,0.8)]'
            }`}
          />

          {/* Hover time tooltip */}
          {hoverTime !== null && (
            <div
              style={{ left: `${hoverX}px` }}
              className={`absolute -top-6 -translate-x-1/2 px-1.5 py-0.5 rounded border text-[10px] font-mono-tabular pointer-events-none ${
                isCream
                  ? 'bg-[#26201A] border-[#26201A] text-[#FAF6EE]'
                  : 'bg-[#090B10] border-white/15 text-slate-200'
              }`}
            >
              {formatTime(hoverTime)}
            </div>
          )}
        </div>

        {/* Main transport controls row */}
        <div className="flex items-center justify-between gap-2.5 flex-wrap">
          {/* Left: Playback + Time */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onSkip(-5)}
              title="Back 5s (Left Arrow)"
              className={`p-1.5 rounded-lg transition-colors ${
                isCream ? 'text-[#5C4E40] hover:text-[#26201A] hover:bg-[#E8DFCE]' : 'text-slate-400 hover:text-white hover:bg-white/[0.06]'
              }`}
            >
              <RotateCcw className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={onTogglePlay}
              title="Play / Pause (Space)"
              className={`w-9 h-9 rounded-full flex items-center justify-center transition-all active:scale-95 ${
                isCream
                  ? 'bg-[#26201A] hover:bg-[#3B3229] text-[#FAF6EE] shadow-md'
                  : 'bg-sky-400 hover:bg-sky-300 text-[#090B10] shadow-[0_0_20px_-4px_rgba(56,189,248,0.75)]'
              }`}
            >
              {playing ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current ml-0.5" />}
            </button>

            <button
              type="button"
              onClick={() => onSkip(5)}
              title="Forward 5s (Right Arrow)"
              className={`p-1.5 rounded-lg transition-colors ${
                isCream ? 'text-[#5C4E40] hover:text-[#26201A] hover:bg-[#E8DFCE]' : 'text-slate-400 hover:text-white hover:bg-white/[0.06]'
              }`}
            >
              <RotateCw className="w-4 h-4" />
            </button>

            <div className={`ml-1 text-xs font-mono-tabular ${isCream ? 'text-[#26201A]' : 'text-slate-200'}`}>
              <span>{formatTimePrecise(currentTime)}</span>
              <span className={isCream ? 'text-[#A69884] mx-1' : 'text-slate-600 mx-1'}>/</span>
              <span className={isCream ? 'text-[#6E6050]' : 'text-slate-400'}>{formatTime(duration)}</span>
            </div>
          </div>

          {/* Center: Speed + Loop + Mark + Stem Isolation + Tab Synth */}
          <div className="flex items-center gap-2 flex-wrap">
            {/* Speed pills */}
            <div
              className={`flex items-center p-0.5 rounded-lg border ${
                isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
              }`}
            >
              {SPEEDS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => onSpeedChange(s)}
                  className={`px-2 py-1 rounded-md text-[11px] font-mono-tabular font-medium transition-colors ${
                    Math.abs(speed - s) < 0.01
                      ? isCream
                        ? 'bg-[#26201A] text-[#FAF6EE]'
                        : 'bg-white/[0.12] text-white'
                      : isCream
                        ? 'text-[#5C4E40] hover:text-[#26201A]'
                        : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {Math.round(s * 100)}%
                </button>
              ))}
            </div>

            {/* Loop A-B */}
            <div
              className={`flex items-center gap-0.5 p-0.5 rounded-lg border ${
                isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
              }`}
            >
              <button
                type="button"
                onClick={onToggleLoop}
                title="Toggle Loop (L)"
                className={`px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 transition-colors ${
                  loop?.enabled
                    ? isCream
                      ? 'bg-amber-700/15 text-amber-900'
                      : 'bg-amber-400/20 text-amber-300'
                    : isCream
                      ? 'text-[#5C4E40] hover:text-[#26201A]'
                      : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Repeat className="w-3 h-3" />
                <span>Loop</span>
              </button>
              <button
                type="button"
                onClick={() => onSetLoopPoint('a')}
                title="Set Loop Start (A) at current time"
                className={`px-1.5 py-1 rounded-md text-[10px] font-mono-tabular ${
                  isCream ? 'text-[#5C4E40] hover:text-amber-800 hover:bg-[#E5DAC6]' : 'text-slate-400 hover:text-amber-300 hover:bg-white/[0.06]'
                }`}
              >
                A
              </button>
              <button
                type="button"
                onClick={() => onSetLoopPoint('b')}
                title="Set Loop End (B) at current time"
                className={`px-1.5 py-1 rounded-md text-[10px] font-mono-tabular ${
                  isCream ? 'text-[#5C4E40] hover:text-amber-800 hover:bg-[#E5DAC6]' : 'text-slate-400 hover:text-amber-300 hover:bg-white/[0.06]'
                }`}
              >
                B
              </button>
            </div>

            {/* Mark Moment button */}
            <button
              type="button"
              onClick={onAddMark}
              title="Mark current moment on timeline (M)"
              className={`flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-medium transition-colors ${
                isCream
                  ? 'bg-[#EFE8DA] hover:bg-[#E7DEC9] border-[#D6CBB8] text-[#5C4E40] hover:text-[#4E0D1C]'
                  : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/[0.06] text-slate-300 hover:text-amber-300'
              }`}
            >
              <Bookmark className="w-3 h-3" />
              <span className="hidden md:inline">Mark</span>
              {markedMoments.length > 0 && (
                <span
                  className={`px-1 rounded text-[9.5px] font-mono-tabular ${
                    isCream ? 'bg-[#4E0D1C]/12 text-[#4E0D1C]' : 'bg-amber-400/15 text-amber-300'
                  }`}
                >
                  {markedMoments.length}
                </span>
              )}
            </button>

            {/* Stem Isolation Switcher (Mix | Guitar | Band) */}
            {showStemSwitcher && (
              <div
                className={`flex items-center p-0.5 rounded-lg border ${
                  isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
                }`}
                title="Switch audio stem isolation"
              >
                <button
                  type="button"
                  onClick={() => onStemModeChange('mix')}
                  className={`px-2 py-1 rounded-md text-[11px] font-medium transition-colors ${
                    stemMode === 'mix'
                      ? isCream
                        ? 'bg-[#26201A] text-[#FAF6EE]'
                        : 'bg-white/[0.14] text-white'
                      : isCream
                        ? 'text-[#5C4E40] hover:text-[#26201A]'
                        : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Mix
                </button>
                {hasGuitarStem && (
                  <button
                    type="button"
                    onClick={() => onStemModeChange('guitar_plus_other')}
                    className={`px-2 py-1 rounded-md text-[11px] font-medium transition-colors ${
                      stemMode === 'guitar_plus_other'
                        ? isCream
                          ? 'bg-[#4E0D1C] text-[#FAF6EE]'
                          : 'bg-emerald-500/25 text-emerald-200'
                        : isCream
                          ? 'text-[#5C4E40] hover:text-[#26201A]'
                          : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Guitar
                  </button>
                )}
                {hasBandStem && (
                  <button
                    type="button"
                    onClick={() => onStemModeChange('drums_plus_bass')}
                    className={`px-2 py-1 rounded-md text-[11px] font-medium transition-colors ${
                      stemMode === 'drums_plus_bass'
                        ? isCream
                          ? 'bg-amber-800 text-[#FAF6EE]'
                          : 'bg-violet-500/25 text-violet-200'
                        : isCream
                          ? 'text-[#5C4E40] hover:text-[#26201A]'
                          : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Band
                  </button>
                )}
              </div>
            )}

            {/* WebAudio Tab Synth + Solo Synth */}
            <div
              className={`flex items-center gap-0.5 p-0.5 rounded-lg border ${
                isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
              }`}
            >
              <button
                type="button"
                onClick={onToggleSynth}
                title="Audition transcribed MIDI notes with plucked-guitar synth"
                className={`px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 transition-colors ${
                  synthEnabled
                    ? isCream
                      ? 'bg-[#26201A] text-[#FAF6EE]'
                      : 'bg-sky-400/20 text-sky-200'
                    : isCream
                      ? 'text-[#5C4E40] hover:text-[#26201A]'
                      : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Guitar className="w-3 h-3" />
                <span>Tab Synth</span>
              </button>
              {synthEnabled && (
                <button
                  type="button"
                  onClick={onToggleSoloSynth}
                  title="Mute original recording to hear ONLY the transcribed synth notes"
                  className={`px-2 py-1 rounded-md text-[10.5px] font-semibold flex items-center gap-1 transition-colors ${
                    soloSynth
                      ? isCream
                        ? 'bg-[#4E0D1C] text-[#FAF6EE]'
                        : 'bg-amber-400/25 text-amber-200'
                      : isCream
                        ? 'text-[#5C4E40] hover:text-[#26201A] hover:bg-[#E5DAC6]'
                        : 'text-slate-400 hover:text-white hover:bg-white/[0.06]'
                  }`}
                >
                  <Headphones className="w-3 h-3" />
                  <span>Solo</span>
                </button>
              )}
            </div>
          </div>

          {/* Right: A/V Sync + Zoom + Volume */}
          <div className="flex items-center gap-2">
            <div
              className={`flex items-center gap-1 px-1.5 py-0.5 rounded-lg border ${
                isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
              }`}
              title="Visual A/V Sync Offset"
            >
              <span className={`text-[10px] pl-1 ${isCream ? 'text-[#7A6B5A]' : 'text-slate-500'}`}>Sync</span>
              <button
                type="button"
                onClick={() => onSyncOffsetChange(syncOffsetMs - 10)}
                className={`p-0.5 ${isCream ? 'text-[#5C4E40] hover:text-[#26201A]' : 'text-slate-400 hover:text-white'}`}
                aria-label="Decrease sync offset 10ms"
              >
                <Minus className="w-3 h-3" />
              </button>
              <span className={`text-[11px] font-mono-tabular min-w-[44px] text-center ${isCream ? 'text-[#26201A]' : 'text-slate-200'}`}>
                {syncOffsetMs > 0 ? `+${syncOffsetMs}` : syncOffsetMs}ms
              </span>
              <button
                type="button"
                onClick={() => onSyncOffsetChange(syncOffsetMs + 10)}
                className={`p-0.5 ${isCream ? 'text-[#5C4E40] hover:text-[#26201A]' : 'text-slate-400 hover:text-white'}`}
                aria-label="Increase sync offset 10ms"
              >
                <Plus className="w-3 h-3" />
              </button>
            </div>

            <div
              className={`hidden sm:flex items-center gap-0.5 p-0.5 rounded-lg border ${
                isCream ? 'bg-[#EFE8DA] border-[#D6CBB8]' : 'bg-white/[0.04] border-white/[0.06]'
              }`}
            >
              <button
                type="button"
                onClick={() => onZoomDelta(-25)}
                title="Zoom Out Highway"
                className={`p-1 rounded ${isCream ? 'text-[#5C4E40] hover:text-[#26201A]' : 'text-slate-400 hover:text-white'}`}
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => onZoomDelta(25)}
                title="Zoom In Highway"
                className={`p-1 rounded ${isCream ? 'text-[#5C4E40] hover:text-[#26201A]' : 'text-slate-400 hover:text-white'}`}
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onToggleMute}
                className={`p-1 transition-colors ${isCream ? 'text-[#5C4E40] hover:text-[#26201A]' : 'text-slate-400 hover:text-white'}`}
                aria-label={muted ? 'Unmute' : 'Mute'}
              >
                {muted || volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
              </button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={muted ? 0 : volume}
                onChange={(e) => onVolumeChange(parseFloat(e.target.value))}
                className="studio-range w-20"
                aria-label="Volume"
              />
            </div>
          </div>
        </div>
      </div>
    </footer>
  )
}
