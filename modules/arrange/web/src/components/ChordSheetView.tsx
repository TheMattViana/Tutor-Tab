import React, { useEffect, useMemo, useRef } from 'react'
import { Repeat } from 'lucide-react'
import {
  BarInfo,
  ChordSpan,
  LoopRange,
  SectionInfo,
  SECTION_COLORS,
  formatTime,
} from '../types'
import { SheetTheme } from '../engine/FretboardEngine'

interface ChordSheetViewProps {
  theme: SheetTheme
  bars: BarInfo[]
  sections: SectionInfo[]
  chords: ChordSpan[]
  currentTime: number
  playing: boolean
  loop: LoopRange | null
  onSeek: (t: number) => void
  onLoopSection: (a: number, b: number) => void
}

interface IndexedBar {
  index: number
  bar: BarInfo
  chordNames: string[]
}

interface GroupedSection {
  key: string
  label: string
  colorIndex: number
  t: number
  t_end: number
  bars: IndexedBar[]
}

const CREAM_SECTION_COLORS = [
  '#0284C7',
  '#059669',
  '#7C3AED',
  '#D97706',
  '#DB2777',
  '#EA580C',
] as const

export const ChordSheetView: React.FC<ChordSheetViewProps> = ({
  theme,
  bars,
  sections,
  chords,
  currentTime,
  playing,
  loop,
  onSeek,
  onLoopSection,
}) => {
  const isCream = theme === 'cream'
  const secColors = isCream ? CREAM_SECTION_COLORS : SECTION_COLORS
  const activeBarElRef = useRef<HTMLButtonElement | null>(null)

  const groupedSections = useMemo<GroupedSection[]>(() => {
    if (bars.length === 0) return []

    // Resolve chord labels for each bar
    const indexed: IndexedBar[] = bars.map((bar, index) => {
      const names: string[] = []
      if (bar.chord?.name && bar.chord.name !== 'N.C.') {
        names.push(bar.chord.name)
      } else {
        for (let i = 0; i < chords.length; i++) {
          const c = chords[i]
          if (c.t_end <= bar.t + 0.05) continue
          if (c.t >= bar.t_end - 0.05) break
          if (c.name && c.name !== 'N.C.' && names[names.length - 1] !== c.name) {
            names.push(c.name)
          }
        }
      }
      return { index, bar, chordNames: names }
    })

    if (!sections || sections.length === 0) {
      return [
        {
          key: 'all',
          label: 'Full Song',
          colorIndex: 0,
          t: bars[0].t,
          t_end: bars[bars.length - 1].t_end,
          bars: indexed,
        },
      ]
    }

    const groups: GroupedSection[] = sections.map((sec, sIdx) => {
      const label =
        sec.label + (sec.repeats && sec.repeats > 1 ? ` · ${sec.occurrence}/${sec.repeats}` : '')
      const matched = indexed.filter((ib) => {
        if (sec.bar_start != null && sec.bar_end != null) {
          return ib.index >= sec.bar_start && ib.index < sec.bar_end
        }
        const mid = (ib.bar.t + ib.bar.t_end) * 0.5
        return mid >= sec.t && mid < sec.t_end
      })
      return {
        key: `${sec.label}-${sIdx}`,
        label,
        colorIndex: sIdx,
        t: sec.t,
        t_end: sec.t_end,
        bars: matched,
      }
    }).filter((g) => g.bars.length > 0)

    if (groups.length === 0) {
      return [
        {
          key: 'all',
          label: 'Full Song',
          colorIndex: 0,
          t: bars[0].t,
          t_end: bars[bars.length - 1].t_end,
          bars: indexed,
        },
      ]
    }
    return groups
  }, [bars, sections, chords])

  const activeBarIndex = useMemo(() => {
    for (let i = 0; i < bars.length; i++) {
      if (bars[i].t <= currentTime && currentTime < bars[i].t_end) return i
    }
    return -1
  }, [bars, currentTime])

  useEffect(() => {
    if (playing && activeBarIndex >= 0 && activeBarElRef.current) {
      activeBarElRef.current.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    }
  }, [activeBarIndex, playing])

  if (bars.length === 0) {
    return (
      <div
        className={`w-full h-full flex items-center justify-center text-xs ${
          isCream ? 'text-[#7A6B5A]' : 'text-slate-400'
        }`}
      >
        No bar or chord chart data available for this transcription.
      </div>
    )
  }

  return (
    <div
      className={`w-full h-full overflow-y-auto px-4 pt-9 pb-5 space-y-5 ${
        isCream ? 'bg-[#F6F1E7] text-[#26201A]' : 'bg-[#0C1018] text-slate-100'
      }`}
    >
      {/* Subtle helper caption */}
      <div
        className={`text-[10.5px] flex items-center justify-between ${
          isCream ? 'text-[#7A6B5A]' : 'text-slate-500'
        }`}
      >
        <span>Click any bar to seek · Shift-click a bar or click a section pill to loop</span>
        <span className="font-mono-tabular">{bars.length} bars</span>
      </div>

      {groupedSections.map((sec) => {
        const accent = secColors[sec.colorIndex % secColors.length]
        const isLoopingThis =
          Boolean(loop?.enabled) &&
          loop != null &&
          Math.abs(loop.a - sec.t) < 0.25 &&
          Math.abs(loop.b - sec.t_end) < 0.25

        return (
          <div key={sec.key} className="space-y-2">
            {/* Section header + clickable loop pill */}
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ backgroundColor: accent }}
                />
                <h3
                  className={`text-xs font-bold uppercase tracking-wider truncate ${
                    isCream ? 'text-[#3D3328]' : 'text-slate-200'
                  }`}
                >
                  {sec.label}
                </h3>
                <span
                  className={`text-[10px] font-mono-tabular ${
                    isCream ? 'text-[#8C7D6B]' : 'text-slate-500'
                  }`}
                >
                  {formatTime(sec.t)}–{formatTime(sec.t_end)}
                </span>
              </div>

              <button
                type="button"
                onClick={() => onLoopSection(sec.t, sec.t_end)}
                className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border transition-all shrink-0 ${
                  isLoopingThis
                    ? isCream
                      ? 'bg-amber-700/15 border-amber-700/40 text-amber-900'
                      : 'bg-amber-400/20 border-amber-400/40 text-amber-300'
                    : isCream
                      ? 'bg-[#EFE8DA] hover:bg-[#E6DCC8] border-[#D6CBB8] text-[#5C4E40]'
                      : 'bg-white/[0.04] hover:bg-white/[0.09] border-white/[0.08] text-slate-400 hover:text-slate-200'
                }`}
                title={`Loop ${sec.label}`}
              >
                <Repeat className="w-2.5 h-2.5" />
                <span>{isLoopingThis ? 'Looping' : 'Loop'}</span>
              </button>
            </div>

            {/* 4 bars per row */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {sec.bars.map(({ index, bar, chordNames }) => {
                const isActive = index === activeBarIndex
                const inLoop =
                  Boolean(loop?.enabled) &&
                  loop != null &&
                  bar.t >= loop.a - 0.1 &&
                  bar.t_end <= loop.b + 0.1
                const progress = isActive
                  ? Math.max(
                      0,
                      Math.min(1, (currentTime - bar.t) / Math.max(0.05, bar.t_end - bar.t))
                    )
                  : 0

                return (
                  <button
                    key={index}
                    ref={isActive ? activeBarElRef : null}
                    type="button"
                    onClick={(e) => {
                      if (e.shiftKey) {
                        onLoopSection(sec.t, sec.t_end)
                      } else {
                        onSeek(bar.t)
                      }
                    }}
                    className={`relative text-left px-3 py-2.5 rounded-xl border transition-all overflow-hidden ${
                      isActive
                        ? isCream
                          ? 'bg-[#FFFDF9] border-[#B45309] shadow-[0_4px_14px_-4px_rgba(180,83,9,0.28)]'
                          : 'bg-sky-500/15 border-sky-400/70 shadow-[0_0_18px_-6px_rgba(56,189,248,0.5)]'
                        : inLoop
                          ? isCream
                            ? 'bg-amber-700/[0.07] border-amber-700/25 hover:border-amber-700/45'
                            : 'bg-amber-400/[0.07] border-amber-400/25 hover:border-amber-400/45'
                          : isCream
                            ? 'bg-[#EFE8DA]/65 border-[#DDD3C1] hover:bg-[#EAE1CF] hover:border-[#C7B9A0]'
                            : 'bg-white/[0.025] border-white/[0.07] hover:bg-white/[0.06] hover:border-white/[0.14]'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[10px] font-mono-tabular mb-1">
                      <span
                        className={
                          isActive
                            ? isCream
                              ? 'text-[#B45309] font-bold'
                              : 'text-sky-300 font-bold'
                            : isCream
                              ? 'text-[#8C7D6B]'
                              : 'text-slate-500'
                        }
                      >
                        {index + 1}
                      </span>
                      {bar.role === 'lead' && (
                        <span
                          className={`px-1 rounded text-[9px] font-sans font-semibold uppercase tracking-wide ${
                            isCream
                              ? 'bg-[#4E0D1C]/10 text-[#4E0D1C]'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          Lead
                        </span>
                      )}
                    </div>

                    <div className="flex items-baseline gap-2 flex-wrap min-h-[22px]">
                      {chordNames.length > 0 ? (
                        chordNames.map((name, ci) => (
                          <span
                            key={`${name}-${ci}`}
                            className={`text-sm font-bold tracking-tight ${
                              isActive
                                ? isCream
                                  ? 'text-[#26201A]'
                                  : 'text-white'
                                : isCream
                                  ? 'text-[#3D3328]'
                                  : 'text-slate-200'
                            }`}
                          >
                            {name}
                          </span>
                        ))
                      ) : (
                        <span
                          className={`text-xs ${isCream ? 'text-[#B0A392]' : 'text-slate-600'}`}
                        >
                          —
                        </span>
                      )}
                    </div>

                    {/* Live bar playhead progress strip */}
                    {isActive && (
                      <div
                        style={{ width: `${progress * 100}%` }}
                        className={`absolute bottom-0 left-0 h-0.5 transition-[width] duration-75 ${
                          isCream ? 'bg-[#B45309]' : 'bg-sky-400'
                        }`}
                      />
                    )}
                  </button>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}
