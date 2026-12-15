import React, { useMemo, useState } from 'react'
import { X, Search, Music, Link2, Loader2, CheckCircle2, AlertCircle, Sparkles } from 'lucide-react'
import { LibraryItem, DETECTOR_LABELS, DetectorId, JobStatus, formatTime } from '../types'
import { SheetTheme } from '../engine/FretboardEngine'

interface LibraryDrawerProps {
  theme: SheetTheme
  open: boolean
  onClose: () => void
  items: LibraryItem[]
  selectedId: string | null
  onSelect: (id: string) => void
  canTranscribe: boolean
  defaultDetector: DetectorId
  onStartTranscribe: (url: string) => Promise<void>
  activeJob: { id: string; status: JobStatus } | null
}

const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued…',
  fetching: 'Downloading audio from YouTube…',
  separating: 'Separating guitar stems (Demucs)…',
  detecting: 'Detecting notes (Kong Ensemble)…',
  fingering: 'Assigning strings & frets…',
  beats: 'Tracking beats & downbeats…',
  chords: 'Recognizing chords…',
  arranging: 'Building arrangement…',
  done: 'Transcription ready!',
  failed: 'Transcription failed',
}

export const LibraryDrawer: React.FC<LibraryDrawerProps> = ({
  theme,
  open,
  onClose,
  items,
  selectedId,
  onSelect,
  canTranscribe,
  defaultDetector,
  onStartTranscribe,
  activeJob,
}) => {
  const [query, setQuery] = useState('')
  const [ytUrl, setYtUrl] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submitErr, setSubmitErr] = useState<string | null>(null)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return items
    return items.filter(
      (it) => it.title.toLowerCase().includes(q) || it.id.toLowerCase().includes(q)
    )
  }, [items, query])

  const eyeTests = useMemo(
    () => filtered.filter((it) => it.id.startsWith('matheus_curveball')),
    [filtered]
  )
  const librarySongs = useMemo(
    () => filtered.filter((it) => !it.id.startsWith('matheus_curveball')),
    [filtered]
  )

  if (!open) return null

  const isCream = theme === 'cream'

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!ytUrl.trim() || submitting) return
    setSubmitErr(null)
    setSubmitting(true)
    try {
      await onStartTranscribe(ytUrl.trim())
      setYtUrl('')
    } catch (err) {
      setSubmitErr(err instanceof Error ? err.message : String(err))
    } finally {
      setSubmitting(false)
    }
  }

  const renderItem = (item: LibraryItem) => {
    const active = item.id === selectedId
    const hasStems = Boolean(item.stems && item.stems.length > 0)
    return (
      <button
        key={item.id}
        type="button"
        onClick={() => {
          onSelect(item.id)
          onClose()
        }}
        className={`w-full text-left px-3.5 py-3 rounded-xl transition-all border ${
          active
            ? isCream
              ? 'bg-[#FFFDF9] border-[#B45309]/55 shadow-[0_6px_18px_-8px_rgba(180,83,9,0.3)]'
              : 'bg-sky-500/12 border-sky-400/40 shadow-[0_0_24px_-8px_rgba(56,189,248,0.4)]'
            : isCream
              ? 'bg-[#EFE8DA]/65 border-[#DDD3C1] hover:bg-[#EAE1CF] hover:border-[#C7B9A0]'
              : 'bg-white/[0.02] border-white/[0.05] hover:bg-white/[0.05] hover:border-white/[0.12]'
        }`}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div
              className={`text-sm font-semibold truncate ${
                active
                  ? isCream
                    ? 'text-[#4E0D1C]'
                    : 'text-sky-200'
                  : isCream
                    ? 'text-[#26201A]'
                    : 'text-slate-100'
              }`}
            >
              {item.title}
            </div>
            <div
              className={`mt-1 flex items-center gap-2 text-[11px] font-mono-tabular ${
                isCream ? 'text-[#7A6B5A]' : 'text-slate-400'
              }`}
            >
              <span>{formatTime(item.duration)}</span>
              <span className={isCream ? 'text-[#C2B5A2]' : 'text-slate-600'}>•</span>
              <span>{item.notes.toLocaleString()} notes</span>
              {hasStems && (
                <>
                  <span className={isCream ? 'text-[#C2B5A2]' : 'text-slate-600'}>•</span>
                  <span className={isCream ? 'text-amber-800 font-sans font-medium' : 'text-amber-300/90 font-sans font-medium'}>
                    Stems
                  </span>
                </>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-1 justify-end shrink-0">
            {item.variants.map((v) => (
              <span
                key={v.detector}
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                  v.detector === 'kong'
                    ? isCream
                      ? 'bg-emerald-700/10 text-emerald-800 border-emerald-700/25'
                      : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/25'
                    : isCream
                      ? 'bg-[#E7DEC9] text-[#5C4E40] border-[#D3C6B0]'
                      : 'bg-white/[0.05] text-slate-400 border-white/[0.06]'
                }`}
              >
                {v.detector === 'kong' ? 'Kong' : v.detector === 'listening_model' ? 'Listen' : 'BP'}
              </span>
            ))}
          </div>
        </div>
      </button>
    )
  }

  return (
    <div className="fixed inset-0 z-50 flex">
      {/* Backdrop */}
      <div
        className={`fixed inset-0 backdrop-blur-sm transition-opacity ${
          isCream ? 'bg-[#26201A]/35' : 'bg-black/60'
        }`}
        onClick={onClose}
      />
      {/* Slide-over panel */}
      <aside
        className={`relative z-10 w-full max-w-[420px] h-full backdrop-blur-xl border-r shadow-2xl flex flex-col ${
          isCream
            ? 'bg-[#F8F4EB]/98 border-[#D6CBB8] text-[#26201A]'
            : 'bg-[#0D111B]/95 border-white/[0.08] text-slate-100'
        }`}
      >
        <div
          className={`flex items-center justify-between px-5 py-4 border-b ${
            isCream ? 'border-[#DFD5C3]' : 'border-white/[0.06]'
          }`}
        >
          <div className="flex items-center gap-2.5">
            <div
              className={`w-7 h-7 rounded-lg border flex items-center justify-center ${
                isCream
                  ? 'bg-[#4E0D1C]/10 border-[#4E0D1C]/25'
                  : 'bg-sky-500/15 border-sky-400/30'
              }`}
            >
              <Music className={`w-3.5 h-3.5 ${isCream ? 'text-[#4E0D1C]' : 'text-sky-400'}`} />
            </div>
            <div>
              <h2 className={`text-sm font-semibold ${isCream ? 'text-[#26201A]' : 'text-slate-100'}`}>
                Library & Transcribe
              </h2>
              <p className={`text-[11px] ${isCream ? 'text-[#7A6B5A]' : 'text-slate-400'}`}>
                {items.length} model transcriptions
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className={`p-1.5 rounded-lg transition-colors ${
              isCream
                ? 'text-[#6E6050] hover:text-[#26201A] hover:bg-[#EAE1CF]'
                : 'text-slate-400 hover:text-white hover:bg-white/[0.06]'
            }`}
            aria-label="Close library"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* YouTube transcribe box */}
        {canTranscribe && (
          <div
            className={`p-4 border-b ${
              isCream ? 'border-[#DFD5C3] bg-[#F2ECE0]/70' : 'border-white/[0.06] bg-white/[0.015]'
            }`}
          >
            <form onSubmit={handleSubmit} className="space-y-2.5">
              <label
                className={`flex items-center justify-between text-[11px] font-medium ${
                  isCream ? 'text-[#3D3328]' : 'text-slate-300'
                }`}
              >
                <span className="flex items-center gap-1.5">
                  <Link2 className={`w-3.5 h-3.5 ${isCream ? 'text-rose-700' : 'text-rose-400'}`} />
                  Transcribe any YouTube song
                </span>
                <span className={isCream ? 'text-[#7A6B5A]' : 'text-slate-500'}>
                  {DETECTOR_LABELS[defaultDetector] || defaultDetector}
                </span>
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={ytUrl}
                  onChange={(e) => setYtUrl(e.target.value)}
                  placeholder="Paste YouTube URL or 11-char ID…"
                  className={`flex-1 min-w-0 px-3 py-2 text-xs rounded-lg border focus:outline-none ${
                    isCream
                      ? 'bg-[#FFFDF9] border-[#D3C6B0] text-[#26201A] placeholder:text-[#9C8D7B] focus:border-[#B45309]'
                      : 'bg-[#090B10] border-white/[0.1] text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60'
                  }`}
                />
                <button
                  type="submit"
                  disabled={!ytUrl.trim() || submitting}
                  className={`px-3.5 py-2 rounded-lg text-xs font-semibold disabled:opacity-40 disabled:cursor-not-allowed transition-colors shrink-0 ${
                    isCream
                      ? 'bg-[#26201A] hover:bg-[#3B3229] text-[#FAF6EE]'
                      : 'bg-sky-500 hover:bg-sky-400 text-[#090B10]'
                  }`}
                >
                  {submitting ? 'Starting…' : 'Transcribe'}
                </button>
              </div>
              {submitErr && (
                <div className={`flex items-center gap-1.5 text-[11px] ${isCream ? 'text-rose-700' : 'text-rose-400'}`}>
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                  <span>{submitErr}</span>
                </div>
              )}
              {activeJob && (
                <div
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg border text-[11px] ${
                    isCream
                      ? 'bg-amber-700/10 border-amber-700/25 text-[#3D3328]'
                      : 'bg-sky-500/10 border-sky-400/20 text-sky-200'
                  }`}
                >
                  {activeJob.status.state === 'done' ? (
                    <CheckCircle2 className={`w-3.5 h-3.5 shrink-0 ${isCream ? 'text-emerald-700' : 'text-emerald-400'}`} />
                  ) : activeJob.status.state === 'failed' ? (
                    <AlertCircle className={`w-3.5 h-3.5 shrink-0 ${isCream ? 'text-rose-700' : 'text-rose-400'}`} />
                  ) : (
                    <Loader2 className={`w-3.5 h-3.5 animate-spin shrink-0 ${isCream ? 'text-amber-700' : 'text-sky-400'}`} />
                  )}
                  <span className="truncate">
                    {activeJob.status.state === 'failed'
                      ? activeJob.status.error || 'Failed'
                      : STAGE_LABELS[activeJob.status.stage || activeJob.status.state] ||
                        activeJob.status.state}
                  </span>
                </div>
              )}
            </form>
          </div>
        )}

        {/* Search */}
        <div className="px-4 pt-3 pb-2">
          <div className="relative">
            <Search
              className={`w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 ${
                isCream ? 'text-[#8C7D6B]' : 'text-slate-500'
              }`}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter songs…"
              className={`w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border focus:outline-none ${
                isCream
                  ? 'bg-[#EFE8DA]/75 border-[#D6CBB8] text-[#26201A] placeholder:text-[#9C8D7B] focus:border-[#B45309]'
                  : 'bg-white/[0.03] border-white/[0.07] text-slate-200 placeholder:text-slate-500 focus:border-white/[0.18]'
              }`}
            />
          </div>
        </div>

        {/* Song list */}
        <div className="flex-1 overflow-y-auto px-4 pb-6 space-y-5">
          {eyeTests.length > 0 && (
            <div className="space-y-2">
              <div
                className={`flex items-center gap-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider ${
                  isCream ? 'text-amber-800' : 'text-amber-300/80'
                }`}
              >
                <Sparkles className="w-3 h-3" />
                <span>Curveball Eye Tests (Untrained)</span>
              </div>
              <div className="space-y-1.5">{eyeTests.map(renderItem)}</div>
            </div>
          )}

          {librarySongs.length > 0 && (
            <div className="space-y-2">
              <div
                className={`px-1 text-[10px] font-semibold uppercase tracking-wider ${
                  isCream ? 'text-[#8C7D6B]' : 'text-slate-500'
                }`}
              >
                Songs & Demos
              </div>
              <div className="space-y-1.5">{librarySongs.map(renderItem)}</div>
            </div>
          )}

          {filtered.length === 0 && (
            <div className={`py-12 text-center text-xs ${isCream ? 'text-[#8C7D6B]' : 'text-slate-500'}`}>
              No matching transcriptions.
            </div>
          )}
        </div>
      </aside>
    </div>
  )
}
