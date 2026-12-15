import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronDown,
  SlidersHorizontal,
  Link2,
  FlipVertical2,
  Eye,
  Sparkles,
  Loader2,
  AlignJustify,
  LayoutGrid,
} from 'lucide-react'
import {
  LibraryItem,
  LibraryResponse,
  Transcription,
  DetectorId,
  JobStatus,
  LoopRange,
  StemMode,
  MarkedMoment,
  STRING_NAMES,
  STRING_COLORS,
  DETECTOR_LABELS,
  midiToName,
  formatTimePrecise,
} from './types'
import { FretboardEngine, ActiveNoteSummary, GuitarStyle, SheetTheme } from './engine/FretboardEngine'
import { HighwayEngine, HighwayHitResult } from './engine/HighwayEngine'
import { GuitarSynth } from './engine/GuitarSynth'
import { LibraryDrawer } from './components/LibraryDrawer'
import { TransportDock } from './components/TransportDock'
import { ChordSheetView } from './components/ChordSheetView'

export function App() {
  const [library, setLibrary] = useState<LibraryItem[]>([])
  const [canTranscribe, setCanTranscribe] = useState(false)
  const [defaultDetector, setDefaultDetector] = useState<DetectorId>('kong')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detector, setDetector] = useState<DetectorId>('kong')
  const [tx, setTx] = useState<Transcription | null>(null)
  const [loadingTx, setLoadingTx] = useState(false)

  // Drawers & popovers
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [activeJob, setActiveJob] = useState<{ id: string; status: JobStatus } | null>(null)

  // Display options
  const [showAllNotes, setShowAllNotes] = useState(true)
  const [showUpcoming, setShowUpcoming] = useState(true)
  const [showNoteNames, setShowNoteNames] = useState(true)
  const [showChordShape, setShowChordShape] = useState(true)
  const [mirrorStrings, setMirrorStrings] = useState(false)
  const [pixelsPerSecond, setPixelsPerSecond] = useState(165)
  const [guitarStyle, setGuitarStyle] = useState<GuitarStyle>('lespaul')
  const [theme, setTheme] = useState<SheetTheme>('cream')
  const [bottomView, setBottomView] = useState<'tab' | 'sheet'>('tab')
  const [hoveredNote, setHoveredNote] = useState<HighwayHitResult | null>(null)

  // Audio stem isolation & WebAudio Tab Synth
  const [stemMode, setStemMode] = useState<StemMode>('mix')
  const [synthEnabled, setSynthEnabled] = useState(false)
  const [soloSynth, setSoloSynth] = useState(false)

  // Marked moments (persisted per song in localStorage)
  const [markedMoments, setMarkedMoments] = useState<MarkedMoment[]>([])

  // Playback HUD state (throttled ~12Hz so React never slows down the 60/120fps canvases)
  const [playing, setPlaying] = useState(false)
  const [hudTime, setHudTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [speed, setSpeed] = useState(1.0)
  const [volume, setVolume] = useState(0.9)
  const [muted, setMuted] = useState(false)
  const [syncOffsetMs, setSyncOffsetMs] = useState(0)
  const [loop, setLoop] = useState<LoopRange | null>(null)
  const [activeNotes, setActiveNotes] = useState<ActiveNoteSummary[]>([])
  const [currentChord, setCurrentChord] = useState<string>('')
  const [currentSection, setCurrentSection] = useState<string>('')

  // Refs for zero-overhead 60/120fps rendering & interpolated audio clock
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const fbCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const hwCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const fbEngineRef = useRef<FretboardEngine | null>(null)
  const hwEngineRef = useRef<HighwayEngine | null>(null)
  const synthRef = useRef<GuitarSynth | null>(null)

  // Smooth audio clock anchor: interpolates between coarse HTMLAudio currentTime ticks
  const clockRef = useRef({
    anchorSongT: 0,
    anchorPerfMs: 0,
    lastRawAudioT: -1,
    renderedT: 0,
  })
  const syncOffsetRef = useRef(0)
  const loopRef = useRef<LoopRange | null>(null)
  const txRef = useRef<Transcription | null>(null)
  const showAllNotesRef = useRef(true)
  const synthEnabledRef = useRef(false)
  const draggingHwRef = useRef(false)

  useEffect(() => {
    const synth = new GuitarSynth()
    synthRef.current = synth
    return () => {
      synth.dispose()
      synthRef.current = null
    }
  }, [])

  useEffect(() => {
    showAllNotesRef.current = showAllNotes
  }, [showAllNotes])

  useEffect(() => {
    synthEnabledRef.current = synthEnabled
    if (!synthEnabled) synthRef.current?.stopAll()
  }, [synthEnabled])

  // Keep native audio mute synchronized with user mute OR Solo Synth
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.muted = muted || (synthEnabled && soloSynth)
    }
  }, [muted, synthEnabled, soloSynth])

  // Clear paused highway tooltip when playback resumes or view switches
  useEffect(() => {
    if (playing || bottomView !== 'tab') {
      setHoveredNote(null)
    }
  }, [playing, bottomView])

  // Redraw highway immediately when switching back to Tab view
  useEffect(() => {
    if (bottomView === 'tab') {
      const cv = hwCanvasRef.current
      if (cv && hwEngineRef.current) {
        const r = cv.getBoundingClientRect()
        if (r.width > 0 && r.height > 0) {
          hwEngineRef.current.resize(r.width, r.height)
        }
        hwEngineRef.current.draw(clockRef.current.renderedT)
      }
    }
  }, [bottomView])

  // Load persisted Marked Moments whenever selected song changes
  useEffect(() => {
    if (!selectedId) {
      setMarkedMoments([])
      return
    }
    try {
      const raw = window.localStorage.getItem(`tutortab.marks.${selectedId}`)
      const parsed = raw ? JSON.parse(raw) : []
      if (Array.isArray(parsed)) {
        setMarkedMoments(
          parsed.filter(
            (m): m is MarkedMoment =>
              m && typeof m.id === 'string' && typeof m.t === 'number' && typeof m.label === 'string'
          )
        )
      } else {
        setMarkedMoments([])
      }
    } catch {
      setMarkedMoments([])
    }
  }, [selectedId])

  useEffect(() => {
    syncOffsetRef.current = syncOffsetMs
  }, [syncOffsetMs])

  useEffect(() => {
    loopRef.current = loop
    hwEngineRef.current?.setLoop(loop)
  }, [loop])

  useEffect(() => {
    txRef.current = tx
  }, [tx])

  // Load library from local server (falls back to static ./library.json for public demo hosting)
  const staticModeRef = useRef(false)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [showVideo, setShowVideo] = useState(true)
  const fetchLibrary = useCallback(async (selectAfter?: string) => {
    let res = await fetch('/api/library').catch(() => null)
    if (!res || !res.ok) {
      res = await fetch('./library.json').catch(() => null)
      if (!res || !res.ok) return
      staticModeRef.current = true
    }
    const data: LibraryResponse = await res.json()
    setLibrary(data.items || [])
    setCanTranscribe(Boolean(data.transcribe))
    setDefaultDetector(data.default_detector || 'kong')

    if (selectAfter) {
      setSelectedId(selectAfter)
      return
    }
    setSelectedId((prev) => {
      if (prev && data.items.some((x) => x.id === prev)) return prev
      // Prefer Matheus's synced video demo or curveball on first load
      const preferred =
        data.items.find((x) => x.has_video) ||
        data.items.find((x) => x.id === 'matheus_curveball') ||
        data.items.find((x) => x.id === 'Q_L-0Ryhmic') ||
        data.items[0]
      return preferred ? preferred.id : null
    })
  }, [])

  useEffect(() => {
    fetchLibrary()
  }, [fetchLibrary])

  const selectedItem = useMemo(
    () => library.find((x) => x.id === selectedId) || null,
    [library, selectedId]
  )

  // Pick best available detector whenever song changes
  useEffect(() => {
    if (!selectedItem) return
    const hasCurrent = selectedItem.variants.some((v) => v.detector === detector)
    if (!hasCurrent) {
      const best =
        selectedItem.variants.find((v) => v.detector === 'kong')?.detector ||
        selectedItem.default ||
        selectedItem.variants[0]?.detector
      if (best) setDetector(best)
    }
  }, [selectedItem, detector])

  // Load transcription JSON + audio whenever (selectedId, detector) changes
  useEffect(() => {
    if (!selectedItem) return
    const variant =
      selectedItem.variants.find((v) => v.detector === detector) || selectedItem.variants[0]
    if (!variant) return

    let cancelled = false
    setLoadingTx(true)

    const txUrl = staticModeRef.current
      ? './' + variant.url.replace(/^\.?\//, '')
      : '/' + variant.url.replace(/^\//, '')
    fetch(txUrl)
      .then((r) => r.json())
      .then((data: Transcription) => {
        if (cancelled) return
        // Ensure notes are sorted by onset time for binary search
        const notes = (data.notes || []).slice().sort((a, b) => a.t - b.t)
        const rawNotes = (data.raw_notes || data.notes || []).slice().sort((a, b) => a.t - b.t)
        const normalized: Transcription = { ...data, notes, raw_notes: rawNotes }
        setTx(normalized)
        setDuration(data.duration || selectedItem.duration || 0)
        setLoop(null)
        setLoadingTx(false)

        const notesForView = showAllNotes ? rawNotes : notes
        fbEngineRef.current?.setData(notesForView, data.bars || [])
        hwEngineRef.current?.setData(notesForView, data.bars || [], data.sections || [], data.chords || [])
        fbEngineRef.current?.draw(0)
        hwEngineRef.current?.draw(0)
      })
      .catch(() => {
        if (!cancelled) setLoadingTx(false)
      })

    // Load audio element
    const audio = audioRef.current
    if (audio) {
      const wasSameSrc = audio.dataset.vid === selectedItem.id
      if (!wasSameSrc) {
        audio.pause()
        synthRef.current?.stopAll()
        setPlaying(false)
        setStemMode('mix')
        audio.src = staticModeRef.current
          ? `./audio/${encodeURIComponent(selectedItem.id)}.m4a`
          : `/audio/${encodeURIComponent(selectedItem.id)}`
        audio.dataset.vid = selectedItem.id
        audio.currentTime = 0
        audio.playbackRate = speed
        ;(audio as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true
        clockRef.current = { anchorSongT: 0, anchorPerfMs: performance.now(), lastRawAudioT: 0, renderedT: 0 }
        setHudTime(0)
      }
    }

    return () => {
      cancelled = true
    }
  }, [selectedItem, detector])

  // Sync display options into both Canvas engines
  useEffect(() => {
    fbEngineRef.current?.setOptions({
      showAllNotes,
      showUpcoming,
      mirrorStrings,
      showNoteNames,
      showChordShape,
      guitarStyle,
      theme,
    })
    hwEngineRef.current?.setOptions({
      showAllNotes,
      mirrorStrings,
      pixelsPerSecond,
      theme,
    })
    if (tx) {
      const list = showAllNotes ? tx.raw_notes || tx.notes : tx.notes
      fbEngineRef.current?.setData(list, tx.bars || [])
      hwEngineRef.current?.setData(list, tx.bars || [], tx.sections || [], tx.chords || [])
    }
    const t = clockRef.current.renderedT
    fbEngineRef.current?.draw(t)
    hwEngineRef.current?.draw(t)
  }, [showAllNotes, showUpcoming, mirrorStrings, showNoteNames, showChordShape, pixelsPerSecond, guitarStyle, theme, tx])

  // Mount Canvas engines & ResizeObservers
  useEffect(() => {
    const fbCv = fbCanvasRef.current
    const hwCv = hwCanvasRef.current
    if (!fbCv || !hwCv) return

    const fb = new FretboardEngine(fbCv)
    const hw = new HighwayEngine(hwCv)
    fbEngineRef.current = fb
    hwEngineRef.current = hw

    const roFb = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect
      if (r && r.width > 0 && r.height > 0) {
        fb.resize(r.width, r.height)
        fb.draw(clockRef.current.renderedT)
      }
    })
    const roHw = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect
      if (r && r.width > 0 && r.height > 0) {
        hw.resize(r.width, r.height)
        hw.draw(clockRef.current.renderedT)
      }
    })
    roFb.observe(fbCv)
    roHw.observe(hwCv)

    return () => {
      roFb.disconnect()
      roHw.disconnect()
    }
  }, [])

  // Dedicated 60/120fps master render loop (ZERO React re-renders per frame!)
  useEffect(() => {
    let rafId = 0
    let lastHudMs = 0
    let lastActiveKey = ''
    let lastChord = ''
    let lastSec = ''

    const frame = (nowMs: number) => {
      const audio = audioRef.current
      const clk = clockRef.current
      const prevDisplayT = clk.renderedT
      let songT = clk.renderedT
      let isPlayingNow = false

      if (audio) {
        const rawT = audio.currentTime
        if (!audio.paused && !audio.ended) {
          isPlayingNow = true
          // Re-anchor whenever HTMLAudio advances its internal clock or drifts > 35ms
          const expected = clk.anchorSongT + ((nowMs - clk.anchorPerfMs) / 1000) * audio.playbackRate
          if (rawT !== clk.lastRawAudioT) {
            clk.lastRawAudioT = rawT
            if (Math.abs(rawT - expected) > 0.035) {
              clk.anchorSongT = rawT
              clk.anchorPerfMs = nowMs
            } else {
              // Gentle phase-locked smoothing (eliminates stair-stepping jitter)
              clk.anchorSongT = expected + (rawT - expected) * 0.25
              clk.anchorPerfMs = nowMs
            }
          }
          songT = clk.anchorSongT + ((nowMs - clk.anchorPerfMs) / 1000) * audio.playbackRate

          // Seamless A-B loop wrap
          const lp = loopRef.current
          if (lp && lp.enabled && lp.b > lp.a + 0.15 && songT >= lp.b) {
            audio.currentTime = lp.a
            clk.anchorSongT = lp.a
            clk.anchorPerfMs = nowMs
            clk.lastRawAudioT = lp.a
            songT = lp.a
            synthRef.current?.stopAll()
          }
        } else {
          songT = rawT
          clk.anchorSongT = rawT
          clk.anchorPerfMs = nowMs
          clk.lastRawAudioT = rawT
        }
      }

      const displayT = Math.max(0, songT + syncOffsetRef.current / 1000)
      clk.renderedT = displayT

      // Zero-overhead WebAudio synth note triggering right at the playhead
      if (isPlayingNow && synthEnabledRef.current && txRef.current && synthRef.current) {
        const curTx = txRef.current
        const notesForSynth = showAllNotesRef.current ? curTx.raw_notes || curTx.notes : curTx.notes
        synthRef.current.triggerWindow(
          notesForSynth,
          prevDisplayT,
          displayT,
          showAllNotesRef.current,
          audio?.playbackRate || 1
        )
      }

      const active = fbEngineRef.current?.draw(displayT) || []
      hwEngineRef.current?.draw(displayT)

      // Keep synced PiP video locked to master audio clock
      const vidEl = videoRef.current
      if (vidEl && vidEl.readyState >= 1) {
        const isPlaying = Boolean(audio && !audio.paused && !audio.ended)
        if (isPlaying && vidEl.paused) {
          vidEl.playbackRate = audio?.playbackRate || 1
          vidEl.currentTime = songT
          vidEl.play().catch(() => {})
        } else if (!isPlaying && !vidEl.paused) {
          vidEl.pause()
        } else if (Math.abs(vidEl.currentTime - songT) > 0.14) {
          vidEl.currentTime = songT
        }
      }

      // Throttled HUD update (~12Hz)
      if (nowMs - lastHudMs >= 80) {
        lastHudMs = nowMs
        setHudTime(songT)

        const key = active.map((a) => `${a.string}:${a.fret}`).join(',')
        if (key !== lastActiveKey) {
          lastActiveKey = key
          setActiveNotes(active)
        }

        const curTx = txRef.current
        if (curTx) {
          let chName = ''
          for (let i = 0; i < curTx.chords.length; i++) {
            const c = curTx.chords[i]
            if (c.t <= displayT && displayT < c.t_end) {
              chName = c.name !== 'N.C.' ? c.name : ''
              break
            }
          }
          if (chName !== lastChord) {
            lastChord = chName
            setCurrentChord(chName)
          }
          let secName = ''
          for (let i = 0; i < curTx.sections.length; i++) {
            const s = curTx.sections[i]
            if (s.t <= displayT && displayT < s.t_end) {
              secName = s.label
              break
            }
          }
          if (secName !== lastSec) {
            lastSec = secName
            setCurrentSection(secName)
          }
        }
      }

      rafId = requestAnimationFrame(frame)
    }

    rafId = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(rafId)
  }, [])

  // Playback handlers
  const togglePlay = useCallback(() => {
    const audio = audioRef.current
    if (!audio) return
    if (audio.paused) {
      if (synthEnabledRef.current) synthRef.current?.ensureStarted()
      audio.playbackRate = speed
      ;(audio as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true
      audio.play().catch(() => {})
    } else {
      audio.pause()
      synthRef.current?.stopAll()
    }
  }, [speed])

  const seekTo = useCallback((t: number) => {
    const audio = audioRef.current
    if (!audio) return
    const clamped = Math.max(0, Math.min(duration || 9999, t))
    synthRef.current?.stopAll()
    audio.currentTime = clamped
    if (videoRef.current) videoRef.current.currentTime = clamped
    clockRef.current = {
      anchorSongT: clamped,
      anchorPerfMs: performance.now(),
      lastRawAudioT: clamped,
      renderedT: clamped,
    }
    setHudTime(clamped)
  }, [duration])

  // Seamless stem switch preserving exact currentTime, playing state, and playbackRate
  const handleStemModeChange = useCallback(
    (nextMode: StemMode) => {
      if (!selectedItem || nextMode === stemMode) return
      const audio = audioRef.current
      setStemMode(nextMode)
      if (!audio) return

      const targetTime = audio.currentTime || clockRef.current.renderedT
      const wasPlaying = !audio.paused && !audio.ended
      const rate = speed
      const nextSrc =
        nextMode === 'mix'
          ? `/audio/${encodeURIComponent(selectedItem.id)}`
          : `/stem/${encodeURIComponent(selectedItem.id)}/${encodeURIComponent(nextMode)}`

      synthRef.current?.stopAll()
      const restore = () => {
        audio.removeEventListener('loadedmetadata', restore)
        try {
          audio.currentTime = Math.min(targetTime, Number.isFinite(audio.duration) ? audio.duration : targetTime)
        } catch {
          // ignore if seekable not ready
        }
        audio.playbackRate = rate
        ;(audio as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true
        clockRef.current = {
          anchorSongT: targetTime,
          anchorPerfMs: performance.now(),
          lastRawAudioT: targetTime,
          renderedT: targetTime,
        }
        if (wasPlaying) {
          audio.play().catch(() => {})
        }
      }
      audio.addEventListener('loadedmetadata', restore)
      audio.src = nextSrc
      audio.load()
    },
    [selectedItem, stemMode, speed]
  )

  const handleToggleSynth = useCallback(() => {
    setSynthEnabled((prev) => {
      const next = !prev
      if (next) {
        synthRef.current?.ensureStarted()
      } else {
        setSoloSynth(false)
        synthRef.current?.stopAll()
      }
      return next
    })
  }, [])

  const handleToggleSoloSynth = useCallback(() => {
    setSoloSynth((prev) => !prev)
  }, [])

  const handleLoopSection = useCallback(
    (a: number, b: number) => {
      setLoop((prev) => {
        if (
          prev &&
          prev.enabled &&
          Math.abs(prev.a - a) < 0.25 &&
          Math.abs(prev.b - b) < 0.25
        ) {
          return { ...prev, enabled: false }
        }
        return { a, b, enabled: true }
      })
      seekTo(a)
    },
    [seekTo]
  )

  const persistMarks = useCallback(
    (next: MarkedMoment[]) => {
      if (!selectedId) return
      try {
        window.localStorage.setItem(`tutortab.marks.${selectedId}`, JSON.stringify(next))
      } catch {
        // ignore storage quota errors
      }
    },
    [selectedId]
  )

  const handleAddMark = useCallback(() => {
    if (!selectedId) return
    const t = Math.max(0, clockRef.current.renderedT)
    setMarkedMoments((prev) => {
      if (prev.some((m) => Math.abs(m.t - t) < 0.3)) return prev
      const next = [
        ...prev,
        { id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`, t, label: `Mark ${prev.length + 1}` },
      ].sort((a, b) => a.t - b.t)
      persistMarks(next)
      return next
    })
  }, [selectedId, persistMarks])

  const handleRemoveMark = useCallback(
    (id: string) => {
      setMarkedMoments((prev) => {
        const next = prev.filter((m) => m.id !== id)
        persistMarks(next)
        return next
      })
    },
    [persistMarks]
  )

  const handleSpeedChange = useCallback((newSpeed: number) => {
    setSpeed(newSpeed)
    const audio = audioRef.current
    if (audio) {
      const now = performance.now()
      clockRef.current.anchorSongT = audio.currentTime
      clockRef.current.anchorPerfMs = now
      audio.playbackRate = newSpeed
      ;(audio as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true
    }
  }, [])

  const handleVolumeChange = useCallback((v: number) => {
    setVolume(v)
    setMuted(v === 0)
    synthRef.current?.setVolume(Math.max(0.15, v * 0.7))
    if (audioRef.current) {
      audioRef.current.volume = v
      audioRef.current.muted = v === 0 || (synthEnabledRef.current && soloSynth)
    }
  }, [soloSynth])

  const handleToggleMute = useCallback(() => {
    setMuted((m) => {
      const next = !m
      if (audioRef.current) audioRef.current.muted = next || (synthEnabledRef.current && soloSynth)
      return next
    })
  }, [soloSynth])

  const handleToggleLoop = useCallback(() => {
    setLoop((prev) => {
      if (prev) return { ...prev, enabled: !prev.enabled }
      const a = Math.max(0, clockRef.current.renderedT)
      const b = Math.min(duration || a + 8, a + 8)
      return { a, b, enabled: true }
    })
  }, [duration])

  const handleSetLoopPoint = useCallback((which: 'a' | 'b') => {
    const t = clockRef.current.renderedT
    setLoop((prev) => {
      if (!prev) {
        return which === 'a'
          ? { a: t, b: Math.min(duration || t + 8, t + 8), enabled: true }
          : { a: Math.max(0, t - 8), b: t, enabled: true }
      }
      if (which === 'a') {
        return { a: t, b: Math.max(t + 0.5, prev.b), enabled: true }
      }
      return { a: Math.min(prev.a, Math.max(0, t - 0.5)), b: t, enabled: true }
    })
  }, [duration])

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (e.code === 'Space') {
        e.preventDefault()
        togglePlay()
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        seekTo(clockRef.current.renderedT - 5)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        seekTo(clockRef.current.renderedT + 5)
      } else if (e.key === 'l' || e.key === 'L') {
        handleToggleLoop()
      } else if (e.key === 'm' || e.key === 'M') {
        handleAddMark()
      } else if (e.key === 'f' || e.key === 'F') {
        setMirrorStrings((v) => !v)
      } else if (e.key === 'k' || e.key === 'K') {
        setDrawerOpen((v) => !v)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [togglePlay, seekTo, handleToggleLoop, handleAddMark])

  // YouTube transcribe submit + polling
  const handleStartTranscribe = useCallback(
    async (url: string) => {
      const res = await fetch('/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, detector: defaultDetector }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Could not start transcription')
      const key: string = data.key || `${data.video_id || data.id}.${defaultDetector}`
      const vid = key.split('.')[0]
      setActiveJob({ id: vid, status: data })

      const poll = async () => {
        try {
          const jr = await fetch(`/api/jobs/${encodeURIComponent(key)}`)
          if (!jr.ok) return
          const st: JobStatus = await jr.json()
          setActiveJob({ id: vid, status: st })
          if (st.state === 'done') {
            await fetchLibrary(vid)
            setDrawerOpen(false)
            setTimeout(() => setActiveJob(null), 2500)
          } else if (st.state !== 'failed') {
            setTimeout(poll, 1500)
          }
        } catch {
          setTimeout(poll, 2500)
        }
      }
      if (data.state === 'done') {
        await fetchLibrary(vid)
        setDrawerOpen(false)
      } else {
        setTimeout(poll, 1200)
      }
    },
    [defaultDetector, fetchLibrary]
  )

  const isCream = theme === 'cream'

  return (
    <div
      className={`h-[100dvh] w-screen flex flex-col overflow-hidden select-none transition-colors ${
        isCream ? 'bg-[#EFE8DA] text-[#26201A]' : 'bg-[#090B10] text-slate-100'
      }`}
    >
      {/* Hidden native audio element */}
      <audio
        ref={audioRef}
        preload="auto"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration
          if (Number.isFinite(d) && d > 0) setDuration(d)
        }}
      />

      {/* Minimal 52px Studio Top Bar */}
      <header
        className={`h-[52px] shrink-0 px-4 border-b backdrop-blur-md flex items-center justify-between gap-3 z-20 ${
          isCream
            ? 'border-[#D9CEBC] bg-[#F8F4EB]/90'
            : 'border-white/[0.06] bg-[#0B0E15]/90'
        }`}
      >
        {/* Left: Brand + Song Picker Pill */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 shrink-0">
            <div
              className={`w-6 h-6 rounded-lg flex items-center justify-center ${
                isCream
                  ? 'bg-[#4E0D1C] text-[#F8F4EB] shadow-sm'
                  : 'bg-gradient-to-br from-sky-400 to-emerald-400 text-[#090B10]'
              }`}
            >
              <span className="text-[11px] font-black tracking-tighter">TT</span>
            </div>
            <span
              className={`text-sm font-bold tracking-tight hidden sm:inline ${
                isCream ? 'text-[#26201A]' : 'text-white'
              }`}
            >
              TutorTab
            </span>
          </div>

          <div className={`h-4 w-px hidden sm:block ${isCream ? 'bg-[#D6CBB8]' : 'bg-white/[0.08]'}`} />

          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-xl border transition-colors min-w-0 max-w-[300px] ${
              isCream
                ? 'bg-[#EFE8DA] hover:bg-[#E7DEC9] border-[#D6CBB8] text-[#26201A]'
                : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/[0.08] text-slate-100'
            }`}
          >
            <span className="text-xs font-semibold truncate">
              {selectedItem ? selectedItem.title : 'Select a song…'}
            </span>
            {loadingTx ? (
              <Loader2 className="w-3.5 h-3.5 text-amber-600 animate-spin shrink-0" />
            ) : (
              <ChevronDown className={`w-3.5 h-3.5 shrink-0 ${isCream ? 'text-[#6E6050]' : 'text-slate-400'}`} />
            )}
          </button>
        </div>

        {/* Center: Guitar Swap Toggle (Les Paul / Acoustic) + Live Chord/Notes */}
        <div className="flex items-center gap-2.5">
          <div
            className={`flex items-center p-0.5 rounded-xl border ${
              isCream ? 'bg-[#E8DFCE] border-[#D3C6B0]' : 'bg-white/[0.04] border-white/[0.08]'
            }`}
          >
            <button
              type="button"
              onClick={() => setGuitarStyle('lespaul')}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-all ${
                guitarStyle === 'lespaul'
                  ? isCream
                    ? 'bg-[#4E0D1C] text-[#FAF6EE] shadow-sm'
                    : 'bg-[#6F172B] text-white'
                  : isCream
                    ? 'text-[#5C4E40] hover:text-[#26201A]'
                    : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-[#8B1E38] ring-1 ring-white/50" />
              <span>Les Paul</span>
            </button>
            <button
              type="button"
              onClick={() => setGuitarStyle('acoustic')}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-all ${
                guitarStyle === 'acoustic'
                  ? isCream
                    ? 'bg-[#1A1B1E] text-[#FAF6EE] shadow-sm'
                    : 'bg-slate-200 text-[#090B10]'
                  : isCream
                    ? 'text-[#5C4E40] hover:text-[#26201A]'
                    : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-[#1C1D20] ring-1 ring-white/60" />
              <span>Acoustic</span>
            </button>
          </div>

          <div
            className={`hidden xl:flex items-center gap-2 px-3 py-1 rounded-full border ${
              isCream ? 'bg-[#F4EEE2] border-[#D9CEBC]' : 'bg-white/[0.03] border-white/[0.06]'
            }`}
          >
            {currentSection && (
              <span className={`text-[11px] font-medium ${isCream ? 'text-[#6E6050]' : 'text-slate-400'}`}>
                {currentSection}
              </span>
            )}
            {currentChord && (
              <span
                className={`px-2 py-0.5 rounded-full text-xs font-bold border ${
                  isCream
                    ? 'bg-amber-700/10 border-amber-700/25 text-amber-900'
                    : 'bg-sky-500/15 border-sky-400/30 text-sky-200'
                }`}
              >
                {currentChord}
              </span>
            )}
            <div className="flex items-center gap-1.5 min-w-[96px] justify-center font-mono-tabular text-[11px]">
              {activeNotes.length > 0 ? (
                activeNotes.slice(0, 5).map((n, i) => (
                  <span
                    key={`${n.string}-${n.fret}-${i}`}
                    style={{ color: STRING_COLORS[n.string - 1] }}
                    className="font-bold"
                  >
                    {STRING_NAMES[n.string - 1]}·{n.fret}
                  </span>
                ))
              ) : (
                <span className={isCream ? 'text-[#A69884]' : 'text-slate-600'}>—</span>
              )}
            </div>
          </div>
        </div>

        {/* Right: Detector Pill Switcher + YouTube + Settings */}
        <div className="flex items-center gap-2 shrink-0">
          {selectedItem && selectedItem.variants.length > 1 && (
            <div
              className={`hidden lg:flex items-center p-0.5 rounded-xl border ${
                isCream ? 'bg-[#E8DFCE] border-[#D3C6B0]' : 'bg-white/[0.04] border-white/[0.07]'
              }`}
            >
              {(['kong', 'listening_model', 'basic_pitch'] as DetectorId[])
                .filter((d) => selectedItem.variants.some((v) => v.detector === d))
                .map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setDetector(d)}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all ${
                      detector === d
                        ? isCream
                          ? 'bg-[#26201A] text-[#FAF6EE]'
                          : 'bg-sky-400/20 text-sky-200 border border-sky-400/30'
                        : isCream
                          ? 'text-[#5C4E40] hover:text-[#26201A]'
                          : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {d === 'kong' ? 'Kong' : d === 'listening_model' ? 'Listening' : 'Basic Pitch'}
                  </button>
                ))}
            </div>
          )}

          {canTranscribe && (
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-xs font-medium transition-colors ${
                isCream
                  ? 'bg-[#EFE8DA] hover:bg-[#E7DEC9] border-[#D6CBB8] text-[#26201A]'
                  : 'bg-white/[0.05] hover:bg-white/[0.1] border-white/[0.08] text-slate-200'
              }`}
            >
              <Link2 className="w-3.5 h-3.5 text-rose-600" />
              <span className="hidden sm:inline">YouTube</span>
            </button>
          )}

          <div className="relative">
            <button
              type="button"
              onClick={() => setSettingsOpen((v) => !v)}
              className={`p-2 rounded-xl border transition-colors ${
                settingsOpen
                  ? isCream
                    ? 'bg-[#26201A] border-[#26201A] text-[#FAF6EE]'
                    : 'bg-sky-500/15 border-sky-400/40 text-sky-200'
                  : isCream
                    ? 'bg-[#EFE8DA] hover:bg-[#E7DEC9] border-[#D6CBB8] text-[#3E352B]'
                    : 'bg-white/[0.04] hover:bg-white/[0.08] border-white/[0.08] text-slate-300'
              }`}
              title="Display settings"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
            </button>

            {settingsOpen && (
              <div
                className={`absolute right-0 mt-2 w-64 rounded-2xl backdrop-blur-xl border shadow-2xl p-3.5 space-y-3 z-40 ${
                  isCream
                    ? 'bg-[#F8F4EB]/98 border-[#D3C6B0] text-[#26201A]'
                    : 'bg-[#111622]/95 border-white/[0.1] text-slate-200'
                }`}
              >
                <div className={`text-[11px] font-semibold uppercase tracking-wider ${isCream ? 'text-[#7A6B5A]' : 'text-slate-400'}`}>
                  Sheet & Guitar
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span>Paper Theme</span>
                  <div className="flex gap-1">
                    <button
                      type="button"
                      onClick={() => setTheme('cream')}
                      className={`px-2 py-0.5 rounded text-[11px] font-medium border ${
                        isCream ? 'bg-[#26201A] text-[#FAF6EE] border-[#26201A]' : 'border-white/15 text-slate-400'
                      }`}
                    >
                      Cream
                    </button>
                    <button
                      type="button"
                      onClick={() => setTheme('dark')}
                      className={`px-2 py-0.5 rounded text-[11px] font-medium border ${
                        !isCream ? 'bg-sky-400 text-[#090B10] border-sky-400' : 'border-[#D3C6B0] text-[#5C4E40]'
                      }`}
                    >
                      Dark
                    </button>
                  </div>
                </div>
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <span>All detected notes</span>
                  <input
                    type="checkbox"
                    checked={showAllNotes}
                    onChange={(e) => setShowAllNotes(e.target.checked)}
                    className="accent-amber-700"
                  />
                </label>
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <span>Preview upcoming notes</span>
                  <input
                    type="checkbox"
                    checked={showUpcoming}
                    onChange={(e) => setShowUpcoming(e.target.checked)}
                    className="accent-amber-700"
                  />
                </label>
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <span>Show pitch names on dots</span>
                  <input
                    type="checkbox"
                    checked={showNoteNames}
                    onChange={(e) => setShowNoteNames(e.target.checked)}
                    className="accent-amber-700"
                  />
                </label>
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <span>Mirror string order (E on top)</span>
                  <input
                    type="checkbox"
                    checked={mirrorStrings}
                    onChange={(e) => setMirrorStrings(e.target.checked)}
                    className="accent-amber-700"
                  />
                </label>
                {selectedItem && (
                  <div className={`pt-2 border-t text-[10px] font-mono-tabular ${isCream ? 'border-[#DDD3C1] text-[#7A6B5A]' : 'border-white/[0.06] text-slate-500'}`}>
                    Model: {DETECTOR_LABELS[detector] || detector} · {tx?.notes.length || 0} notes
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Full-Bleed Centerpiece Stage */}
      <main className="flex-1 min-h-0 flex flex-col gap-2.5 p-3">
        {/* Top Stage: Full Real Guitar (Les Paul / Acoustic) on Cream Sheet */}
        <section
          className={`relative flex-[54] min-h-[250px] rounded-2xl border overflow-hidden flex flex-col ${
            isCream
              ? 'bg-[#F6F1E7] border-[#D9CEBC] shadow-[0_6px_28px_-12px_rgba(45,32,18,0.18)]'
              : 'bg-[#0C1018] border-white/[0.07]'
          }`}
        >
          {/* Subtle floating corner pills */}
          <div className="absolute top-2.5 right-3 z-10 flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setShowChordShape((v) => !v)}
              title="Show steady held chord shape on the neck"
              className={`px-2 py-0.5 rounded-full text-[10px] font-medium border backdrop-blur-md transition-colors flex items-center gap-1 ${
                showChordShape
                  ? isCream
                    ? 'bg-amber-800/90 border-amber-900 text-[#FAF6EE]'
                    : 'bg-amber-400/20 border-amber-400/35 text-amber-200'
                  : isCream
                    ? 'bg-[#F8F4EB]/85 border-[#D3C6B0] text-[#5C4E40]'
                    : 'bg-[#090B10]/70 border-white/[0.08] text-slate-400'
              }`}
            >
              Hold shape
            </button>
            <button
              type="button"
              onClick={() => setShowAllNotes((v) => !v)}
              className={`px-2 py-0.5 rounded-full text-[10px] font-medium border backdrop-blur-md transition-colors flex items-center gap-1 ${
                showAllNotes
                  ? isCream
                    ? 'bg-[#26201A]/90 border-[#26201A] text-[#FAF6EE]'
                    : 'bg-sky-500/15 border-sky-400/30 text-sky-200'
                  : isCream
                    ? 'bg-[#F8F4EB]/85 border-[#D3C6B0] text-[#5C4E40]'
                    : 'bg-[#090B10]/70 border-white/[0.08] text-slate-400'
              }`}
            >
              <Sparkles className="w-2.5 h-2.5" />
              {showAllNotes ? 'All notes' : 'Lead + chords'}
            </button>
            <button
              type="button"
              onClick={() => setShowUpcoming((v) => !v)}
              className={`px-2 py-0.5 rounded-full text-[10px] font-medium border backdrop-blur-md transition-colors flex items-center gap-1 ${
                showUpcoming
                  ? isCream
                    ? 'bg-[#F8F4EB]/90 border-[#C5B69D] text-[#26201A]'
                    : 'bg-white/[0.08] border-white/[0.14] text-slate-200'
                  : isCream
                    ? 'bg-[#F8F4EB]/60 border-[#DDD3C1] text-[#8C7D6B]'
                    : 'bg-[#090B10]/70 border-white/[0.08] text-slate-500'
              }`}
            >
              <Eye className="w-2.5 h-2.5" />
              Next
            </button>
            <button
              type="button"
              onClick={() => setMirrorStrings((v) => !v)}
              title="Flip string orientation (F)"
              className={`px-2 py-0.5 rounded-full text-[10px] font-medium border backdrop-blur-md transition-colors flex items-center gap-1 ${
                mirrorStrings
                  ? 'bg-amber-700/15 border-amber-700/35 text-amber-900'
                  : isCream
                    ? 'bg-[#F8F4EB]/85 border-[#D3C6B0] text-[#5C4E40]'
                    : 'bg-[#090B10]/70 border-white/[0.08] text-slate-400'
              }`}
            >
              <FlipVertical2 className="w-2.5 h-2.5" />
              {mirrorStrings ? 'E→e' : 'e→E'}
            </button>
          </div>

          <canvas ref={fbCanvasRef} className="w-full h-full block" />
        </section>

        {/* Bottom Stage: Hybrid Tab Highway / Editorial Chord Sheet */}
        <section
          className={`relative flex-[46] min-h-[200px] rounded-2xl border overflow-hidden ${
            isCream
              ? 'bg-[#F6F1E7] border-[#D9CEBC] shadow-[0_6px_24px_-12px_rgba(45,32,18,0.14)]'
              : 'bg-[#0C1018] border-white/[0.07]'
          }`}
        >
          {/* Top-right Hybrid View Toggle (Tab | Sheet) */}
          <div
            className={`absolute top-2 right-3 z-20 flex items-center p-0.5 rounded-xl border backdrop-blur-md ${
              isCream
                ? 'bg-[#F8F4EB]/92 border-[#D3C6B0] shadow-sm'
                : 'bg-[#0C1018]/90 border-white/[0.1]'
            }`}
          >
            <button
              type="button"
              onClick={() => setBottomView('tab')}
              className={`flex items-center gap-1 px-2.5 py-0.5 rounded-lg text-[10.5px] font-semibold transition-all ${
                bottomView === 'tab'
                  ? isCream
                    ? 'bg-[#26201A] text-[#FAF6EE]'
                    : 'bg-sky-400/20 text-sky-200'
                  : isCream
                    ? 'text-[#5C4E40] hover:text-[#26201A]'
                    : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <AlignJustify className="w-3 h-3" />
              <span>Tab</span>
            </button>
            <button
              type="button"
              onClick={() => setBottomView('sheet')}
              className={`flex items-center gap-1 px-2.5 py-0.5 rounded-lg text-[10.5px] font-semibold transition-all ${
                bottomView === 'sheet'
                  ? isCream
                    ? 'bg-[#26201A] text-[#FAF6EE]'
                    : 'bg-sky-400/20 text-sky-200'
                  : isCream
                    ? 'text-[#5C4E40] hover:text-[#26201A]'
                    : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <LayoutGrid className="w-3 h-3" />
              <span>Sheet</span>
            </button>
          </div>

          <canvas
            ref={hwCanvasRef}
            onPointerDown={(e) => {
              draggingHwRef.current = true
              setHoveredNote(null)
              const t = hwEngineRef.current?.timeFromClientX(e.clientX, clockRef.current.renderedT)
              if (t != null) seekTo(t)
            }}
            onPointerMove={(e) => {
              if (draggingHwRef.current) {
                const t = hwEngineRef.current?.timeFromClientX(e.clientX, clockRef.current.renderedT)
                if (t != null) seekTo(t)
                return
              }
              if (!playing && bottomView === 'tab') {
                const hit = hwEngineRef.current?.hitTestNote(e.clientX, e.clientY, clockRef.current.renderedT) || null
                setHoveredNote((prev) => {
                  if (prev?.note === hit?.note) return prev
                  return hit
                })
              }
            }}
            onPointerUp={() => {
              draggingHwRef.current = false
            }}
            onPointerLeave={() => {
              draggingHwRef.current = false
              setHoveredNote(null)
            }}
            className={bottomView === 'tab' ? 'w-full h-full block cursor-ew-resize' : 'hidden'}
          />

          {/* Paused Highway Note Hover Tooltip */}
          {bottomView === 'tab' && !playing && hoveredNote && hoveredNote.note.string != null && hoveredNote.note.fret != null && (
            <div
              style={{
                left: `${Math.max(76, hoveredNote.x)}px`,
                top: `${Math.max(12, hoveredNote.y - 42)}px`,
              }}
              className={`absolute -translate-x-1/2 z-30 pointer-events-none px-2.5 py-1.5 rounded-xl border shadow-lg text-[10.5px] font-mono-tabular whitespace-nowrap flex items-center gap-2 ${
                isCream
                  ? 'bg-[#26201A]/95 border-[#3D3328] text-[#FAF6EE]'
                  : 'bg-[#090B10]/95 border-white/15 text-slate-100'
              }`}
            >
              <span
                className="font-bold"
                style={{ color: STRING_COLORS[hoveredNote.note.string - 1] }}
              >
                {STRING_NAMES[hoveredNote.note.string - 1]}·f{hoveredNote.note.fret}
              </span>
              <span className="font-semibold">{midiToName(hoveredNote.note.pitch)}</span>
              {hoveredNote.note.confidence != null && (
                <span className="opacity-75">{Math.round(hoveredNote.note.confidence * 100)}%</span>
              )}
              <span className="opacity-70">{formatTimePrecise(hoveredNote.note.t)}</span>
            </div>
          )}

          {bottomView === 'sheet' && (
            <ChordSheetView
              theme={theme}
              bars={tx?.bars || []}
              sections={tx?.sections || []}
              chords={tx?.chords || []}
              currentTime={hudTime}
              playing={playing}
              loop={loop}
              onSeek={seekTo}
              onLoopSection={handleLoopSection}
            />
          )}
        </section>
      </main>

      {/* Synced Live Video PiP (for recordings with companion video, e.g. Matheus Test 2) */}
      {selectedItem?.has_video && (
        <div className="fixed bottom-24 right-4 z-40">
          {showVideo ? (
            <div
              className={`rounded-2xl overflow-hidden border shadow-2xl w-[300px] ${
                isCream
                  ? 'bg-[#FAF6EE]/95 border-[#D6CBB8]'
                  : 'bg-[#0F131C]/95 border-white/15'
              }`}
            >
              <div className="flex items-center justify-between px-3 py-1.5 text-[11px] font-medium opacity-80">
                <span>Live Guitar Video (Synced)</span>
                <button
                  onClick={() => setShowVideo(false)}
                  className="px-1.5 py-0.5 rounded hover:bg-black/10 text-[10px]"
                >
                  Hide
                </button>
              </div>
              <video
                ref={videoRef}
                src={
                  staticModeRef.current
                    ? `./video/${encodeURIComponent(selectedItem.id)}.mp4`
                    : `/video/${encodeURIComponent(selectedItem.id)}`
                }
                muted
                playsInline
                preload="auto"
                className="w-full aspect-video object-cover bg-black block"
              />
            </div>
          ) : (
            <button
              onClick={() => setShowVideo(true)}
              className={`px-3 py-1.5 rounded-full text-xs font-medium border shadow-lg ${
                isCream
                  ? 'bg-[#FAF6EE] border-[#D6CBB8] text-[#26201A]'
                  : 'bg-[#121722] border-white/15 text-slate-100'
              }`}
            >
              Show Synced Video
            </button>
          )}
        </div>
      )}

      {/* Floating Glass Transport Dock */}
      <TransportDock
        theme={theme}
        playing={playing}
        currentTime={hudTime}
        duration={duration}
        speed={speed}
        volume={volume}
        muted={muted}
        syncOffsetMs={syncOffsetMs}
        loop={loop}
        sections={tx?.sections || []}
        availableStems={selectedItem?.stems || []}
        stemMode={stemMode}
        synthEnabled={synthEnabled}
        soloSynth={soloSynth}
        markedMoments={markedMoments}
        onTogglePlay={togglePlay}
        onSeek={seekTo}
        onSkip={(delta) => seekTo(clockRef.current.renderedT + delta)}
        onSpeedChange={handleSpeedChange}
        onVolumeChange={handleVolumeChange}
        onToggleMute={handleToggleMute}
        onSyncOffsetChange={(ms) => setSyncOffsetMs(Math.max(-300, Math.min(300, ms)))}
        onToggleLoop={handleToggleLoop}
        onSetLoopPoint={handleSetLoopPoint}
        onZoomDelta={(d) => setPixelsPerSecond((p) => Math.max(80, Math.min(320, p + d)))}
        onStemModeChange={handleStemModeChange}
        onToggleSynth={handleToggleSynth}
        onToggleSoloSynth={handleToggleSoloSynth}
        onAddMark={handleAddMark}
        onRemoveMark={handleRemoveMark}
      />

      {/* Slide-Over Song Library & YouTube Transcribe Drawer */}
      <LibraryDrawer
        theme={theme}
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        items={library}
        selectedId={selectedId}
        onSelect={(id) => setSelectedId(id)}
        canTranscribe={canTranscribe}
        defaultDetector={defaultDetector}
        onStartTranscribe={handleStartTranscribe}
        activeJob={activeJob}
      />
    </div>
  )
}

export default App
