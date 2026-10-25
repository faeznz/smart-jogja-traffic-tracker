import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { Activity, AlertCircle, ArrowUpRight, Camera, ChevronRight, LayoutGrid, MapPin, Play, RefreshCw, Search, Trash2, X } from 'lucide-react'

type CameraInfo = { id: string; slug: string; name: string; group: string; connected: boolean; featured: boolean; lat: number | null; lng: number | null; categories: string[]; approach: string; entry_direction: string; source: 'jogjaprov' | 'jogjakota' }
type Counts = Record<string, number>
type Region = { x: number; y: number; width: number; height: number }
type FrameSize = { width: number; height: number }
type RecordingInfo = { id: number; status: string; started_at: string; stopped_at: string | null; crossed_counts: Counts; total_vehicles: number }
type CameraStats = { status: string; error: string | null; source: string; region: Region; frame_size: FrameSize | null; visible_counts: Counts; recording: RecordingInfo | null; recording_active: boolean }
type MonitoringCamera = { slug: string; source: string; status: string; counting_status: string; error: string | null; visible_counts: Counts; crossed_counts: Counts; total_vehicles: number }
type MonitoringSnapshot = { active: boolean; status: string; batch_id: string | null; requested_at: string | null; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; cameras: MonitoringCamera[] }
type SessionHistoryItem = { batch_id: string; requested_at: string; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; active: boolean; status: string; camera_count: number; crossed_counts: Counts; total_vehicles: number }

const API = ''
const DIRECTIONS = ['Utara', 'Timur', 'Barat', 'Selatan', 'Barat daya', 'Tenggara']
const VEHICLE_CLASSES = ['Bus', 'Mobil Penumpang', 'Sepeda Motor', 'Truck']
const DEFAULT_REGION: Region = { x: 0.25, y: 0.25, width: 0.5, height: 0.5 }
const CCTV_SOURCES = {
  jogjaprov: { label: 'CCTV Pemprov DIY', host: 'cctv.jogjaprov.go.id' },
  jogjakota: { label: 'CCTV Pemkot Yogyakarta', host: 'cctvjss.jogjakota.go.id' },
}
const dateWib = (value: string) => new Intl.DateTimeFormat('id-ID', { weekday: 'long', day: '2-digit', month: 'long', year: 'numeric', timeZone: 'Asia/Jakarta' }).format(new Date(value))
const timeWib = (value: string) => new Intl.DateTimeFormat('id-ID', { hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Jakarta' }).format(new Date(value))
const durationLabel = (seconds: number) => `${Math.floor(seconds / 60)}m ${seconds % 60}s`

function sessionTimeRange(session: SessionHistoryItem) {
  if (!session.started_at) return `${timeWib(session.requested_at)} WIB · ${session.status === 'stopped' ? 'dihentikan sebelum siap' : 'menunggu semua kamera siap'}`
  if (session.status === 'paused') return `${timeWib(session.started_at)}–dijeda sejak ${timeWib(session.paused_since ?? session.started_at)} WIB`
  if (!session.stopped_at) return `${timeWib(session.started_at)}–sekarang WIB`
  const sameDate = dateWib(session.started_at) === dateWib(session.stopped_at)
  return sameDate
    ? `${timeWib(session.started_at)}–${timeWib(session.stopped_at)} WIB`
    : `${timeWib(session.started_at)} ${dateWib(session.started_at)} – ${timeWib(session.stopped_at)} ${dateWib(session.stopped_at)} WIB`
}

const sessionDate = (session: SessionHistoryItem) => dateWib(session.started_at ?? session.requested_at)

function SessionCard({ session, selected, onSelect, onDelete, deleting }: { session: SessionHistoryItem; selected: boolean; onSelect: () => void; onDelete: () => void; deleting: boolean }) {
  return <article className={`session-history-item${selected ? ' is-selected' : ''}${session.active ? ' is-active' : ''}`}>
    <button className="session-history-select" onClick={onSelect}>
      <span className="session-history-top"><strong>{sessionDate(session)}</strong><i>{session.status === 'recording' ? 'MENGHITUNG' : session.status === 'preparing' ? 'MENUNGGU' : session.status === 'paused' ? 'DIJEDA' : session.status === 'interrupted' ? 'TERPUTUS' : 'SELESAI'}</i></span>
      <span className="session-history-time">{sessionTimeRange(session)}</span>
      <span className="session-history-bottom"><small>{session.camera_count} kamera{session.paused_seconds ? ` · jeda ${durationLabel(session.paused_seconds)}` : ''}</small><b>{session.total_vehicles.toLocaleString('id-ID')} kendaraan</b></span>
    </button>
    <button className="session-delete" onClick={onDelete} disabled={session.active || deleting} aria-label={`Hapus sesi ${sessionDate(session)}`} title={session.active ? 'Hentikan sesi sebelum menghapus' : 'Hapus sesi'}><Trash2 size={14} /></button>
  </article>
}

function cameraCountingLabel(camera: MonitoringCamera) {
  if (camera.counting_status === 'preparing') return 'Menunggu frame'
  if (camera.counting_status === 'ready') return 'Siap'
  if (camera.counting_status === 'recording') return 'Menghitung'
  if (camera.counting_status === 'error') return 'Trouble'
  if (camera.counting_status === 'interrupted') return 'Terputus'
  return camera.status === 'live' ? 'Preview' : camera.status
}

type Drag = { mode: 'draw' | 'move' | 'resize'; start: { x: number; y: number }; original: Region; corner?: string }

function Player({ camera, region, draftRegion, editingRegion, frameSize, onRegionChange }: { camera: CameraInfo | null; region: Region; draftRegion: Region; editingRegion: boolean; frameSize: FrameSize; onRegionChange: (region: Region) => void }) {
  const [state, setState] = useState('Menghubungkan ke kamera')
  const svg = useRef<SVGSVGElement>(null)
  const drag = useRef<Drag | null>(null)
  const url = camera ? `${API}/api/cameras/${encodeURIComponent(camera.slug)}/tracking.mjpeg?source=${camera.source}` : undefined
  const activeRegion = editingRegion ? draftRegion : region

  useEffect(() => setState(camera ? 'Menghubungkan ke kamera' : 'Pilih titik akses'), [camera?.slug, camera?.source])

  const pointerPosition = (event: PointerEvent<SVGSVGElement>) => {
    const matrix = event.currentTarget.getScreenCTM()
    if (!matrix) return null
    const point = event.currentTarget.createSVGPoint()
    point.x = event.clientX
    point.y = event.clientY
    const local = point.matrixTransform(matrix.inverse())
    const x = local.x / frameSize.width
    const y = local.y / frameSize.height
    return x < 0 || x > 1 || y < 0 || y > 1 ? null : { x, y }
  }

  const onPointerDown = (event: PointerEvent<SVGSVGElement>) => {
    if (!editingRegion) return
    const point = pointerPosition(event)
    if (!point) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    const corners: [string, number, number][] = [
      ['nw', activeRegion.x, activeRegion.y],
      ['ne', activeRegion.x + activeRegion.width, activeRegion.y],
      ['sw', activeRegion.x, activeRegion.y + activeRegion.height],
      ['se', activeRegion.x + activeRegion.width, activeRegion.y + activeRegion.height],
    ]
    const tolerance = 14 / Math.max(frameSize.width, frameSize.height)
    const corner = corners.find(([, x, y]) => Math.hypot(point.x - Number(x), point.y - Number(y)) < tolerance)?.[0]
    const inside = point.x >= activeRegion.x && point.x <= activeRegion.x + activeRegion.width && point.y >= activeRegion.y && point.y <= activeRegion.y + activeRegion.height
    drag.current = { mode: corner ? 'resize' : inside ? 'move' : 'draw', start: point, original: activeRegion, corner }
    if (!inside && !corner) onRegionChange({ x: point.x, y: point.y, width: 0, height: 0 })
  }

  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    const action = drag.current
    const point = pointerPosition(event)
    if (!action || !point) return
    if (action.mode === 'move') {
      const x = Math.max(0, Math.min(1 - action.original.width, action.original.x + point.x - action.start.x))
      const y = Math.max(0, Math.min(1 - action.original.height, action.original.y + point.y - action.start.y))
      onRegionChange({ ...action.original, x, y })
      return
    }

    let anchor = action.start
    if (action.mode === 'resize') {
      anchor = {
        x: action.corner?.includes('w') ? action.original.x + action.original.width : action.original.x,
        y: action.corner?.includes('n') ? action.original.y + action.original.height : action.original.y,
      }
    }
    const x = Math.min(anchor.x, point.x)
    const y = Math.min(anchor.y, point.y)
    onRegionChange({ x, y, width: Math.abs(point.x - anchor.x), height: Math.abs(point.y - anchor.y) })
  }

  const onPointerUp = (event: PointerEvent<SVGSVGElement>) => {
    drag.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }

  return <div className="video-frame">
    {camera ? <>
      <img key={url} className="tracking-feed" src={url} alt={`Deteksi kendaraan pada ${camera.name}`} onLoad={() => setState('Deteksi aktif')} onError={() => setState('Menyambungkan ulang')} />
      <svg ref={svg} className={`region-overlay${editingRegion ? ' is-editing' : ''}`} viewBox={`0 0 ${frameSize.width} ${frameSize.height}`} preserveAspectRatio="xMidYMid meet" onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}>
        <rect x={activeRegion.x * frameSize.width} y={activeRegion.y * frameSize.height} width={activeRegion.width * frameSize.width} height={activeRegion.height * frameSize.height} rx="3" className="region-box" />
        {editingRegion && <>
          <circle cx={activeRegion.x * frameSize.width} cy={activeRegion.y * frameSize.height} r="9" className="region-handle" />
          <circle cx={(activeRegion.x + activeRegion.width) * frameSize.width} cy={activeRegion.y * frameSize.height} r="9" className="region-handle" />
          <circle cx={activeRegion.x * frameSize.width} cy={(activeRegion.y + activeRegion.height) * frameSize.height} r="9" className="region-handle" />
          <circle cx={(activeRegion.x + activeRegion.width) * frameSize.width} cy={(activeRegion.y + activeRegion.height) * frameSize.height} r="9" className="region-handle" />
        </>}
      </svg>
      <div className="video-status"><span className={state === 'Deteksi aktif' ? 'status-dot live' : 'status-dot'} />{state === 'Deteksi aktif' ? 'LIVE · YOLO26N' : state}</div>
    </> : <div className="video-empty"><div className="empty-camera"><Camera size={24} /></div><strong>Pilih titik akses untuk memulai</strong><span>Video dan deteksi kendaraan akan ditampilkan di sini</span></div>}
    <span className="video-watermark">ARUS JOGJA <i>·</i> ATCS</span>
  </div>
}

function CameraTile({ camera, active, onClick }: { camera: CameraInfo; active: boolean; onClick: () => void }) {
  const [version, setVersion] = useState(Date.now())
  const [failed, setFailed] = useState(false)
  const source = CCTV_SOURCES[camera.source]
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => {
      setFailed(false)
      setVersion(Date.now())
    }, 15000)
    return () => window.clearInterval(timer)
  }, [active])

  return <button className="camera-tile" onClick={onClick} aria-label={`Buka live ${camera.name}`}>
    <span className="tile-preview">
      {!failed ? <img src={`${API}/api/cameras/${encodeURIComponent(camera.slug)}/snapshot.jpg?source=${camera.source}&v=${version}`} alt={`Cuplikan CCTV ${camera.name}`} loading="lazy" onError={() => setFailed(true)} /> : <span className="tile-placeholder"><Camera size={27} /><small>Preview belum tersedia</small></span>}
      <span className="tile-play"><Play size={18} fill="currentColor" /></span>
      <span className={`tile-live ${camera.connected ? '' : 'is-offline'}`}><i />{camera.connected ? 'LIVE' : 'OFFLINE'}</span>
      <span className="tile-source">{source.label}</span>
    </span>
    <span className="tile-caption"><span><strong>{camera.name}</strong><small>{camera.approach} · {camera.entry_direction}</small></span><span className="tile-arrow"><ArrowUpRight size={15} /></span></span>
  </button>
}

function App() {
  const [page, setPage] = useState<'live' | 'monitoring'>('live')
  const [cameras, setCameras] = useState<CameraInfo[]>([])
  const [selected, setSelected] = useState<CameraInfo | null>(null)
  const [search, setSearch] = useState('')
  const [direction, setDirection] = useState('Semua koridor')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [stats, setStats] = useState<CameraStats | null>(null)
  const [region, setRegion] = useState<Region>(DEFAULT_REGION)
  const [draftRegion, setDraftRegion] = useState<Region>(DEFAULT_REGION)
  const [frameSize, setFrameSize] = useState<FrameSize>({ width: 640, height: 360 })
  const [editingRegion, setEditingRegion] = useState(false)
  const editingRegionRef = useRef(false)
  const editingSourceRef = useRef<string | null>(null)
  const [recordError, setRecordError] = useState('')
  const [monitoring, setMonitoring] = useState<MonitoringSnapshot>({ active: false, status: 'empty', batch_id: null, requested_at: null, started_at: null, stopped_at: null, paused_since: null, paused_seconds: 0, active_seconds: 0, cameras: [] })
  const [sessions, setSessions] = useState<SessionHistoryItem[]>([])
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null)
  const [monitoringBusy, setMonitoringBusy] = useState(false)
  const [showAllSessions, setShowAllSessions] = useState(false)
  const [loadingMoreSessions, setLoadingMoreSessions] = useState(false)
  const [hasMoreSessions, setHasMoreSessions] = useState(false)
  const [deletingBatchId, setDeletingBatchId] = useState<string | null>(null)
  const [visibleSessionCount, setVisibleSessionCount] = useState(1)
  const sessionListRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const list = sessionListRef.current
    if (!list) return
    const update = () => {
      const firstCard = list.querySelector<HTMLElement>('.session-history-item')
      if (!firstCard) { setVisibleSessionCount(1); return }
      const gap = parseFloat(getComputedStyle(list).columnGap) || 8
      const cardWidth = firstCard.getBoundingClientRect().width
      const count = Math.max(1, Math.floor((list.clientWidth + gap) / (cardWidth + gap)))
      setVisibleSessionCount(sessions.length > count ? Math.max(1, Math.floor((list.clientWidth - 150 + gap) / (cardWidth + gap))) : count)
    }
    const observer = new ResizeObserver(update)
    observer.observe(list)
    update()
    return () => observer.disconnect()
  }, [sessions.length, page])

  const loadCameras = () => {
    setLoading(true)
    fetch(`${API}/api/cameras`).then(response => {
      if (!response.ok) throw new Error('Katalog kamera tidak dapat dimuat')
      return response.json()
    }).then(data => {
      setCameras(data.cameras)
      setError('')
    }).catch(reason => setError(reason instanceof Error ? reason.message : 'Katalog kamera tidak dapat dimuat')).finally(() => setLoading(false))
  }

  useEffect(() => { loadCameras() }, [])
  useEffect(() => {
    let stopped = false
    const refresh = async () => {
      try {
        const url = selectedBatchId ? `${API}/api/monitoring?batch_id=${encodeURIComponent(selectedBatchId)}` : `${API}/api/monitoring`
        const response = await fetch(url)
        if (response.ok && !stopped) {
          const snapshot: MonitoringSnapshot = await response.json()
          setMonitoring(snapshot)
          if (!selectedBatchId && snapshot.batch_id) setSelectedBatchId(snapshot.batch_id)
        }
      } catch { /* Keep the last server-reported monitoring state. */ }
    }
    refresh()
    const timer = window.setInterval(refresh, 1000)
    return () => { stopped = true; window.clearInterval(timer) }
  }, [selectedBatchId])
  useEffect(() => {
    let stopped = false
    const refresh = async () => {
      try {
        const response = await fetch(`${API}/api/monitoring/sessions?limit=100`)
        if (!response.ok) return
        const result: { sessions: SessionHistoryItem[] } = await response.json()
        if (stopped) return
        setSessions(current => [...result.sessions, ...current.slice(100).filter(item => !result.sessions.some(latest => latest.batch_id === item.batch_id))])
        setHasMoreSessions(result.sessions.length === 100)
        setSelectedBatchId(current => current ?? result.sessions.find(session => session.active)?.batch_id ?? result.sessions[0]?.batch_id ?? null)
      } catch { /* Keep the session list already on screen. */ }
    }
    refresh()
    const timer = window.setInterval(refresh, 5000)
    return () => { stopped = true; window.clearInterval(timer) }
  }, [])
  useEffect(() => {
    if (!selected) { setStats(null); return }
    setStats(null)
    let stopped = false
    const refresh = async () => {
      try {
        const response = await fetch(`${API}/api/cameras/${encodeURIComponent(selected.slug)}/stats?source=${selected.source}`)
        if (!response.ok) return
        const value: CameraStats = await response.json()
        if (!stopped) {
          if (editingRegionRef.current && !editingSourceRef.current) editingSourceRef.current = value.source
          const sourceChanged = editingRegionRef.current && editingSourceRef.current !== value.source
          setStats(value)
          setRegion(value.region)
          if (!editingRegionRef.current || sourceChanged) setDraftRegion(value.region)
          if (sourceChanged) {
            editingRegionRef.current = false
            editingSourceRef.current = null
            setEditingRegion(false)
            setRecordError('Sumber kamera berubah. Perubahan kotak dibatalkan; silakan atur ulang.')
          }
          if (value.frame_size) setFrameSize(value.frame_size)
        }
      } catch { /* Retain the last known status while the feed reconnects. */ }
    }
    refresh()
    const timer = window.setInterval(refresh, 1500)
    return () => { stopped = true; window.clearInterval(timer) }
  }, [selected?.slug, selected?.source])

  const saveRegion = async () => {
    if (!selected) return
    if (draftRegion.width < 0.03 || draftRegion.height < 0.03) {
      setRecordError('Area hitung terlalu kecil. Besarkan kotaknya sebelum menyimpan.')
      return
    }
    const source = editingSourceRef.current ?? stats?.source ?? selected.source
    const response = await fetch(`${API}/api/cameras/${encodeURIComponent(selected.slug)}/region?source=${source}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draftRegion) })
    if (!response.ok) {
      if (response.status === 409) {
        editingRegionRef.current = false
        editingSourceRef.current = null
        setEditingRegion(false)
        setRecordError('Sumber kamera berubah. Perubahan kotak dibatalkan; silakan atur ulang.')
      } else setRecordError('Area hitung gagal disimpan')
      return
    }
    const saved = await response.json()
    setRegion(saved.region)
    setDraftRegion(saved.region)
    editingRegionRef.current = false
    editingSourceRef.current = null
    setEditingRegion(false)
    setRecordError('')
  }

  const startEditingRegion = () => {
    editingRegionRef.current = true
    editingSourceRef.current = stats?.source ?? null
    setDraftRegion(region)
    setRecordError('')
    setEditingRegion(true)
  }
  const cancelEditingRegion = () => {
    editingRegionRef.current = false
    editingSourceRef.current = null
    setDraftRegion(region)
    setRecordError('')
    setEditingRegion(false)
  }

  const toggleMonitoring = async () => {
    setMonitoringBusy(true)
    setRecordError('')
    try {
      const runningBatchId = sessions.find(session => session.active)?.batch_id ?? (monitoring.active ? monitoring.batch_id : null)
      if (runningBatchId) setSelectedBatchId(runningBatchId)
      const response = await fetch(`${API}/api/monitoring`, { method: runningBatchId ? 'DELETE' : 'POST' })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Sesi pemantauan gagal diubah')
      setMonitoring(result)
      if (result.batch_id) setSelectedBatchId(result.batch_id)
      const historyResponse = await fetch(`${API}/api/monitoring/sessions?limit=100`)
      if (historyResponse.ok) {
        const history: { sessions: SessionHistoryItem[] } = await historyResponse.json()
        setSessions(history.sessions)
        setHasMoreSessions(history.sessions.length === 100)
      }
    } catch (reason) { setRecordError(reason instanceof Error ? reason.message : 'Sesi pemantauan gagal diubah') }
    finally { setMonitoringBusy(false) }
  }

  const loadMoreSessions = async () => {
    setLoadingMoreSessions(true)
    try {
      const response = await fetch(`${API}/api/monitoring/sessions?limit=100&offset=${sessions.length}`)
      if (!response.ok) throw new Error('Riwayat sesi gagal dimuat')
      const result: { sessions: SessionHistoryItem[] } = await response.json()
      setSessions(current => [...current, ...result.sessions.filter(item => !current.some(existing => existing.batch_id === item.batch_id))])
      setHasMoreSessions(result.sessions.length === 100)
    } catch (reason) {
      setRecordError(reason instanceof Error ? reason.message : 'Riwayat sesi gagal dimuat')
    } finally { setLoadingMoreSessions(false) }
  }

  const deleteSession = async (session: SessionHistoryItem) => {
    if (session.active || !window.confirm(`Hapus sesi ${sessionDate(session)} beserta seluruh data hitungannya?`)) return
    setDeletingBatchId(session.batch_id)
    try {
      const response = await fetch(`${API}/api/monitoring/sessions/${encodeURIComponent(session.batch_id)}`, { method: 'DELETE' })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Sesi gagal dihapus')
      const remaining = sessions.filter(item => item.batch_id !== session.batch_id)
      setSessions(remaining)
      if (selectedBatchId === session.batch_id) setSelectedBatchId(remaining[0]?.batch_id ?? null)
    } catch (reason) {
      setRecordError(reason instanceof Error ? reason.message : 'Sesi gagal dihapus')
    } finally { setDeletingBatchId(null) }
  }

  const filtered = useMemo(() => cameras.filter(camera => (direction === 'Semua koridor' || camera.approach === direction) && `${camera.name} ${camera.approach} ${camera.entry_direction}`.toLowerCase().includes(search.toLowerCase())), [cameras, direction, search])
  const resultsBySlug = new Map(monitoring.cameras.map(camera => [camera.slug, camera]))
  const activeSession = sessions.find(session => session.active)
  const activeBatchId = activeSession?.batch_id ?? (monitoring.active ? monitoring.batch_id : null)
  const selectedSession = sessions.find(session => session.batch_id === monitoring.batch_id)
  const totalMonitored = monitoring.cameras.reduce((total, camera) => total + camera.total_vehicles, 0)
  const readyCameras = monitoring.cameras.filter(camera => camera.counting_status === 'ready' || camera.counting_status === 'recording').length
  const failedCameras = monitoring.cameras.filter(camera => camera.status === 'error').length
  const batchStatusLabel: Record<string, string> = { preparing: 'Menyiapkan', recording: 'Menghitung', paused: 'Dijeda', stopped: 'Selesai', interrupted: 'Terputus' }
  const activeCctvSource = stats?.source === 'jogjakota'
    ? CCTV_SOURCES.jogjakota
    : stats?.source === 'jogjaprov'
      ? CCTV_SOURCES.jogjaprov
      : selected ? CCTV_SOURCES[selected.source] : null
  const closeCamera = () => {
    editingRegionRef.current = false
    editingSourceRef.current = null
    setEditingRegion(false)
    setSelected(null)
    setRecordError('')
  }

  useEffect(() => {
    if (!selected) return
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') closeCamera() }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selected])

  return <div className="app-shell">
    <aside className="app-sidebar">
      <a className="brand" href="#live" onClick={event => { event.preventDefault(); closeCamera(); setPage('live') }} aria-label="ARUS JOGJA beranda"><span className="brand-mark"><Activity size={20} /></span><span className="brand-name"><strong>ARUS <b>JOGJA</b></strong><small>TRAFFIC MONITORING</small></span></a>
      <span className="sidebar-caption">MENU UTAMA</span>
      <nav className="sidebar-nav" aria-label="Navigasi utama">
        <button className={page === 'live' ? 'sidebar-active' : ''} onClick={() => { setPage('live'); closeCamera() }}><LayoutGrid size={17} /><span>Kamera</span><i /></button>
        <button className={page === 'monitoring' ? 'sidebar-active' : ''} onClick={() => { closeCamera(); setPage('monitoring') }}><Activity size={17} /><span>Pemantauan</span>{monitoring.active && <b className="sidebar-live-dot" />}</button>
      </nav>
      <div className="sidebar-bottom"><span className={`sidebar-status ${monitoring.status === 'recording' ? 'is-recording' : ''}`}><i />{monitoring.status === 'recording' ? 'MENGHITUNG' : monitoring.status === 'preparing' ? 'MENUNGGU KAMERA' : monitoring.status === 'paused' ? 'SESI DIJEDA' : 'SISTEM SIAP'}</span><span className="sidebar-place"><MapPin size={13} />Yogyakarta, DIY</span></div>
    </aside>

    <section className="app-main">
      <header className="topbar">
        <div className="topbar-title">{page === 'live' ? 'Kamera' : 'Pemantauan'}</div>
        {page === 'live' && <label className="top-search"><Search size={16} /><input value={search} onChange={event => setSearch(event.target.value)} placeholder="Cari kamera atau koridor..." aria-label="Cari kamera atau koridor" /><kbd>⌘ K</kbd></label>}
        <div className="header-location"><span className="location-pulse" />YOGYAKARTA · DIY</div>
      </header>

      <main className={`main-screen ${page === 'live' ? 'show-live' : 'show-monitoring'}`}>
      {page === 'live' && <section className="live-page">
        <div className="camera-library-heading"><div><span className="section-label">PUSAT KAMERA</span><h1>Live camera</h1><p>Pilih titik CCTV untuk membuka live view dengan deteksi YOLO.</p></div><div className="library-tools"><span className="camera-count"><i />{cameras.length} TITIK AKSES</span><button className="icon-button" title="Segarkan daftar kamera" onClick={loadCameras} disabled={loading}><RefreshCw size={15} className={loading ? 'spin' : ''} /></button></div></div>
        <div className="camera-filters"><button className={direction === 'Semua koridor' ? 'filter-active' : ''} onClick={() => setDirection('Semua koridor')}>Semua</button>{DIRECTIONS.map(name => <button key={name} className={direction === name ? 'filter-active' : ''} onClick={() => setDirection(name)}>{name}</button>)}</div>
        {loading ? <div className="grid-message">Memuat kamera…</div> : error ? <div className="grid-message error"><AlertCircle size={18} />{error}</div> : filtered.length ? <div className="camera-grid">{filtered.map(camera => <CameraTile key={camera.slug} camera={camera} active={!selected} onClick={() => { editingRegionRef.current = false; editingSourceRef.current = null; setSelected(camera); setRegion(DEFAULT_REGION); setDraftRegion(DEFAULT_REGION); setEditingRegion(false); setRecordError('') }} />)}</div> : <div className="grid-message">Tidak ada kamera pada koridor ini.</div>}
      </section>}

      {page === 'monitoring' && <section className="monitoring-page">
        <div className="monitoring-heading"><div><span className="section-label">PEMANTAUAN TERPADU</span><h1>Volume kendaraan</h1><p>{selectedSession ? `${sessionDate(selectedSession)} · ${sessionTimeRange(selectedSession)} · ${selectedSession.status === 'recording' ? 'Menghitung' : selectedSession.status === 'preparing' ? 'Menunggu semua kamera siap' : selectedSession.status === 'paused' ? 'Dijeda sampai semua kamera siap' : selectedSession.status === 'interrupted' ? 'Terputus' : 'Selesai'}` : 'Pilih sesi di riwayat atau mulai Record baru'}</p></div><button className={`button record-button ${activeBatchId ? 'stop-button' : 'primary-button'}`} disabled={monitoringBusy || (!activeBatchId && cameras.length === 0)} onClick={toggleMonitoring}><span className={activeBatchId ? 'record-dot active' : 'record-dot'} />{monitoringBusy ? 'Memproses…' : activeBatchId ? 'Stop sesi aktif' : 'Record semua kamera'}</button></div>
        {recordError && <p className="inline-error"><AlertCircle size={15} />{recordError}</p>}
        <section className="session-history" aria-label="Riwayat sesi Record">
          <div className="session-history-heading"><div><span className="section-label">ARSIP RECORD</span><strong>Riwayat sesi · {sessions.length}</strong></div><span>PILIH SESI UNTUK MELIHAT HASIL</span></div>
          <div className="session-history-list" ref={sessionListRef}>{sessions.length ? <>
            {sessions.slice(0, visibleSessionCount).map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => setSelectedBatchId(session.batch_id)} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}
            {sessions.length > visibleSessionCount && <button className="session-more" onClick={() => setShowAllSessions(true)}>Lihat selengkapnya <ChevronRight size={15} /></button>}
          </> : <div className="session-history-empty">Belum ada sesi. Tekan Record untuk memulai sesi pertama.</div>}</div>
        </section>
        <div className="monitoring-summary"><article className="summary-total"><span>TOTAL KENDARAAN MELINTAS</span><strong>{monitoring.batch_id ? totalMonitored.toLocaleString('id-ID') : '—'}</strong><small>{monitoring.cameras.length} titik · sesi terpilih</small></article><article><span>KAMERA SIAP</span><strong>{readyCameras}<small> / {monitoring.cameras.length || cameras.length}</small></strong></article><article><span>GANGGUAN SUMBER</span><strong className={failedCameras ? 'has-errors' : ''}>{failedCameras}</strong></article><article><span>STATUS SESI</span><strong className={monitoring.status === 'recording' ? 'session-running' : ''}>{batchStatusLabel[monitoring.status] ?? 'Belum dimulai'}</strong></article></div>
        <section className="results-card"><div className="results-heading"><div><span className="section-label">HASIL PER TITIK</span><strong>Penghitungan real-time</strong></div><span className="results-refresh"><i className={monitoring.status === 'recording' ? 'source-dot is-pulsing' : 'source-dot'} />{monitoring.status === 'recording' ? 'SEMUA KAMERA SIAP · MENGHITUNG' : monitoring.status === 'paused' ? 'DIJEDA · MENUNGGU PEMULIHAN' : monitoring.status === 'preparing' ? 'MENUNGGU SEMUA KAMERA' : 'HASIL SESI'}</span></div><div className="results-table-wrap"><table className="results-table"><thead><tr><th>TITIK KAMERA</th><th>STATUS</th><th>SEPEDA MOTOR</th><th>MOBIL</th><th>BUS</th><th>TRUK</th><th>TOTAL</th></tr></thead><tbody>{cameras.map(camera => { const result = resultsBySlug.get(camera.slug); return <tr key={camera.slug}><td><strong>{camera.name}</strong><small>{camera.approach} · {camera.entry_direction}</small></td><td><span className={`table-status ${result?.counting_status === 'recording' || result?.counting_status === 'ready' ? 'online' : result?.counting_status === 'error' ? 'offline' : ''}`}><i />{result ? cameraCountingLabel(result) : 'Menunggu'}</span>{result?.error && <small className="table-error" title={result.error}>{result.error}</small>}</td>{VEHICLE_CLASSES.map(name => <td className="number-cell" key={name}>{monitoring.batch_id ? result?.crossed_counts[name] ?? 0 : '—'}</td>)}<td className="total-cell">{monitoring.batch_id ? result?.total_vehicles ?? 0 : '—'}</td></tr> })}</tbody></table>{!cameras.length && <div className="list-message">Memuat daftar kamera…</div>}</div><div className="results-foot"><span>Hitungan dijeda jika satu kamera belum siap.</span><span>PEJALAN KAKI TIDAK TERMASUK TOTAL KENDARAAN</span></div></section>
      </section>}
      </main>
    </section>

      {showAllSessions && <div className="session-dialog-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setShowAllSessions(false) }}>
        <section className="session-dialog" role="dialog" aria-modal="true" aria-label="Seluruh riwayat sesi">
          <header className="session-dialog-heading"><div><span className="section-label">ARSIP RECORD</span><h2>Seluruh sesi · {sessions.length}</h2></div><button className="modal-close" aria-label="Tutup riwayat sesi" onClick={() => setShowAllSessions(false)}><X size={18} /></button></header>
          <div className="session-dialog-list">{sessions.map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => { setSelectedBatchId(session.batch_id); setShowAllSessions(false) }} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}</div>
          {hasMoreSessions && <button className="session-load-more" onClick={loadMoreSessions} disabled={loadingMoreSessions}>{loadingMoreSessions ? 'Memuat…' : 'Muat sesi berikutnya'}</button>}
        </section>
      </div>}

      {selected && page === 'live' && <div className="camera-modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) closeCamera() }}>
      <section className="camera-modal" role="dialog" aria-modal="true" aria-label={`Live ${selected.name}`}>
        <header className="modal-heading"><div><span className="section-label">LIVE CAMERA · {selected.approach.toUpperCase()}</span><h2>{selected.name}</h2><p>{selected.entry_direction}</p>{activeCctvSource && <span className="modal-source">SUMBER AKTIF · {activeCctvSource.label} · <a href={`https://${activeCctvSource.host}`} target="_blank" rel="noreferrer">{activeCctvSource.host}</a></span>}</div><div className="modal-heading-actions"><span className={`connection-badge ${stats?.status === 'live' ? 'is-live' : ''}`}><i />{stats?.status === 'live' ? 'LIVE · YOLO26N' : stats?.status === 'error' ? 'GANGGUAN' : 'MENGHUBUNGKAN'}</span><button className="modal-close" aria-label="Tutup live camera" onClick={closeCamera}><X size={19} /></button></div></header>
        <div className="modal-content"><div className="modal-video-column"><div className="modal-video"><Player camera={selected} region={region} draftRegion={draftRegion} editingRegion={editingRegion} frameSize={frameSize} onRegionChange={setDraftRegion} /></div><div className="modal-video-controls">{selected.lat !== null && selected.lng !== null && <a className="map-link" href={`https://maps.google.com/?q=${selected.lat},${selected.lng}`} target="_blank" rel="noreferrer">Buka lokasi <ArrowUpRight size={14} /></a>}<span className="control-divider" />{editingRegion ? <><button className="button secondary-button" onClick={cancelEditingRegion}>Batal</button><button className="button primary-button" onClick={saveRegion}>Simpan area</button></> : <button className="button secondary-button" onClick={startEditingRegion}>Atur area hitung</button>}</div>{editingRegion && <p className="inline-hint">Tarik pada gambar untuk menggambar area; tarik bagian dalam untuk memindahkan, atau tarik sudut untuk mengubah ukurannya.</p>}{recordError && <p className="inline-error"><AlertCircle size={15} />{recordError}</p>}</div>
          <aside className="modal-stats"><div className="modal-stat-heading"><span className="section-label">DETEKSI SAAT INI</span><strong>{Object.values(stats?.visible_counts ?? {}).reduce((sum, count) => sum + count, 0)}<small> objek terlihat</small></strong></div>{VEHICLE_CLASSES.map(name => <div className="modal-stat-row" key={name}><span>{name}</span><strong>{stats?.visible_counts[name] ?? 0}</strong></div>)}<div className="modal-stat-row other-objects"><span>Pejalan kaki</span><strong>{stats?.visible_counts['Pejalan Kaki'] ?? 0}</strong></div><div className="modal-stat-row other-objects"><span>Kendaraan non-motor</span><strong>{stats?.visible_counts.Unmotorized ?? 0}</strong></div><div className="model-caption"><Activity size={15} /><span>YOLO26n <small>· deteksi per frame</small></span></div></aside>
        </div>
      </section>
    </div>}
  </div>
}

export default App
