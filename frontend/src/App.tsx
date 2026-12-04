import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { Activity, AlertCircle, ArrowUpRight, ArrowUp, Camera, ChevronLeft, ChevronRight, LayoutGrid, Pause, Play, RefreshCw, Search, Trash2, X } from 'lucide-react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'

type CameraInfo = { id: string | null; available: boolean; slug: string; name: string; camera_title: string | null; road_type: string; group: string; connected: boolean; featured: boolean; lat: number | null; lng: number | null; categories: string[]; approach: string; entry_direction: string; source: 'jogjaprov' | 'jogjakota' }
type Counts = Record<string, number>
type Anchor = { x: number; y: number }
type Region = { points: Anchor[] }
type FrameSize = { width: number; height: number }
type RecordingInfo = { id: number; status: string; started_at: string; stopped_at: string | null; crossed_counts: Counts; total_vehicles: number }
type CameraStats = { status: string; error: string | null; source: string; region: Region; frame_size: FrameSize | null; visible_counts: Counts; recording: RecordingInfo | null; recording_active: boolean }
type MonitoringCamera = { slug: string; source: string; status: string; counting_status: string; error: string | null; visible_counts: Counts; crossed_counts: Counts; total_vehicles: number }
type MonitoringSnapshot = { active: boolean; status: string; batch_id: string | null; requested_at: string | null; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; cameras: MonitoringCamera[] }
type SessionHistoryItem = { batch_id: string; requested_at: string; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; active: boolean; status: string; camera_count: number; crossed_counts: Counts; total_vehicles: number }

const API = ''
const DIRECTIONS = ['Utara', 'Timur', 'Selatan', 'Barat']
const BEARINGS = [0, 90, 180, 270]
const VEHICLE_CLASSES = ['Sepeda Motor', 'Mobil Penumpang', 'Bus', 'Truck']
const DEFAULT_REGION: Region = { points: [{ x: .25, y: .25 }, { x: .75, y: .25 }, { x: .75, y: .75 }, { x: .25, y: .75 }] }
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

function Player({ camera, region, draftRegion, editingRegion, frameSize, onRegionChange }: { camera: CameraInfo | null; region: Region; draftRegion: Region; editingRegion: boolean; frameSize: FrameSize; onRegionChange: (region: Region) => void }) {
  const [state, setState] = useState('Menghubungkan ke kamera')
  const svg = useRef<SVGSVGElement>(null)
  const drag = useRef<number | null>(null)
  const url = camera ? `${API}/api/cameras/${encodeURIComponent(camera.slug)}/tracking.mjpeg?source=${camera.source}` : undefined
  const points = (editingRegion ? draftRegion : region).points ?? []
  const svgPoints = points.map(p => `${p.x * frameSize.width},${p.y * frameSize.height}`).join(' ')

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
    if (!editingRegion || !event.isPrimary || event.button !== 0) return
    const point = pointerPosition(event)
    if (!point) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    const target = event.target as SVGElement
    if (target.dataset.anchor !== undefined) {
      drag.current = Number(target.dataset.anchor)
    } else if (points.length < 64) {
      const index = target.dataset.edge !== undefined ? Number(target.dataset.edge) + 1 : points.length
      drag.current = index
      onRegionChange({ points: [...points.slice(0, index), point, ...points.slice(index)] })
    }
  }

  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    if (!event.isPrimary || !editingRegion || drag.current === null) return
    const point = pointerPosition(event)
    if (point) onRegionChange({ points: points.map((p, i) => i === drag.current ? point : p) })
  }

  const onPointerUp = (event: PointerEvent<SVGSVGElement>) => {
    drag.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }

  return <div className="video-frame">
    {camera ? <>
      <img key={url} className="tracking-feed" src={url} alt={`Deteksi kendaraan pada ${camera.name}`} onLoad={() => setState('Deteksi aktif')} onError={() => setState('Menyambungkan ulang')} />
      <svg ref={svg} className={`region-overlay${editingRegion ? ' is-editing' : ''}`} viewBox={`0 0 ${frameSize.width} ${frameSize.height}`} preserveAspectRatio="xMidYMid meet" onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}>
        {points.length >= 3 ? <polygon points={svgPoints} className="region-box" /> : <polyline points={svgPoints} className="region-box" />}
        {editingRegion && points.length >= 3 && points.map((p, i) => {
          const next = points[(i + 1) % points.length]
          return <line key={i} data-edge={i} x1={p.x * frameSize.width} y1={p.y * frameSize.height} x2={next.x * frameSize.width} y2={next.y * frameSize.height} stroke="transparent" strokeWidth="12" vectorEffect="non-scaling-stroke" />
        })}
        {editingRegion && points.map((p, i) => <circle key={i} data-anchor={i} cx={p.x * frameSize.width} cy={p.y * frameSize.height} r={Math.min(frameSize.width, frameSize.height) * .015} className="region-handle" />)}
      </svg>
      <div className="video-status"><span className={state === 'Deteksi aktif' ? 'status-dot live' : 'status-dot'} />{state === 'Deteksi aktif' ? 'LIVE · YOLO26N' : state}</div>
    </> : <div className="video-empty"><div className="empty-camera"><Camera size={24} /></div><strong>Pilih titik akses untuk memulai</strong><span>Video dan deteksi kendaraan akan ditampilkan di sini</span></div>}
    <span className="video-watermark">ARUS JOGJA <i>·</i> ATCS</span>
  </div>
}

function CameraTile({ camera, active, featured = false, onClick }: { camera: CameraInfo; active: boolean; featured?: boolean; onClick: () => void }) {
  const [version, setVersion] = useState(Date.now())
  const [failed, setFailed] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const source = CCTV_SOURCES[camera.source]
  useEffect(() => {
    if (!active || !camera.available) return
    const timer = window.setInterval(() => {
      setFailed(false)
      setVersion(Date.now())
    }, 15000)
    return () => window.clearInterval(timer)
  }, [active, camera.available])

  return <button className={`camera-tile${featured ? ' featured-camera' : ''}`} disabled={!camera.available} onClick={onClick} aria-label={camera.available ? `Buka live ${camera.name}` : `${camera.name}: ${camera.entry_direction}`}>
    <span className="tile-preview">
      {camera.available && !failed ? <img src={`${API}/api/cameras/${encodeURIComponent(camera.slug)}/snapshot.jpg?source=${camera.source}&v=${version}`} alt={`Cuplikan CCTV ${camera.name}`} loading="lazy" onLoad={() => setLoaded(true)} onError={() => { setFailed(true); setLoaded(false) }} /> : <span className="tile-placeholder"><Camera size={27} /><small>{camera.available ? 'Cuplikan gagal dimuat' : 'CCTV belum tersedia'}</small></span>}
      {camera.available && <span className="tile-play"><Play size={18} fill="currentColor" /></span>}
      <span className={`tile-live ${loaded ? '' : 'is-offline'}`}>{loaded ? 'Cuplikan' : !camera.available ? 'Belum tersedia' : failed ? 'Gangguan' : 'Menunggu gambar'}</span>
    </span>
    <span className="tile-caption"><span>{featured && <small>Koridor {camera.approach.toLowerCase()}</small>}<strong>{camera.name}</strong><small>{camera.entry_direction}</small></span></span>
    {featured ? <span className="watch-camera"><Play size={14} fill="currentColor" /> Buka kamera</span> : <span className="tile-tags"><span>{camera.approach}</span>{camera.available && <span>{source.label}</span>}</span>}
  </button>
}

function CameraSlider({ cameras, active, onOpen }: { cameras: CameraInfo[]; active: boolean; onOpen: (c: CameraInfo) => void }) {
  const [index, setIndex] = useState(0)
  const [paused, setPaused] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [focused, setFocused] = useState(false)
  const count = cameras.length
  useEffect(() => {
    if (!active || paused || focused || count < 2) return
    const timer = window.setInterval(() => {
      if (!document.hidden) setIndex(i => (i + 1) % count)
    }, 10000)
    return () => window.clearInterval(timer)
  }, [active, paused, focused, count])
  const camera = cameras[index % count]
  return <section className="camera-slider" aria-label="Cuplikan kamera">
    <div onFocus={() => setFocused(true)} onBlur={() => setFocused(false)}>
      <CameraTile key={camera.slug} camera={camera} featured active={active} onClick={() => onOpen(camera)} />
    </div>
    {count > 1 && <div className="slide-controls">
      <span>{index % count + 1} / {count}</span>
      <button aria-label="Kamera sebelumnya" onClick={() => setIndex(i => (i + count - 1) % count)}><ChevronLeft size={17} /></button>
      <button aria-label={paused ? 'Lanjutkan pergantian kamera' : 'Jeda pergantian kamera'} onClick={() => setPaused(value => !value)}>{paused ? <Play size={15} /> : <Pause size={15} />}</button>
      <button aria-label="Kamera berikutnya" onClick={() => setIndex(i => (i + 1) % count)}><ChevronRight size={17} /></button>
    </div>}
  </section>
}

function CorridorMap({ cameras, onOpen }: { cameras: CameraInfo[]; onOpen: (camera: CameraInfo) => void }) {
  const container = useRef<HTMLDivElement>(null)
  const onOpenRef = useRef(onOpen)
  useEffect(() => { onOpenRef.current = onOpen }, [onOpen])
  const points = useMemo(() => cameras.filter((c): c is CameraInfo & { lat: number; lng: number } =>
    c.lat !== null && Number.isFinite(c.lat) && Math.abs(c.lat) <= 90 && c.lng !== null && Number.isFinite(c.lng) && Math.abs(c.lng) <= 180), [cameras])
  useEffect(() => {
    if (!container.current) return
    const map = L.map(container.current, { scrollWheelZoom: false, zoomAnimation: false })
    if (points.length) map.fitBounds(points.map(c => [c.lat, c.lng]), { padding: [24, 24], maxZoom: 15, animate: false })
    else map.setView([-7.8, 110.37], 12)
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map)
    for (const camera of points) {
      const label = document.createElement('span')
      label.textContent = camera.name + (camera.available ? '' : ' (belum tersedia)')
      const marker = L.marker([camera.lat, camera.lng], { title: label.textContent, alt: label.textContent,
        icon: L.divIcon({ className: `corridor-pin${camera.available ? '' : ' unavailable'}`, iconSize: [28, 28] }),
        keyboard: camera.available,
      }).addTo(map).bindTooltip(label)
      if (camera.available) marker.on('click', () => onOpenRef.current(camera))
    }
    const observer = new ResizeObserver(() => map.invalidateSize())
    observer.observe(container.current)
    return () => { observer.disconnect(); map.remove() }
  }, [points])
  return <aside className="corridor-map" aria-label="Peta titik CCTV Yogyakarta"><div className="map-canvas" ref={container} /></aside>
}

function App() {
  const [page, setPage] = useState<'live' | 'monitoring'>('live')
  const [catalog, setCameras] = useState<CameraInfo[]>([])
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
  const [monitorState, setMonitorState] = useState<'loading' | 'ready' | 'error'>('loading')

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
        if (!stopped && response.status === 404 && selectedBatchId) { setSelectedBatchId(null); return }
        if (!response.ok) throw new Error()
        if (response.ok && !stopped) {
          const snapshot: MonitoringSnapshot = await response.json()
          if (stopped) return
          setMonitorState('ready')
          setMonitoring(snapshot)
          if (!selectedBatchId && snapshot.batch_id) setSelectedBatchId(snapshot.batch_id)
        }
      } catch { if (!stopped) setMonitorState('error') }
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
    let timer: number | undefined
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
            setRecordError('Sumber kamera berubah. Silakan atur ulang area.')
          }
          if (value.frame_size) setFrameSize(value.frame_size)
        }
      } catch { /* Retain the last known status while the feed reconnects. */ }
      finally { if (!stopped) timer = window.setTimeout(refresh, 500) }
    }
    refresh()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [selected?.slug, selected?.source])

  const saveRegion = async () => {
    if (!selected) return
    if (draftRegion.points.length < 3) {
      setRecordError('Tandai minimal tiga titik sebelum menyimpan.')
      return
    }
    const source = editingSourceRef.current ?? stats?.source ?? selected.source
    let response: Response
    try {
      response = await fetch(`${API}/api/cameras/${encodeURIComponent(selected.slug)}/region?source=${source}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draftRegion) })
    } catch { setRecordError('Koneksi terputus. Titik masih ada di editor; coba simpan lagi.'); return }
    if (!response.ok) {
      if (response.status === 409) {
        editingRegionRef.current = false
        editingSourceRef.current = null
        setEditingRegion(false)
        setRecordError('Sumber kamera berubah. Silakan atur ulang area.')
      } else {
        const error = await response.json().catch(() => null)
        setRecordError(typeof error?.detail === 'string' ? error.detail : 'Area hitung gagal disimpan. Periksa titik lalu coba lagi.')
      }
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
    setDraftRegion(region.points ? region : { points: [] })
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

  const filtered = useMemo(() => catalog.filter(camera => (direction === 'Semua koridor' || camera.approach === direction) && `${camera.name} ${camera.approach} ${camera.entry_direction}`.toLowerCase().includes(search.toLowerCase())), [catalog, direction, search])
  const cameras = monitoring.batch_id
    ? monitoring.cameras.map(row => catalog.find(c => c.slug === row.slug) ?? { slug: row.slug, name: row.slug.replaceAll('-', ' '), approach: 'Arsip', entry_direction: row.source })
    : catalog.filter(c => c.available)
  const resultsBySlug = new Map(monitoring.cameras.map(camera => [camera.slug, camera]))
  const activeSession = sessions.find(session => session.active)
  const activeBatchId = activeSession?.batch_id ?? (monitoring.active ? monitoring.batch_id : null)
  const selectedSession = sessions.find(session => session.batch_id === monitoring.batch_id)
  const totalMonitored = monitoring.cameras.reduce((total, camera) => total + camera.total_vehicles, 0)
  const readyCameras = monitoring.cameras.filter(camera => camera.counting_status === 'ready' || camera.counting_status === 'recording').length
  const failedCameras = monitoring.cameras.filter(camera => camera.counting_status === 'error' || camera.status === 'error').length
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
  const openCamera = (camera: CameraInfo) => {
    closeCamera()
    setRegion(DEFAULT_REGION)
    setDraftRegion(DEFAULT_REGION)
    setPage('live')
    setSelected(camera)
  }
  const availableCameras = filtered.filter(camera => camera.available)

  useEffect(() => {
    if (!selected && !showAllSessions) return
    const previous = document.activeElement as HTMLElement | null
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')
    dialog?.querySelector<HTMLElement>('.modal-close')?.focus()
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { closeCamera(); setShowAllSessions(false) }
      if (event.key !== 'Tab' || !dialog) return
      const focusable = dialog.querySelectorAll<HTMLElement>('button:not(:disabled), a[href], input')
      const first = focusable[0], last = focusable[focusable.length - 1]
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus() }
      if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => { window.removeEventListener('keydown', onKeyDown); previous?.focus() }
  }, [selected, showAllSessions])

  return <div className="app-shell">
    <section className="app-main">
      <header className="topbar">
        <a className="brand" href="#live" onClick={event => { event.preventDefault(); closeCamera(); setPage('live') }} aria-label="ARUS JOGJA beranda"><span className="brand-mark"><Activity size={20} /></span><span className="brand-name"><strong>ARUS <b>JOGJA</b></strong><small>TRAFFIC MONITORING</small></span></a>
        <nav className="main-nav" aria-label="Navigasi utama">
          <button className={page === 'live' ? 'nav-active' : ''} aria-current={page === 'live' ? 'page' : undefined} onClick={() => { setPage('live'); closeCamera() }}><LayoutGrid size={17} /><span>Kamera</span></button>
          <button className={page === 'monitoring' ? 'nav-active' : ''} aria-current={page === 'monitoring' ? 'page' : undefined} onClick={() => { closeCamera(); setPage('monitoring') }}><Activity size={17} /><span>Pemantauan</span>{monitoring.active && <b className="nav-live-dot" />}</button>
        </nav>
        <label className="top-search"><Search size={17} /><input type="search" value={search} onChange={event => { setPage('live'); setSearch(event.target.value) }} placeholder="Cari jalan atau simpang" aria-label="Cari jalan atau simpang" /></label>
      </header>

      <main className={`main-screen ${page === 'live' ? 'show-live' : 'show-monitoring'}`}>
      {page === 'live' && <section className="live-page">
        <div className="gallery-toolbar">
          <div className="camera-library-heading"><h1>Kamera koridor</h1><button className="icon-button" aria-label="Segarkan daftar kamera" onClick={loadCameras} disabled={loading}><RefreshCw size={16} className={loading ? 'spin' : ''} /></button></div>
          <div className="camera-filters" role="group" aria-label="Filter arah koridor">{['Semua koridor', ...DIRECTIONS].map((name, i) => <button key={name} aria-pressed={direction === name} onClick={() => setDirection(name)}><span>{i ? <ArrowUp size={24} style={{transform: `rotate(${BEARINGS[i - 1]}deg)`}} /> : <LayoutGrid size={22} />}</span>{i ? name : 'Semua'}</button>)}</div>
        </div>
        {loading ? <div className="grid-message" role="status">Memuat katalog CCTV…</div> : error ? <div className="grid-message error" role="alert"><AlertCircle size={18} />{error}. Coba segarkan daftar.</div> : !filtered.length ? <div className="grid-message">Tidak ada kamera yang cocok. Coba nama lain atau pilih Semua.</div> : <>
          <div className={availableCameras.length ? 'spotlight-row' : ''}>
            {!!availableCameras.length && <CameraSlider key={availableCameras.map(c => c.slug).join(':')} cameras={availableCameras} active={!selected} onOpen={openCamera} />}
            <CorridorMap cameras={filtered} onOpen={openCamera} />
          </div>
          {DIRECTIONS.map(name => {
            const group = filtered.filter(camera => camera.approach === name)
            return group.length > 0 && <section key={name} className="gallery"><div className="shelf-heading"><h2>Koridor {name}</h2></div><div className="camera-grid">{group.map(camera => <CameraTile key={camera.slug} camera={camera} active={!selected} onClick={() => openCamera(camera)} />)}</div></section>
          })}
        </>}
      </section>}

      {page === 'monitoring' && <section className="monitoring-page">
        <header className="monitoring-heading"><div><h1>Pemantauan</h1><p>{selectedSession ? `${sessionDate(selectedSession)} · ${sessionTimeRange(selectedSession)}` : 'Volume kendaraan di koridor Yogyakarta'}</p></div>
          <button className={`button record-button ${activeBatchId ? 'stop-button' : 'primary-button'}`} disabled={monitoringBusy || monitorState !== 'ready' || (!activeBatchId && !catalog.some(c => c.available))} onClick={toggleMonitoring}><span className={activeBatchId ? 'record-dot active' : 'record-dot'} />{monitoringBusy ? 'Memproses…' : activeBatchId ? 'Hentikan sesi aktif' : 'Mulai pemantauan'}</button>
        </header>
        {(recordError || monitorState === 'error' || error) && <p className="inline-error" role="alert"><AlertCircle size={16} />{recordError || error || 'Status sesi belum dapat diperbarui. Mencoba lagi…'}</p>}
        <div className="monitor-layout"><div className="monitor-content">
          <section className="volume-sheet" aria-label="Ringkasan sesi">
            <div className="volume-lead"><span>{monitorState === 'loading' ? 'Memuat sesi…' : batchStatusLabel[monitoring.status] || 'Belum ada sesi'}</span>
              {monitoring.batch_id ? <><strong>{totalMonitored.toLocaleString('id-ID')}</strong><p>kendaraan melintas</p></> : <><h2>Siap menghitung arus jalan.</h2><p>Mulai sesi untuk menghitung kendaraan yang masuk ke area hitung tiap kamera.</p></>}
            </div>
            <dl className="volume-facts"><div><dt>{monitoring.active ? 'Kamera siap' : 'Kamera peserta'}</dt><dd>{monitoring.active ? `${readyCameras} / ${monitoring.cameras.length}` : monitoring.batch_id ? monitoring.cameras.length : loading || error ? '…' : cameras.length}</dd></div>
              <div><dt>Durasi hitung</dt><dd>{monitoring.batch_id ? durationLabel(monitoring.active_seconds) : 'Belum mulai'}</dd></div>
              {monitoring.active && <div><dt>Kamera bermasalah</dt><dd>{failedCameras}</dd></div>}
            </dl>
          </section>
          <section className="corridor-results"><h2>{monitoring.batch_id ? 'Hasil per koridor' : 'Cakupan kamera'}</h2>
            <p>{monitoring.batch_id ? 'Buka koridor untuk melihat hitungan per titik dan jenis kendaraan.' : 'Titik CCTV yang tersedia untuk sesi berikutnya, dikelompokkan berdasarkan arah.'}</p>
            {!cameras.length && <p role="status">{loading ? 'Memuat kamera…' : 'Belum ada kamera yang tersedia.'}</p>}
            {!monitoring.batch_id && cameras.length > 0 && <div className="coverage-sheet"><table className="coverage-table" aria-label="Cakupan kamera per koridor">
              <thead><tr><th scope="col">Koridor</th><th scope="col">Ruas jalan</th><th scope="col">Titik CCTV</th></tr></thead>
              {DIRECTIONS.map(direction => {
                const group = catalog.filter(camera => camera.available && camera.approach === direction)
                return group.length > 0 && <tbody key={direction}>{group.map((camera, index) => <tr key={camera.slug}>
                  {index === 0 && <th scope="rowgroup" rowSpan={group.length}>{direction}<small>{group.length} kamera</small></th>}
                  <th scope="row">{camera.name}<small>{camera.road_type}</small></th>
                  <td>{camera.camera_title || 'Nama titik belum tersedia'}</td>
                </tr>)}</tbody>
              })}
            </table></div>}
            {monitoring.batch_id && [...DIRECTIONS, 'Arsip'].map((direction, i) => {
              const group = cameras.filter(c => c.approach === direction)
              if (!group.length) return null
              const total = group.reduce((n, c) => n + (resultsBySlug.get(c.slug)?.total_vehicles ?? 0), 0)
              return <details className="corridor-detail" key={direction}><summary><span className="bearing-icon"><ArrowUp size={20} style={{ transform: `rotate(${BEARINGS[i] || 0}deg)` }} /></span><strong>{direction}</strong><small>{group.length} kamera</small>{monitoring.batch_id && <b>{total.toLocaleString('id-ID')} kendaraan</b>}<ChevronRight size={18} /></summary>
                <ul>{group.map(c => { const row = resultsBySlug.get(c.slug); return <li key={c.slug}><div><strong>{c.name}</strong><small>{c.entry_direction}</small></div>{row && <div className="corridor-count"><strong>{row.total_vehicles.toLocaleString('id-ID')} kendaraan</strong><small>{VEHICLE_CLASSES.map((k, i) => `${['Motor','Mobil','Bus','Truk'][i]} ${row.crossed_counts[k] ?? 0}`).join(' · ')}</small><small>{row.error || cameraCountingLabel(row)}</small></div>}</li> })}</ul>
              </details>
            })}
          </section>
        </div><aside className="session-rail" aria-label="Riwayat sesi"><h2>Riwayat sesi</h2>
          {sessions.length ? <>{sessions.slice(0, 3).map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => setSelectedBatchId(session.batch_id)} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}
            {sessions.length > 3 && <button className="session-more" onClick={() => setShowAllSessions(true)}>Lihat seluruh sesi <ChevronRight size={16} /></button>}</> : <p>Belum ada sesi tersimpan. Riwayat akan muncul di sini setelah Anda memulai pemantauan.</p>}
        </aside></div>
      </section>}
      </main>
    </section>

      {showAllSessions && <div className="session-dialog-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setShowAllSessions(false) }}>
        <section className="session-dialog" role="dialog" aria-modal="true" aria-label="Seluruh riwayat sesi">
          <header className="session-dialog-heading"><div><h2>Riwayat pemantauan</h2><small>{sessions.length} sesi tersimpan</small></div><button className="modal-close" aria-label="Tutup riwayat sesi" onClick={() => setShowAllSessions(false)}><X size={18} /></button></header>
          <div className="session-dialog-list">{sessions.map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => { setSelectedBatchId(session.batch_id); setShowAllSessions(false) }} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}</div>
          {hasMoreSessions && <button className="session-load-more" onClick={loadMoreSessions} disabled={loadingMoreSessions}>{loadingMoreSessions ? 'Memuat…' : 'Muat sesi berikutnya'}</button>}
        </section>
      </div>}

      {selected && page === 'live' && <div className="camera-modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) closeCamera() }}>
      <section className="camera-modal" role="dialog" aria-modal="true" aria-label={`Live ${selected.name}`}>
        <header className="modal-heading"><div><span className="section-label">Koridor {selected.approach}</span><h2>{selected.name}</h2><p>{selected.entry_direction}</p></div><button className="modal-close" aria-label="Tutup live camera" onClick={closeCamera}><X size={19} /></button></header>
        <div className="modal-content"><div className="modal-video-column">
          <div className="modal-video"><Player camera={selected} region={region} draftRegion={draftRegion} editingRegion={editingRegion} frameSize={frameSize} onRegionChange={value => { setDraftRegion(value); setRecordError('') }} /></div>
          <div className="modal-video-controls">
            {selected.lat !== null && selected.lng !== null && <a className="map-link" href={`https://maps.google.com/?q=${selected.lat},${selected.lng}`} target="_blank" rel="noreferrer">Buka lokasi <ArrowUpRight size={14} /></a>}
            {editingRegion ? <>
              <button className="button secondary-button" disabled={!draftRegion.points.length} onClick={() => { setDraftRegion({ points: [] }); setRecordError('') }}>Gambar ulang</button>
              <button className="button secondary-button" disabled={!draftRegion.points.length} onClick={() => { setDraftRegion({ points: draftRegion.points.slice(0, -1) }); setRecordError('') }}>Hapus titik terakhir</button>
              <button className="button secondary-button" onClick={cancelEditingRegion}>Batal</button>
              <button className="button primary-button" disabled={draftRegion.points.length < 3} onClick={saveRegion}>Simpan area</button>
            </> : <button className="button secondary-button" onClick={startEditingRegion}>Atur area hitung</button>}
          </div>
          {editingRegion && <p className="inline-hint">{draftRegion.points.length}/64 titik. Pilih Gambar ulang, lalu ketuk tepian jalan secara berurutan. Area menutup otomatis setelah tiga titik. Geser titik untuk mengoreksi, atau ketuk garis untuk menyisipkan titik.</p>}
          {recordError && <p className="inline-error" role="alert"><AlertCircle size={15} />{recordError}</p>}
        </div>
          <aside className="modal-stats" aria-label="Deteksi saat ini">
            <div className="modal-stat-heading"><span className="section-label">Objek di dalam area</span><strong>{stats?.status === 'live' ? Object.values(stats.visible_counts).reduce((sum, count) => sum + count, 0) : '–'}</strong><small>{stats?.status === 'live' ? 'Pada frame terakhir' : stats?.status === 'error' ? stats.error || 'Sumber terganggu' : 'Menunggu frame kamera'}</small></div>
            <dl className="object-counts">{[...VEHICLE_CLASSES, 'Pejalan Kaki', 'Unmotorized'].map(name => <div key={name}><dt>{name === 'Unmotorized' ? 'Non-motor' : name === 'Truck' ? 'Truk' : name}</dt><dd>{stats?.status === 'live' ? stats.visible_counts[name] ?? 0 : '–'}</dd></div>)}</dl>
            {activeCctvSource && <a className="map-link" href={`https://${activeCctvSource.host}`} target="_blank" rel="noreferrer">{activeCctvSource.label}<ArrowUpRight size={14} /></a>}
          </aside>
        </div>
      </section>
    </div>}
  </div>
}

export default App
