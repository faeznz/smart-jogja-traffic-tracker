import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { Activity, AlertCircle, ArrowUpRight, ArrowUp, Camera, ChevronRight, LayoutGrid, Map as MapIcon, Maximize, Minimize, Play, RefreshCw, Search, Settings, Trash2, X } from 'lucide-react'
import { getCameraThumbnail } from './cameraThumbnails'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'

type CameraInfo = { id: string | null; available: boolean; slug: string; name: string; camera_title: string | null; road_type: string; group: string; connected: boolean; featured: boolean; lat: number | null; lng: number | null; categories: string[]; approach: string; entry_direction: string; source: 'jogjaprov' | 'jogjakota' }
type Counts = Record<string, number>
type RecordingInfo = { id: number; status: string; started_at: string; stopped_at: string | null; crossed_counts: Counts; total_vehicles: number }
type RegionPoint = { x: number; y: number }
type Region = { points: RegionPoint[] }
type CameraStats = { status: string; error: string | null; source: string; count_direction: keyof typeof COUNT_DIRECTIONS | null; configured_direction?: keyof typeof COUNT_DIRECTIONS | null; visible_counts: Counts; recording: RecordingInfo | null; recording_active: boolean; frame_size: { width: number; height: number } | null; region: Region | null; saved_region: Region | null }
type MonitoringCamera = { slug: string; source: string; location?: [number, number] | null; status: string; counting_status: string; error: string | null; visible_counts: Counts; crossed_counts: Counts; total_vehicles: number }
type MonitoringSnapshot = { active: boolean; status: string; batch_id: string | null; count_method?: 'area' | 'direction' | 'area_direction'; requested_at: string | null; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; cameras: MonitoringCamera[] }
type SessionHistoryItem = { batch_id: string; requested_at: string; started_at: string | null; stopped_at: string | null; paused_since: string | null; paused_seconds: number; active_seconds: number; active: boolean; status: string; camera_count: number; crossed_counts: Counts; total_vehicles: number }
type AnalysisRoad = { slug: string; name: string } & (
  | { status: 'uncalibrated' | 'session_unavailable' | 'insufficient_duration' | 'calibration_mismatch' | 'legacy_session' }
  | { status: 'evaluated'; dj: number; smp_hour: number; capacity_smp_hour: number; potential_congestion: boolean; nearby_alternative?: { road_slug: string; road_name: string; dj: number; distance_m: number } | null }
)
type TrafficAnalysis = { roads: AnalysisRoad[]; minimum_active_seconds: number }
type SystemResources = { cpu_percent: number; ram_percent: number; gpu_percent: number | null; inference_mode: 'cpu' | 'gpu'; inference_provider: string; database_location: 'local' | 'cloud' }

const API = ''
const DIRECTIONS = ['Utara', 'Timur', 'Selatan', 'Barat']
const BEARINGS = [0, 90, 180, 270]
const VEHICLE_CLASSES = ['Sepeda Motor', 'Mobil', 'Kendaraan Berat']
const CCTV_SOURCES = {
  jogjaprov: { label: 'CCTV Pemprov DIY', host: 'cctv.jogjaprov.go.id' },
  jogjakota: { label: 'CCTV Pemkot Yogyakarta', host: 'cctvjss.jogjakota.go.id' },
}
const dateWib = (value: string) => new Intl.DateTimeFormat('id-ID', { weekday: 'long', day: '2-digit', month: 'long', year: 'numeric', timeZone: 'Asia/Jakarta' }).format(new Date(value))
const timeWib = (value: string) => new Intl.DateTimeFormat('id-ID', { hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Jakarta' }).format(new Date(value))
const durationLabel = (seconds: number) => `${Math.floor(seconds / 60)}m ${seconds % 60}s`

function ResourceStatus() {
  const [resources, setResources] = useState<SystemResources | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    let pending = false
    const refresh = async () => {
      if (document.hidden || pending) return
      pending = true
      try {
        const response = await fetch(`${API}/api/system/resources`, { signal: controller.signal })
        if (!response.ok) throw new Error('Status perangkat tidak tersedia')
        const data: SystemResources = await response.json()
        if (!controller.signal.aborted) setResources(data)
      } catch {
        if (!controller.signal.aborted) setResources(null)
      } finally {
        pending = false
      }
    }
    void refresh()
    const timer = window.setInterval(refresh, 5000)
    document.addEventListener('visibilitychange', refresh)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', refresh)
      controller.abort()
    }
  }, [])

  const percent = (value: number | null | undefined) => value == null ? '—' : `${Math.round(value)}%`
  const provider = resources?.inference_provider === 'CoreMLExecutionProvider' ? 'Core ML'
    : resources?.inference_provider === 'CUDAExecutionProvider' ? 'CUDA' : 'CPU'
  return <div className="resource-status" role="group" aria-label="Penggunaan sumber daya backend">
    <span title="Penggunaan CPU perangkat backend">CPU<strong>{percent(resources?.cpu_percent)}</strong></span>
    <span title="Penggunaan RAM perangkat backend">RAM<strong>{percent(resources?.ram_percent)}</strong></span>
    <span title="Penggunaan tertinggi dari GPU NVIDIA yang terbaca">GPU<strong>{percent(resources?.gpu_percent)}</strong></span>
    <span className={`resource-mode${resources?.inference_mode === 'gpu' ? ' is-gpu' : ''}`} title={resources ? `Mode inferensi YOLO: ${provider}` : 'Mode inferensi YOLO'}>Mode<strong>{resources?.inference_mode.toUpperCase() ?? '—'}</strong></span>
    <span title="Lokasi database yang digunakan backend">DB<strong>{resources?.database_location === 'cloud' ? 'Cloud' : resources?.database_location === 'local' ? 'Lokal' : '—'}</strong></span>
  </div>
}

function SessionSketch({ cameras, catalog, roads }: { cameras: MonitoringCamera[]; catalog: CameraInfo[]; roads: AnalysisRoad[] }) {
  const [surface, size] = useSurfaceSize<HTMLDivElement>()
  const width = size.width || 600, height = size.height || 330
  const points = cameras.flatMap(camera => {
    const entry = catalog.find(item => item.slug === camera.slug)
    const fallback = entry?.source === camera.source && entry.lat != null && entry.lng != null ? [entry.lat, entry.lng] : null
    const location = camera.location ?? fallback
    return location && location.every(Number.isFinite) ? [{ ...camera, name: entry?.name ?? camera.slug.replaceAll('-', ' '), lat: location[0], lng: location[1] }] : []
  })
  if (!points.length) return <div ref={surface} className="monitor-visual-empty" role="img" aria-label="Koordinat kamera belum tersedia"><MapIcon aria-hidden="true" /></div>

  const projected = points.map(point => ({ ...point, pixel: L.CRS.EPSG3857.latLngToPoint(L.latLng(point.lat, point.lng), 0) }))
  const bounds = L.bounds(projected.map(point => point.pixel))
  const center = bounds.getCenter(), extent = bounds.getSize()
  const minimumSpan = 256 * .004 / 360
  const scale = Math.min(width * .85 / Math.max(extent.x, minimumSpan), height * .79 / Math.max(extent.y, minimumSpan))
  const left = center.x - width / 2 / scale, top = center.y - height / 2 / scale
  const zoom = Math.max(0, Math.min(19, Math.round(Math.log2(scale))))
  const columns = 2 ** zoom, tileSpan = 256 / columns, tileSize = tileSpan * scale
  const tiles = []
  for (let y = Math.max(0, Math.floor(top / tileSpan)); y < Math.min(columns, Math.ceil((top + height / scale) / tileSpan)); y++) {
    for (let x = Math.floor(left / tileSpan); x < Math.ceil((left + width / scale) / tileSpan); x++) {
      const column = ((x % columns) + columns) % columns
      tiles.push({ key: `${zoom}/${x}/${y}`, url: `https://tile.openstreetmap.org/${zoom}/${column}/${y}.png`, x: (x * tileSpan - left) * scale, y: (y * tileSpan - top) * scale })
    }
  }
  const markers = projected.map((point, index) => ({ ...point, index: index + 1,
    x: (point.pixel.x - left) * scale, y: (point.pixel.y - top) * scale }))
  const redirects = roads.flatMap(road => {
    if (road.status !== 'evaluated' || !road.potential_congestion || !road.nearby_alternative) return []
    const from = markers.find(marker => marker.slug === road.slug)
    const to = markers.find(marker => marker.slug === road.nearby_alternative?.road_slug)
    return from && to ? [{ from, to }] : []
  })
  const heat = (count: number) => `hsl(${24 - 22 * Math.min(count / 250, 1)} 75% ${59 - 21 * Math.min(count / 250, 1)}%)`

  return <div className="session-sketch" ref={surface}>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Peta jalan, posisi CCTV, dan saran pengalihan arus">
      <defs><marker id="sketch-diversion-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 8 4 0 8Z" /></marker></defs>
      <g className="sketch-streets" aria-hidden="true">{tiles.map(tile => <image key={tile.key} href={tile.url} x={tile.x} y={tile.y} width={tileSize + .3} height={tileSize + .3} />)}</g>
      {redirects.map(({ from, to }) => {
        const dx = to.x - from.x, dy = to.y - from.y
        const length = Math.hypot(dx, dy)
        const bend = Math.max(18, Math.min(42, length * .24))
        const offset = Math.min(16, length / 3)
        const ux = length ? dx / length : 0, uy = length ? dy / length : -1
        return <path className="sketch-diversion" key={from.slug} markerEnd="url(#sketch-diversion-arrow)" d={length < 24
          ? `M${from.x - 9} ${from.y - 9} C${from.x - 32} ${from.y - 42} ${to.x + 32} ${to.y - 42} ${to.x + 9} ${to.y - 10}`
          : `M${from.x + ux * offset} ${from.y + uy * offset} Q${(from.x + to.x) / 2 - uy * bend} ${(from.y + to.y) / 2 + ux * bend} ${to.x - ux * offset} ${to.y - uy * offset}`} />
      })}
      {markers.map(marker => <g key={marker.slug} transform={`translate(${marker.x} ${marker.y})`}>
        <title>{marker.name}: {marker.total_vehicles.toLocaleString('id-ID')} kendaraan</title>
        <circle className="sketch-marker" r="12" style={{ fill: heat(marker.total_vehicles) }} />
        <text className="sketch-index" textAnchor="middle" dominantBaseline="central">{marker.index}</text>
      </g>)}
    </svg>
    <small className="sketch-attribution">© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors</small>
  </div>
}

function useSurfaceSize<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ width, height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, size] as const
}

function useSessionAnalysis(batchId: string | null, status: string) {
  const [result, setResult] = useState<{ batchId: string; data: TrafficAnalysis } | null>(null)
  const [failedBatch, setFailed] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!batchId) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      try {
        const response = await fetch(`${API}/api/monitoring/sessions/${encodeURIComponent(batchId)}/analysis`, { signal: controller.signal })
        if (!response.ok) throw new Error('Analisis tidak tersedia')
        const data = await response.json()
        if (controller.signal.aborted) return
        setResult({ batchId, data })
        setFailed(null)
        if (status === 'recording') timer = setTimeout(load, 10000)
      } catch {
        if (!controller.signal.aborted) setFailed(batchId)
      }
    }
    void load()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [batchId, attempt, status])
  return { result: result?.batchId === batchId ? result.data : null, failed: Boolean(batchId && failedBatch === batchId), retry: () => { setFailed(null); setAttempt(value => value + 1) } }
}

function SessionAnalysis({ result, failed, retry }: ReturnType<typeof useSessionAnalysis>) {
  const labels = {
    uncalibrated: 'Parameter DJ belum lengkap saat sesi dimulai. Lengkapi di Config, lalu mulai sesi baru.',
    legacy_session: 'Sesi ini dibuat sebelum kalibrasi dicatat. Mulai sesi baru untuk menghitung DJ.',
    session_unavailable: 'Menunggu data hitung aktif dari kamera, atau pilih sesi yang selesai.',
    insufficient_duration: `Durasi aktif kurang dari minimum ${durationLabel(result?.minimum_active_seconds ?? 0)}.`,
    calibration_mismatch: 'Sumber atau metode hitung sesi tidak cocok dengan kalibrasi. Periksa Config dan mulai sesi baru.',
  }
  const number = (value: number, digits: number) => value.toLocaleString('id-ID', { maximumFractionDigits: digits })
  return <section className="corridor-results traffic-analysis">
    <h2>Derajat kejenuhan ruas</h2>
    <p>DJ &gt; 0,85: berpotensi macet.</p>
    {failed ? <>
      <p className="inline-error" role="alert">Analisis sesi gagal dimuat.</p>
      <button className="button secondary-button" onClick={retry}>Muat ulang analisis</button>
    </> : !result ? <p role="status">Memuat analisis sesi…</p> : !result.roads.length ? <p>Sesi ini tidak memiliki data ruas untuk dianalisis.</p> :
      <ul className="analysis-roads">{[...result.roads].sort((a, b) => Number(b.status === 'evaluated' && b.potential_congestion) - Number(a.status === 'evaluated' && a.potential_congestion)).map(road =>
        <li key={road.slug}><details className="corridor-detail"><summary><strong>{road.name}</strong><b className={road.status === 'evaluated' && road.potential_congestion ? 'analysis-warning' : undefined}>
          {road.status === 'evaluated' ? `DJ ${number(road.dj, 4)}` : 'DJ belum tersedia'}</b></summary>
          <div className="monitor-card-detail">{road.status !== 'evaluated' ? <p>{labels[road.status]}</p> : <>
            <p>{road.potential_congestion ? 'Berpotensi macet' : 'Tidak melebihi ambang'}</p>
            <p>Volume {number(road.smp_hour, 2)} SMP/jam · Kapasitas {number(road.capacity_smp_hour, 2)} SMP/jam</p>
            {road.potential_congestion && <p>{road.nearby_alternative ? <>Ruas alternatif terdekat di koridor arah yang sama: <strong>{road.nearby_alternative.road_name}</strong> · DJ {Number(road.nearby_alternative.dj).toLocaleString('id-ID', { maximumFractionDigits: 3 })} · {road.nearby_alternative.distance_m.toLocaleString('id-ID')} m garis lurus antarkamera. Periksa akses sebelum mengalihkan arus.</> : 'Tidak ada ruas alternatif di koridor arah yang sama dengan DJ ≤ 0,85 dan koordinat yang tersedia pada sesi ini.'}</p>}
          </>}</div>
        </details></li>)}</ul>}
  </section>
}

type CameraSource = CameraInfo['source']
type CalibrationChoice = { slug: string; name: string; source: CameraSource }
type CalibrationDraft = { reference: string; capacity_smp_hour: string; direction: string; factors: Record<string, string> }
type CalibrationResponse = { calibration: (CalibrationDraft & { source: CameraSource }) | null; needs_heavy_factor?: boolean }
const COUNT_DIRECTIONS = {
  bawah_ke_atas: '↑ Ke atas', kanan_ke_kiri: '← Ke kiri', kiri_ke_kanan: '→ Ke kanan', atas_ke_bawah: '↓ Ke bawah',
}
const CLASS_LABELS = ['Sepeda motor', 'Mobil', 'Bus/truk']
const PKJI_PRESETS = [
  ['4/2-T · < 1.050 kendaraan/jam/lajur', '4-11', '0.40', '1.30'],
  ['4/2-T · > 1.050 kendaraan/jam/lajur', '4-11', '0.25', '1.20'],
  ['2/2-TT · < 6 m · < 1.800 kendaraan/jam dua arah', '4-10', '0.50', '1.30'],
  ['2/2-TT · < 6 m · > 1.800 kendaraan/jam dua arah', '4-10', '0.35', '1.20'],
  ['2/2-TT · > 6 m · < 1.800 kendaraan/jam dua arah', '4-10', '0.40', '1.30'],
  ['2/2-TT · > 6 m · > 1.800 kendaraan/jam dua arah', '4-10', '0.25', '1.20'],
] as const
const PKJI_URL = 'https://binamarga.pu.go.id/uploads/files/1942/09pbm2023-pedoman-kapasitas-jalan-indonesia-.pdf'
const CONFIG_TABS = [['source', 'Sumber'], ['area', 'Arah dan area'], ['parameters', 'Parameter']] as const
type ConfigTab = typeof CONFIG_TABS[number][0]

function CalibrationForm({ road, source, tab, onOpenCamera }: { road: CalibrationChoice; source: CameraSource; tab: ConfigTab; onOpenCamera?: () => void }) {
  const [data, setData] = useState<CalibrationResponse | null>(null)
  const [draft, setDraft] = useState<CalibrationDraft>({ reference: '', capacity_smp_hour: '', direction: '', factors: {} })
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const [busy, setBusy] = useState(false)
  const [reload, setReload] = useState(0)
  const url = `${API}/api/traffic-calibration/${encodeURIComponent(road.slug)}`

  useEffect(() => {
    const controller = new AbortController()
    fetch(`${url}?source=${source}`, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error()
      const result: CalibrationResponse = await response.json()
      if (controller.signal.aborted) return
      setData(result)
      if (result.calibration?.source === source) {
        const { reference, capacity_smp_hour, direction, factors } = result.calibration
        setDraft({ reference: reference ?? '', capacity_smp_hour: capacity_smp_hour ?? '', direction: Object.hasOwn(COUNT_DIRECTIONS, direction) ? direction : '', factors: factors ?? {} })
      }
    }).catch(() => { if (!controller.signal.aborted) setError('Kalibrasi gagal dimuat. Coba muat ulang.') })
    return () => controller.abort()
  }, [url, source, reload])

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!draft.direction || busy) return
    setBusy(true)
    setError('')
    setSaved(false)
    try {
      const { direction, factors, reference, capacity_smp_hour } = draft
      const dj = [reference, capacity_smp_hour, ...Object.values(factors)].some(value => value.trim())
      const response = await fetch(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source, direction, ...(dj ? { reference, capacity_smp_hour, factors } : {}) }) })
      const result = await response.json()
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : (result.detail?.[0]?.msg?.replace(/^Value error, /, '') ?? 'Periksa nilai pengaturan ruas.'))
      setData(result)
      setSaved(true)
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Kalibrasi gagal disimpan.') }
    finally { setBusy(false) }
  }

  const refresh = () => { setError(''); setData(null); setSaved(false); setReload(value => value + 1) }
  if (!data) return error ? <><p role="alert">{error}</p><button className="button secondary-button" onClick={refresh}>Muat ulang kalibrasi</button></> : <p role="status">Memuat kalibrasi ruas…</p>
  const calibration = data.calibration
  const update = (field: keyof Omit<CalibrationDraft, 'factors'>, value: string) => { setDraft(prev => ({ ...prev, [field]: value })); setSaved(false) }

  return <form className="calibration-form" hidden={tab === 'source'} onSubmit={submit}>
    {data.needs_heavy_factor && <p role="status">Faktor SMP bus dan truk sebelumnya berbeda. Isi satu faktor Bus/truk di tab Parameter dan simpan untuk menghitung DJ pada sesi baru.</p>}
    <div id="config-panel-area" role="tabpanel" aria-labelledby="config-tab-area" className="calibration-fields" hidden={tab !== 'area'}>
    <p>Pilih arah kendaraan sesuai tayangan kamera.</p>
    {calibration && calibration.source !== source && <p>Menyimpan sumber ini akan mengganti kalibrasi ruas dari {CCTV_SOURCES[calibration.source].label} untuk sesi baru.</p>}
    {onOpenCamera && <button className="button secondary-button" type="button" onClick={onOpenCamera}>Buka kamera dan atur area</button>}
    <fieldset disabled={busy}>
      <legend>Arah kendaraan pada gambar</legend>
      <div className="calibration-options">{Object.entries(COUNT_DIRECTIONS).map(([key, label]) => <label key={key}><input type="radio" name="calibration-direction" required checked={draft.direction === key} onChange={() => update('direction', key)} />{label}</label>)}</div>
    </fieldset>
    </div>
    <div id="config-panel-parameters" role="tabpanel" aria-labelledby="config-tab-parameters" className="calibration-fields" hidden={tab !== 'parameters'}>
    <fieldset className="calibration-presets" disabled={busy}>
      <legend>Template faktor SMP</legend>
      <p>Pilih sesuai tipe jalan, lebar jalur, dan volume lalu lintas. Bus dan truk memakai faktor kendaraan sedang (KS). <a href={PKJI_URL} target="_blank" rel="noreferrer">PKJI 2023, Tabel 4-10 dan 4-11</a>.</p>
      <ul>{PKJI_PRESETS.map(([label, table, motor, ks]) => <li key={label}>
        <button type="button" className="button secondary-button" onClick={() => {
          setDraft(prev => ({ ...prev, factors: { 'Sepeda Motor': motor, Mobil: '1', 'Kendaraan Berat': ks }, reference: prev.reference || `Faktor EMP: PKJI 2023 Tabel ${table}, ${label}; bus/truk sebagai KS.` }))
          setSaved(false)
        }}><strong>{label}</strong><span>Motor {motor.replace('.', ',')} · Bus/truk {ks.replace('.', ',')}</span></button>
      </li>)}</ul>
    </fieldset>
    <fieldset disabled={busy}>
      <legend>Parameter ruas</legend>
      <div className="calibration-grid">
        <label>Kapasitas (SMP/jam)<input type="number" min="0.000001" max="999999.999999" step="0.000001" value={draft.capacity_smp_hour} onChange={e => update('capacity_smp_hour', e.target.value)} /></label>
        <label className="calibration-wide">Sumber acuan<input maxLength={300} value={draft.reference} onChange={e => update('reference', e.target.value)} /></label>
      </div>
    </fieldset>
    <fieldset disabled={busy}>
      <legend>Faktor SMP per kelas</legend>
      <div className="calibration-grid">{VEHICLE_CLASSES.map((name, index) => <label key={name}>{CLASS_LABELS[index]}<input type="number" min="0.000001" max="100" step="any" value={draft.factors[name] ?? ''} onChange={event => { const value = event.target.value; setDraft(prev => ({ ...prev, factors: { ...prev.factors, [name]: value } })); setSaved(false) }} /></label>)}</div>
    </fieldset>
    </div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {saved && <p role="status">Pengaturan tersimpan. Sesi yang sedang berjalan tetap memakai arah saat dimulai.</p>}
    <div className="calibration-actions">
      <button type="submit" className="button primary-button" disabled={!draft.direction || busy}>{busy ? 'Menyimpan…' : 'Simpan pengaturan'}</button>
      {!draft.direction && tab === 'parameters' && <p>Pilih arah kendaraan di tab Arah dan area sebelum menyimpan.</p>}
      {error && <button type="button" className="button secondary-button" onClick={refresh}>Muat ulang kalibrasi</button>}
    </div>
  </form>
}

function CalibrationEditor({ cameras, onOpenCamera }: { cameras: CameraInfo[]; onOpenCamera: (camera: CameraInfo) => void }) {
  const [roads, setRoads] = useState<CalibrationChoice[] | null>(null)
  const [query, setQuery] = useState('')
  const [selection, setSelection] = useState<{ slug: string; source: CameraSource } | null>(null)
  const [tab, setTab] = useState<ConfigTab>('area')
  const [error, setError] = useState(false)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    fetch(`${API}/api/traffic-calibration`, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error()
      const result: { roads: CalibrationChoice[] } = await response.json()
      if (!controller.signal.aborted) setRoads(result.roads)
    }).catch(() => { if (!controller.signal.aborted) setError(true) })
    return () => controller.abort()
  }, [retry])
  const road = roads?.find(item => item.slug === selection?.slug)
  const source = selection?.source
  const camera = cameras.find(item => item.slug === road?.slug && item.source === source && item.available)
  const filteredRoads = roads?.filter(item => item.name.toLowerCase().includes(query.trim().toLowerCase()))
  return <section className="calibration-editor config-page" aria-labelledby="calibration-heading">
    <div className="calibration-layout">
      <aside className="calibration-sidebar" aria-labelledby="calibration-roads-heading">
        <h2 id="calibration-roads-heading">Ruas jalan</h2>
      {error ? <><p role="alert">Daftar ruas gagal dimuat.</p><button className="button secondary-button" onClick={() => { setError(false); setRetry(value => value + 1) }}>Muat ulang daftar</button></>
        : !roads ? <p role="status">Memuat daftar ruas…</p>
        : !roads.length ? <p>Belum ada ruas dalam katalog.</p>
        : <>
          <label className="calibration-search"><Search size={16} aria-hidden="true" /><input type="search" aria-label="Cari ruas" placeholder="Cari ruas" value={query} onChange={event => setQuery(event.target.value)} /></label>
          {filteredRoads?.length ? <ul className="calibration-road-list">{filteredRoads.map(item => <li key={item.slug}><button type="button" aria-pressed={item.slug === road?.slug} onClick={() => { if (item.slug !== road?.slug) setSelection({ slug: item.slug, source: item.source }) }}>{item.name}<ChevronRight size={16} aria-hidden="true" /></button></li>)}</ul> : <p role="status">Tidak ada ruas yang cocok.</p>}
        </>}
      </aside>
      <div className="calibration-body">
        <header className="monitoring-heading"><div><h1 id="calibration-heading">{road?.name ?? 'Kalibrasi ruas'}</h1></div></header>
        {road && source ? <>
          <div className="calibration-tabs" role="tablist" aria-label="Pengaturan ruas">
            {CONFIG_TABS.map(([id, label], index) => <button key={id} type="button" role="tab" id={`config-tab-${id}`} aria-controls={`config-panel-${id}`} aria-selected={tab === id} tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)} onKeyDown={event => {
              const count = CONFIG_TABS.length
              const next = { ArrowRight: (index + 1) % count, ArrowLeft: (index + count - 1) % count, Home: 0, End: count - 1 }[event.key]
              if (next === undefined) return
              event.preventDefault()
              const nextId = CONFIG_TABS[next][0]
              setTab(nextId)
              document.getElementById(`config-tab-${nextId}`)?.focus()
            }}>{label}</button>)}
          </div>
          <div id="config-panel-source" role="tabpanel" aria-labelledby="config-tab-source" className="calibration-fields" hidden={tab !== 'source'}>
            <fieldset className="calibration-source" aria-label="Sumber kamera">
            <div className="calibration-options">{(Object.keys(CCTV_SOURCES) as CameraSource[]).map(key => <label key={key}><input type="radio" name="calibration-source" checked={source === key} onChange={() => setSelection({ slug: road.slug, source: key })} />{CCTV_SOURCES[key].label}</label>)}</div>
            </fieldset>
            <p>Setelah memilih sumber, buka Arah dan area untuk memeriksa arah lalu simpan pengaturan.</p>
          </div>
          <CalibrationForm key={`${road.slug}:${source}`} road={road} source={source} tab={tab} onOpenCamera={camera ? () => onOpenCamera(camera) : undefined} />
        </> : <p>Pilih ruas dari daftar untuk melihat pengaturannya.</p>}
      </div>
    </div>
  </section>
}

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

function CameraDirectionControl({ slug, stats }: { slug: string; stats: CameraStats | null }) {
  const [message, setMessage] = useState('')
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState<{ direction: keyof typeof COUNT_DIRECTIONS; previous: CameraStats['configured_direction'] } | null>(null)
  const current = saved && stats?.configured_direction === saved.previous ? saved.direction : stats?.configured_direction
  const save = async (direction: keyof typeof COUNT_DIRECTIONS) => {
    if (!stats || busy) return
    setBusy(true)
    setMessage('')
    setFailed(false)
    try {
      const response = await fetch(`${API}/api/traffic-calibration/${encodeURIComponent(slug)}/direction`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source: stats.source, direction }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Arah gagal disimpan.')
      setSaved({ direction, previous: stats.configured_direction })
      setMessage(stats.recording_active ? 'Arah tersimpan untuk sesi berikutnya.' : 'Arah hitung tersimpan.')
    } catch (error) {
      setFailed(true)
      setMessage(error instanceof Error ? error.message : 'Arah gagal disimpan.')
    } finally { setBusy(false) }
  }
  return <section className="camera-direction" aria-label="Arah hitung">
    <h3>Arah hitung</h3>
    <p>Pilih arah kendaraan pada tayangan.</p>
    <div className="camera-direction-grid" role="group" aria-label="Pilih arah kendaraan">{(Object.keys(COUNT_DIRECTIONS) as (keyof typeof COUNT_DIRECTIONS)[]).map(direction =>
      <button key={direction} type="button" aria-pressed={current === direction} disabled={!stats || busy} onClick={() => void save(direction)}>{COUNT_DIRECTIONS[direction]}</button>)}</div>
    {message && <p className={failed ? 'inline-error' : undefined} role={failed ? 'alert' : 'status'}>{message}</p>}
  </section>
}

function Player({ camera, stats, onAreaSaved }: { camera: CameraInfo; stats: CameraStats | null; onAreaSaved: (region: Region, source: string) => void }) {
  const [state, setState] = useState('Menghubungkan ke kamera')
  const [draft, setDraft] = useState<RegionPoint[] | null>(null)
  const [cursor, setCursor] = useState({ x: .5, y: .5 })
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const overlay = useRef<SVGSVGElement>(null)
  const frame = stats?.frame_size
  const points = draft ?? stats?.region?.points ?? []
  const addPoint = (point: RegionPoint) => setDraft(current => current && current.length < 64 ? [...current, point] : current)
  const save = async () => {
    if (!draft || draft.length < 3 || !stats || busy) return
    setBusy(true)
    setMessage('')
    try {
      const response = await fetch(`${API}/api/cameras/${encodeURIComponent(camera.slug)}/region?source=${stats.source}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ points: draft }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Periksa bentuk area lalu coba lagi.')
      onAreaSaved(result.region, stats.source)
      setDraft(null)
      setMessage(stats.recording_active ? 'Area tersimpan untuk sesi berikutnya.' : 'Area deteksi tersimpan.')
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Area gagal disimpan.') }
    finally { setBusy(false) }
  }
  const url = camera ? `${API}/api/cameras/${encodeURIComponent(camera.slug)}/tracking.mjpeg?source=${camera.source}` : undefined

  useEffect(() => setState(camera ? 'Menghubungkan ke kamera' : 'Pilih titik akses'), [camera?.slug, camera?.source])

  return <><div className="video-frame">
    {camera ? <>
      <img key={url} className="tracking-feed" src={url} alt={`Deteksi kendaraan pada ${camera.name}`} onLoad={() => setState('Deteksi aktif')} onError={() => setState('Menyambungkan ulang')} />
      {frame && (draft || points.length > 0) && <svg ref={overlay} className={`detection-area${draft && !busy ? ' editing' : ''}`} viewBox={`0 0 ${frame.width} ${frame.height}`} tabIndex={draft && !busy ? 0 : undefined} aria-label="Area deteksi. Gunakan tombol panah untuk memindahkan kursor dan Enter untuk menambah titik."
        onClick={event => {
          if (!draft || busy) return
          const matrix = event.currentTarget.getScreenCTM()
          if (!matrix) return
          const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
          const x = point.x / frame.width, y = point.y / frame.height
          if (x >= 0 && x <= 1 && y >= 0 && y <= 1) addPoint({ x, y })
        }}
        onKeyDown={event => {
          if (!draft || busy) return
          const delta = { ArrowLeft: [-.02, 0], ArrowRight: [.02, 0], ArrowUp: [0, -.02], ArrowDown: [0, .02] }[event.key]
          if (event.key === 'Enter') { event.preventDefault(); addPoint(cursor) }
          if (delta) {
            event.preventDefault()
            setCursor(p => ({ x: Math.max(0, Math.min(1, p.x + delta[0])), y: Math.max(0, Math.min(1, p.y + delta[1])) }))
          }
        }}>
        {points.length >= 3 ? <polygon points={points.map(p => `${p.x * frame.width},${p.y * frame.height}`).join(' ')} /> : <polyline points={points.map(p => `${p.x * frame.width},${p.y * frame.height}`).join(' ')} />}
        {draft && points.map((p, index) => <g className="area-vertex" key={index} transform={`translate(${p.x * frame.width} ${p.y * frame.height})`}>
          <circle r={Math.min(frame.width, frame.height) * .014} /><text textAnchor="middle" dominantBaseline="central" fontSize={Math.min(frame.width, frame.height) * .016}>{index + 1}</text>
        </g>)}
        {draft && <circle className="area-cursor" cx={cursor.x * frame.width} cy={cursor.y * frame.height} r={Math.min(frame.width, frame.height) * .014} />}
      </svg>}
      <div className="video-status"><span className={state === 'Deteksi aktif' ? 'status-dot live' : 'status-dot'} />{state === 'Deteksi aktif' ? 'LIVE · YOLO26s 960' : state}</div>
    </> : <div className="video-empty"><div className="empty-camera"><Camera size={24} /></div><strong>Pilih titik akses untuk memulai</strong><span>Video dan deteksi kendaraan akan ditampilkan di sini</span></div>}
    <span className="video-watermark">ARUS JOGJA <i>·</i> ATCS</span>
  </div>
  <section className="camera-area-editor" aria-label="Editor area deteksi">
    <div className="camera-area-heading"><h3>Area deteksi</h3><span>{draft ? `${draft.length} titik` : stats?.saved_region ? 'Area tersimpan' : 'Belum diatur'}</span></div>
    <p>{draft ? 'Tandai minimal tiga titik di tepi jalur secara berurutan. Gunakan tombol panah dan Enter jika memakai keyboard.' : 'Tandai bagian jalan yang ingin dihitung pada tayangan.'}</p>
  <div className="modal-video-controls">
    {draft ? <>
      <button className="button secondary-button" disabled={busy || !draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Urungkan titik</button>
      <button className="button secondary-button" disabled={busy || !draft.length} onClick={() => { setDraft([]); overlay.current?.focus() }}>Gambar ulang</button>
      <button className="button secondary-button" disabled={busy} onClick={() => { setDraft(null); setMessage('') }}>Batal</button>
      <button className="button primary-button" disabled={busy || draft.length < 3} onClick={save}>{busy ? 'Menyimpan…' : 'Simpan area'}</button>
    </> : <button className="button secondary-button" disabled={!frame || stats?.status !== 'live'} onClick={() => { setDraft(stats?.saved_region?.points ?? []); setMessage(''); requestAnimationFrame(() => overlay.current?.focus()) }}>Atur area deteksi</button>}
  </div>
  {message && <p className="inline-hint" role="status">{message}</p>}
  </section>
  </>
}

function CameraPreview({ camera }: { camera: CameraInfo }) {
  const preview = useRef<HTMLSpanElement>(null)
  const [image, setImage] = useState<string | null>()
  const [loaded, setLoaded] = useState(false)
  const url = `${API}/api/cameras/${encodeURIComponent(camera.slug)}/snapshot.jpg?source=${camera.source}`
  useEffect(() => {
    if (!camera.available || !preview.current) return
    let mounted = true
    const load = () => {
      void getCameraThumbnail(url).then(
        src => { if (mounted) setImage(src) },
        () => { if (mounted) setImage(null) },
      )
    }
    if (typeof IntersectionObserver === 'undefined') {
      load()
      return () => { mounted = false }
    }
    const observer = new IntersectionObserver(entries => {
      if (mounted && entries.some(entry => entry.isIntersecting)) {
        observer.disconnect()
        load()
      }
    }, { rootMargin: '200px' })
    observer.observe(preview.current)
    return () => { mounted = false; observer.disconnect() }
  }, [camera.available, url])

  return <span ref={preview} className="tile-preview">
    {camera.available && image ? <img src={image} alt={`Cuplikan CCTV ${camera.name}`} onLoad={() => setLoaded(true)} onError={() => { setImage(null); setLoaded(false) }} /> :
      <span className="tile-placeholder"><Camera size={27} />{!camera.available ? <small>CCTV belum tersedia</small> : image === null ? <small>Cuplikan gagal dimuat</small> : null}</span>}
    {camera.available && <span className="tile-play"><Play size={18} fill="currentColor" /></span>}
    <span className={`tile-live ${loaded ? '' : 'is-offline'}`}>{loaded ? 'Cuplikan' : !camera.available ? 'Belum tersedia' : image === null ? 'Gangguan' : 'Menunggu gambar'}</span>
  </span>
}

function CameraTile({ camera, featured = false, onClick }: { camera: CameraInfo; featured?: boolean; onClick: () => void }) {
  const source = CCTV_SOURCES[camera.source]
  return <button className={`camera-tile${featured ? ' featured-camera' : ''}`} disabled={!camera.available} onClick={onClick} aria-label={camera.available ? `Buka live ${camera.name}` : `${camera.name}: ${camera.entry_direction}`}>
    <CameraPreview key={`${camera.slug}:${camera.source}:${camera.available}`} camera={camera} />
    <span className="tile-caption"><span>{featured && <small>Koridor {camera.approach.toLowerCase()}</small>}<strong>{camera.name}</strong><small>{camera.entry_direction}</small></span></span>
    {featured ? <span className="watch-camera"><Play size={14} fill="currentColor" /> Buka kamera</span> : <span className="tile-tags"><span>{camera.approach}</span>{camera.available && <span>{source.label}</span>}</span>}
  </button>
}

function CameraSlider({ cameras, active, onOpen }: { cameras: CameraInfo[]; active: boolean; onOpen: (c: CameraInfo) => void }) {
  const [index, setIndex] = useState(0)
  const [reduceMotion] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [focused, setFocused] = useState(false)
  const count = cameras.length
  useEffect(() => {
    if (!active || reduceMotion || focused || count < 2) return
    const timer = window.setInterval(() => {
      if (!document.hidden) setIndex(i => (i + 1) % count)
    }, 10000)
    return () => window.clearInterval(timer)
  }, [active, reduceMotion, focused, count])
  const camera = cameras[index % count]
  return <section className="camera-slider" aria-label="Cuplikan kamera">
    <div onFocus={() => setFocused(true)} onBlur={() => setFocused(false)}>
      <CameraTile key={camera.slug} camera={camera} featured onClick={() => onOpen(camera)} />
    </div>
    <span className="slide-counter" aria-label={`Kamera ${index % count + 1} dari ${count}`}>{index % count + 1}/{count}</span>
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

function LiveGridFeed({ frame, failed, name, retry }: { frame?: string; failed: boolean; name: string; retry: () => void }) {
  return <div className="live-grid-feed">
    {frame && !failed ? <img src={`data:image/jpeg;base64,${frame}`} alt={`Tayangan ${name}`} /> : <div className="live-grid-message">
      {failed ? <button className="live-grid-retry" aria-label={`Muat ulang ${name}`} title={`Tayangan gagal dimuat. Muat ulang ${name}.`} onClick={retry}><RefreshCw size={20} aria-hidden="true" /></button> : <span role="status" aria-label={`Menghubungkan ke ${name}`}><RefreshCw className="live-grid-spinner" size={20} aria-hidden="true" /></span>}
    </div>}
  </div>
}

function useCameraGridStream(query: string) {
  const [frames, setFrames] = useState<Record<string, string | false>>({})
  const [offline, setOffline] = useState(false)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    setFrames({})
    setOffline(false)
    if (!query) return
    const stream = new EventSource(`${API}/api/camera-grid/stream?${query}`)
    stream.onopen = () => setOffline(false)
    stream.onerror = () => { setFrames({}); setOffline(true) }
    stream.addEventListener('frame', (event: MessageEvent<string>) => {
      const separator = event.data.indexOf(':')
      const slug = event.data.slice(0, separator)
      const jpeg = event.data.slice(separator + 1)
      setFrames(current => ({ ...current, [slug]: jpeg }))
    })
    stream.addEventListener('camera-error', (event: MessageEvent<string>) => {
      setFrames(current => ({ ...current, [event.data]: false }))
    })
    return () => stream.close()
  }, [query, attempt])
  return { frames, offline, retry: () => setAttempt(value => value + 1) }
}

function MonitoringLiveGrid({ catalog, snapshot, activeBatchId }: { catalog: CameraInfo[]; snapshot: MonitoringSnapshot; activeBatchId: string | null }) {
  const [surface, size] = useSurfaceSize<HTMLDivElement>()
  const [otherSession, setOtherSession] = useState<MonitoringSnapshot | null>(null)
  const [sessionError, setSessionError] = useState(false)
  const otherBatchId = activeBatchId && activeBatchId !== snapshot.batch_id ? activeBatchId : null
  useEffect(() => {
    if (!otherBatchId) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    const refresh = async () => {
      try {
        const response = await fetch(`${API}/api/monitoring?batch_id=${encodeURIComponent(otherBatchId)}`, { signal: controller.signal })
        if (!response.ok) throw new Error()
        const result: MonitoringSnapshot = await response.json()
        if (!controller.signal.aborted) { setOtherSession(result); setSessionError(false) }
      } catch {
        if (!controller.signal.aborted) setSessionError(true)
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 2500)
      }
    }
    void refresh()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [otherBatchId])
  const liveSession = snapshot.active ? snapshot : otherBatchId && otherSession?.batch_id === otherBatchId && otherSession.active ? otherSession : null
  const waitingForSession = Boolean(otherBatchId && !liveSession && otherSession?.batch_id !== otherBatchId)
  const cameras = liveSession ? liveSession.cameras.map(row => {
    const camera = catalog.find(item => item.slug === row.slug)
    return { slug: row.slug, source: row.source, name: camera?.name ?? row.slug.replaceAll('-', ' ') }
  }) : waitingForSession ? [] : catalog.filter(camera => camera.available)
  const query = new URLSearchParams(cameras.map(camera => ['camera', `${camera.slug}:${camera.source}`])).toString()
  const { frames, offline, retry } = useCameraGridStream(query)
  const columns = Math.max(1, Math.min(cameras.length, Math.ceil(Math.sqrt(cameras.length * (size.width || 600) / (size.height || 400) / (16 / 9)))))
  return <div className="monitor-live-surface" ref={surface}>
    {cameras.length ? <ul className="monitor-live-grid" aria-label="Tayangan CCTV langsung" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, gridTemplateRows: `repeat(${Math.ceil(cameras.length / columns)}, minmax(0, 1fr))` }}>{cameras.map(camera => <li key={camera.slug} title={camera.name}>
      <LiveGridFeed frame={frames[camera.slug] || undefined} failed={offline || frames[camera.slug] === false} name={camera.name} retry={retry} />
    </li>)}</ul> : <div className="monitor-visual-empty" role="status" aria-label={sessionError && otherBatchId ? 'Data sesi aktif gagal dimuat. Mencoba lagi.' : waitingForSession ? 'Memuat kamera peserta sesi aktif' : 'Belum ada kamera tersedia'}><Camera aria-hidden="true" /></div>}
  </div>
}

function App() {
  const [monitorView, setMonitorView] = useState<'camera' | 'maps'>('camera')
  const [monitorPanel, setMonitorPanel] = useState<'summary' | 'dj' | 'history'>('summary')
  const monitorWorkspace = useRef<HTMLDivElement>(null)
  const [workspaceFullscreen, setWorkspaceFullscreen] = useState(false)
  const [workspaceError, setWorkspaceError] = useState(false)
  useEffect(() => {
    const sync = () => setWorkspaceFullscreen(Boolean(monitorWorkspace.current && document.fullscreenElement === monitorWorkspace.current))
    document.addEventListener('fullscreenchange', sync)
    return () => document.removeEventListener('fullscreenchange', sync)
  }, [])
  const toggleWorkspaceFullscreen = async () => {
    setWorkspaceError(false)
    try {
      if (workspaceFullscreen) await document.exitFullscreen()
      else await monitorWorkspace.current?.requestFullscreen()
    } catch { setWorkspaceError(true) }
  }
  const viewSession = (batchId: string) => {
    setSelectedBatchId(batchId)
    setMonitorView('maps')
    setMonitorPanel('summary')
    setShowAllSessions(false)
  }
  const [page, setPage] = useState<'live' | 'monitoring' | 'config'>('live')
  const [catalog, setCameras] = useState<CameraInfo[]>([])
  const [selected, setSelected] = useState<CameraInfo | null>(null)
  const [search, setSearch] = useState('')
  const [direction, setDirection] = useState('Semua koridor')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [stats, setStats] = useState<CameraStats | null>(null)
  const [recordError, setRecordError] = useState('')
  const [monitoring, setMonitoring] = useState<MonitoringSnapshot>({ active: false, status: 'empty', batch_id: null, requested_at: null, started_at: null, stopped_at: null, paused_since: null, paused_seconds: 0, active_seconds: 0, cameras: [] })
  const analysis = useSessionAnalysis(page === 'monitoring' ? monitoring.batch_id : null, monitoring.status)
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
        if (!stopped) setStats(value)
      } catch { /* Retain the last known status while the feed reconnects. */ }
      finally { if (!stopped) timer = window.setTimeout(refresh, 500) }
    }
    refresh()
    return () => { stopped = true; window.clearTimeout(timer) }
  }, [selected?.slug, selected?.source])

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
    setSelected(null)
    setStats(null)
    setRecordError('')
  }
  const openCamera = (camera: CameraInfo) => {
    closeCamera()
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
      const focusable = dialog.querySelectorAll<HTMLElement | SVGElement>('button:not(:disabled), a[href], input, svg[tabindex="0"]')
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
          <button className={page === 'config' ? 'nav-active' : ''} aria-current={page === 'config' ? 'page' : undefined} onClick={() => { closeCamera(); setPage('config') }}><Settings className="config-icon" size={17} aria-hidden="true" /><span>Config</span></button>
        </nav>
        <ResourceStatus />
      </header>

      <main className={`main-screen show-${page}`}>
      {page === 'live' && <section className="live-page" aria-label="Katalog kamera">
        <div className="gallery-toolbar">
          <div className="camera-filters" role="group" aria-label="Filter arah koridor">{['Semua koridor', ...DIRECTIONS].map((name, i) => <button key={name} aria-pressed={direction === name} onClick={() => setDirection(name)}><span>{i ? <ArrowUp size={24} style={{transform: `rotate(${BEARINGS[i - 1]}deg)`}} /> : <LayoutGrid size={22} />}</span>{i ? name : 'Semua'}</button>)}</div>
          <div className="gallery-actions">
            <label className="camera-search"><Search size={17} aria-hidden="true" /><input type="search" value={search} onChange={event => setSearch(event.target.value)} placeholder="Cari jalan atau simpang" aria-label="Cari jalan atau simpang" /></label>
            <button className="icon-button" aria-label="Segarkan daftar kamera" onClick={loadCameras} disabled={loading}><RefreshCw size={16} className={loading ? 'spin' : ''} /></button>
          </div>
        </div>
        {loading ? <div className="grid-message" role="status">Memuat katalog CCTV…</div> : error ? <div className="grid-message error" role="alert"><AlertCircle size={18} />{error}. Coba segarkan daftar.</div> : !filtered.length ? <div className="grid-message">Tidak ada kamera yang cocok. Coba nama lain atau pilih Semua.</div> : <>
          <div className={availableCameras.length ? 'spotlight-row' : ''}>
            {!!availableCameras.length && <CameraSlider key={availableCameras.map(c => c.slug).join(':')} cameras={availableCameras} active={!selected} onOpen={openCamera} />}
            <CorridorMap cameras={filtered} onOpen={openCamera} />
          </div>
          {DIRECTIONS.map(name => {
            const group = filtered.filter(camera => camera.approach === name)
            return group.length > 0 && <section key={name} className="gallery"><div className="shelf-heading"><h2>Koridor {name}</h2></div><div className="camera-grid">{group.map(camera => <CameraTile key={camera.slug} camera={camera} onClick={() => openCamera(camera)} />)}</div></section>
          })}
        </>}
      </section>}

      {page === 'monitoring' && <section className="monitoring-page">
        <div ref={monitorWorkspace} className="monitor-layout"><div className="monitor-content">
          {monitorView === 'camera' ? <MonitoringLiveGrid catalog={catalog} snapshot={monitoring} activeBatchId={activeBatchId} /> :
            <SessionSketch cameras={monitoring.cameras} catalog={catalog} roads={analysis.failed ? [] : analysis.result?.roads ?? []} />}
        </div><aside className="session-rail" aria-label="Ringkasan dan riwayat pemantauan" tabIndex={0}>
          <header className="monitor-side-heading"><h1>Pemantauan</h1>{selectedSession && <p>{sessionDate(selectedSession)} · {sessionTimeRange(selectedSession)}</p>}</header>
          <div className="monitor-live-actions">
            <button className={`button record-button ${activeBatchId ? 'stop-button' : 'primary-button'}`} disabled={monitoringBusy || monitorState !== 'ready' || (!activeBatchId && !catalog.some(c => c.available))} onClick={toggleMonitoring}><span className={activeBatchId ? 'record-dot active' : 'record-dot'} />{monitoringBusy ? 'Memproses…' : activeBatchId ? 'Hentikan sesi aktif' : 'Mulai pemantauan'}</button>
          </div>
        {(recordError || monitorState === 'error' || error) && <p className="inline-error" role="alert"><AlertCircle size={16} />{recordError || error || 'Status sesi belum dapat diperbarui. Mencoba lagi…'}</p>}
          <div className="monitor-workspace-toolbar">
            <div className="monitor-switch" role="group" aria-label="Tampilan Pemantauan">
              <button type="button" aria-pressed={monitorView === 'camera'} onClick={() => setMonitorView('camera')}>Kamera</button>
              <button type="button" aria-pressed={monitorView === 'maps'} onClick={() => setMonitorView('maps')}>Maps</button>
            </div>
            {document.fullscreenEnabled && <button type="button" className="button secondary-button" onClick={toggleWorkspaceFullscreen}>{workspaceFullscreen ? <Minimize size={16} aria-hidden="true" /> : <Maximize size={16} aria-hidden="true" />}{workspaceFullscreen ? 'Keluar layar penuh' : 'Layar penuh'}</button>}
          </div>
          {workspaceError && <p className="inline-error" role="status">Browser tidak bisa membuka layar penuh.</p>}
          <div className="monitor-switch" role="group" aria-label="Panel sesi">
            <button type="button" aria-pressed={monitorPanel === 'summary'} onClick={() => setMonitorPanel('summary')}>Summary</button>
            <button type="button" aria-pressed={monitorPanel === 'dj'} onClick={() => setMonitorPanel('dj')}>Derajat Kejenuhan</button>
            <button type="button" aria-pressed={monitorPanel === 'history'} onClick={() => setMonitorPanel('history')}>Riwayat</button>
          </div>
          {monitorPanel === 'summary' ? <>
          <section className="volume-sheet" aria-label="Ringkasan sesi">
            <div className="volume-lead"><span>{monitorState === 'loading' ? 'Memuat sesi…' : batchStatusLabel[monitoring.status] || 'Belum ada sesi'}</span>
              {monitoring.batch_id ? <><strong>{totalMonitored.toLocaleString('id-ID')}</strong><p>{monitoring.count_method === 'area_direction' ? 'kendaraan searah di area deteksi' : monitoring.count_method === 'direction' ? 'kendaraan searah · metode tanpa area' : 'kendaraan melintas · metode area hitung'}</p></> : <p>Atur arah dan area deteksi sebelum memulai sesi.</p>}
            </div>
            <dl className="volume-facts"><div><dt>{monitoring.active ? 'Kamera siap' : 'Kamera peserta'}</dt><dd>{monitoring.active ? `${readyCameras} / ${monitoring.cameras.length}` : monitoring.batch_id ? monitoring.cameras.length : loading || error ? '…' : cameras.length}</dd></div>
              <div><dt>Durasi hitung</dt><dd>{monitoring.batch_id ? durationLabel(monitoring.active_seconds) : 'Belum mulai'}</dd></div>
              {monitoring.active && <div><dt>Kamera bermasalah</dt><dd>{failedCameras}</dd></div>}
            </dl>
          </section>
          {monitoring.batch_id && <section className="corridor-results"><h2>Hasil per koridor</h2>
              {monitorView === 'maps' && <p>Merah menunjukkan jumlah kendaraan. Panah putus-putus menandai ruas alternatif, bukan lintasan jalan.</p>}
              <div className="monitor-corridor-grid">{[...DIRECTIONS, 'Arsip'].map(direction => {
                const group = cameras.filter(c => c.approach === direction)
                if (!group.length) return direction === 'Arsip' ? null : <div className="monitor-corridor-empty" key={direction}><strong>{direction}</strong><small>Tidak dipantau</small></div>
                const total = group.reduce((n, c) => n + (resultsBySlug.get(c.slug)?.total_vehicles ?? 0), 0)
                return <details className={`corridor-detail${direction === 'Arsip' ? ' monitor-corridor-archive' : ''}`} key={direction}><summary><strong>{direction}</strong><b>{total.toLocaleString('id-ID')} kendaraan</b></summary>
                  <ul>{group.map(c => { const row = resultsBySlug.get(c.slug); return <li key={c.slug}><div><strong>{c.name}</strong><small>{c.entry_direction}</small></div>{row && <div className="corridor-count"><strong>{row.total_vehicles.toLocaleString('id-ID')} kendaraan</strong><small>{VEHICLE_CLASSES.map((k, i) => `${CLASS_LABELS[i]} ${row.crossed_counts[k] ?? 0}`).join(' · ')}</small><small>{row.error || cameraCountingLabel(row)}</small></div>}</li> })}</ul>
                </details>
              })}</div>
          </section>}
          </> : monitorPanel === 'dj' ? monitoring.batch_id ? <SessionAnalysis {...analysis} /> : <p>Mulai sesi untuk melihat derajat kejenuhan ruas.</p> : sessions.length ? <>{sessions.slice(0, 3).map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => viewSession(session.batch_id)} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}
            {sessions.length > 3 && <button className="session-more" onClick={() => { if (workspaceFullscreen) void document.exitFullscreen().catch(() => {}); setShowAllSessions(true) }}>Lihat seluruh sesi <ChevronRight size={16} /></button>}</> : <p>Belum ada sesi tersimpan. Riwayat akan muncul di sini setelah Anda memulai pemantauan.</p>}
        </aside></div>
      </section>}
      {page === 'config' && <CalibrationEditor cameras={catalog} onOpenCamera={openCamera} />}
      </main>
    </section>

      {showAllSessions && <div className="session-dialog-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setShowAllSessions(false) }}>
        <section className="session-dialog" role="dialog" aria-modal="true" aria-label="Seluruh riwayat sesi">
          <header className="session-dialog-heading"><div><h2>Riwayat pemantauan</h2><small>{sessions.length} sesi tersimpan</small></div><button className="modal-close" aria-label="Tutup riwayat sesi" onClick={() => setShowAllSessions(false)}><X size={18} /></button></header>
           <div className="session-dialog-list">{sessions.map(session => <SessionCard key={session.batch_id} session={session} selected={session.batch_id === selectedBatchId} onSelect={() => viewSession(session.batch_id)} onDelete={() => deleteSession(session)} deleting={deletingBatchId === session.batch_id} />)}</div>
          {hasMoreSessions && <button className="session-load-more" onClick={loadMoreSessions} disabled={loadingMoreSessions}>{loadingMoreSessions ? 'Memuat…' : 'Muat sesi berikutnya'}</button>}
        </section>
      </div>}

      {selected && <div className="camera-modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) closeCamera() }}>
      <section className="camera-modal" role="dialog" aria-modal="true" aria-label={`Live ${selected.name}`}>
        <header className="modal-heading"><div><span className="section-label">Koridor {selected.approach}</span><h2>{selected.name}</h2><p>{selected.entry_direction}</p></div><button className="modal-close" aria-label="Tutup live camera" onClick={closeCamera}><X size={19} /></button></header>
        <div className="modal-content"><div className="modal-video-column">
          <div className="modal-video"><Player key={`${selected.slug}:${stats?.source ?? selected.source}`} camera={selected} stats={stats} onAreaSaved={(region, source) => setStats(current => current?.source === source ? { ...current, saved_region: region, region: current.recording_active ? current.region : region } : current)} /></div>
          <div className="modal-video-controls">
            {selected.lat !== null && selected.lng !== null && <a className="map-link" href={`https://maps.google.com/?q=${selected.lat},${selected.lng}`} target="_blank" rel="noreferrer">Buka lokasi <ArrowUpRight size={14} /></a>}
          </div>
          {recordError && <p className="inline-error" role="alert"><AlertCircle size={15} />{recordError}</p>}
        </div>
          <aside className="modal-stats" aria-label="Deteksi saat ini">
            <div className="modal-stat-heading"><span className="section-label">Kendaraan searah</span><strong>{stats?.status === 'live' && stats.count_direction ? VEHICLE_CLASSES.reduce((sum, name) => sum + (stats.visible_counts[name] ?? 0), 0) : '–'}</strong><small>{stats?.status === 'live' ? stats.count_direction ? `${COUNT_DIRECTIONS[stats.count_direction]} · pada frame terakhir` : 'Arah hitung belum tersedia untuk sumber ini.' : stats?.status === 'error' ? stats.error || 'Sumber terganggu' : 'Menunggu frame kamera'}</small></div>
            <p className="inline-hint">{!stats?.region ? 'Atur area deteksi untuk menampilkan hasil.' : 'Kotak abu-abu: objek di dalam area. Kotak hijau: kendaraan searah yang masuk hitungan.'}</p>
            <dl className="object-counts">{VEHICLE_CLASSES.map((name, index) => <div key={name}><dt>{CLASS_LABELS[index]}</dt><dd>{stats?.status === 'live' && stats.count_direction ? stats.visible_counts[name] ?? 0 : '–'}</dd></div>)}</dl>
            <CameraDirectionControl key={`${selected.slug}:${stats?.source ?? selected.source}`} slug={selected.slug} stats={stats} />
            {activeCctvSource && <a className="map-link" href={`https://${activeCctvSource.host}`} target="_blank" rel="noreferrer">{activeCctvSource.label}<ArrowUpRight size={14} /></a>}
          </aside>
        </div>
      </section>
    </div>}
  </div>
}

export default App
