import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, AlertCircle, ArrowUpRight, Camera, ChevronDown, CircleDot, MapPin, Radio, Search, Signal, Wifi, X } from 'lucide-react'

type CameraInfo = { id: string; slug: string; name: string; group: string; connected: boolean; featured: boolean; lat: number | null; lng: number | null; categories: string[]; approach: string; entry_direction: string }
const API = ''
const DIRECTIONS = ['Utara', 'Timur', 'Barat', 'Selatan', 'Barat daya', 'Tenggara']

function Player({ camera }: { camera: CameraInfo | null }) {
  const video = useRef<HTMLVideoElement>(null)
  const [state, setState] = useState('Memuat stream')
  useEffect(() => {
    if (!camera || !video.current) return
    const url = `${API}/api/streams/${encodeURIComponent(camera.slug)}/index.m3u8`
    const element = video.current
    let hls: import('hls.js').default | undefined
    let closed = false
    setState('Menghubungkan ke kamera')
    if (element.canPlayType('application/vnd.apple.mpegurl')) {
      element.src = url
      element.play().catch(() => setState('Tekan putar untuk memulai'))
    } else {
      import('hls.js').then(({ default: Hls }) => {
        if (closed) return
        if (!Hls.isSupported() || !video.current) { setState('Browser tidak mendukung playback HLS'); return }
        hls = new Hls({ enableWorker: true, lowLatencyMode: true })
        hls.loadSource(url)
        hls.attachMedia(element)
        hls.on(Hls.Events.MANIFEST_PARSED, () => { setState('Live'); element.play().catch(() => setState('Tekan putar untuk memulai')) })
        hls.on(Hls.Events.ERROR, (_event, data) => { if (data.fatal) setState('Stream tidak dapat diputar — coba pilih kamera lain') })
      }).catch(() => setState('Gagal memuat pemutar HLS'))
    }
    const playing = () => setState('Live')
    const waiting = () => setState('Buffering')
    element.addEventListener('playing', playing)
    element.addEventListener('waiting', waiting)
    return () => { closed = true; hls?.destroy(); element.pause(); element.removeAttribute('src'); element.load(); element.removeEventListener('playing', playing); element.removeEventListener('waiting', waiting) }
  }, [camera?.slug])
  return <div className="screen">
    <video ref={video} controls playsInline muted={!camera} poster="" />
    {!camera ? <div className="screen-empty"><div className="empty-icon"><Camera size={29} /></div><strong>Pilih kamera untuk memulai</strong><span>Feed CCTV akan muncul di sini</span></div> : <div className="live-pill"><span className={state === 'Live' ? 'pulse' : 'dot'} />{state}</div>}
    <div className="screen-corner">JOGJA <span>•</span> CCTV</div>
  </div>
}

export default function App() {
  const [cameras, setCameras] = useState<CameraInfo[]>([])
  const [selected, setSelected] = useState<CameraInfo | null>(null)
  const [search, setSearch] = useState('')
  const [direction, setDirection] = useState('Semua arah')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  useEffect(() => { fetch(`${API}/api/cameras`).then(r => { if (!r.ok) throw new Error('Katalog kamera tidak dapat dimuat'); return r.json() }).then(d => setCameras(d.cameras)).catch(e => setError(e.message)).finally(() => setLoading(false)) }, [])
  const filtered = useMemo(() => cameras.filter(c => (direction === 'Semua arah' || c.approach === direction) && `${c.name} ${c.approach} ${c.entry_direction}`.toLowerCase().includes(search.toLowerCase())), [cameras, direction, search])
  const grouped = useMemo(() => DIRECTIONS.map(name => ({ name, cameras: filtered.filter(camera => camera.approach === name) })).filter(section => section.cameras.length), [filtered])
  return <div className="app-shell">
    <header className="topbar"><a className="brand" href="#"><div className="brand-mark"><Radio size={21} /></div><div><b>PANTAU<span>JOGJA</span></b><small>LIVE CAMERA NETWORK</small></div></a><nav><a className="nav-active" href="#monitor">Monitor</a><a href="#cameras">Kamera</a><span className="nav-divider" /><span className="system-status"><span className="pulse" /> SISTEM AKTIF</span></nav><div className="top-date"><span>YOGYAKARTA</span><span className="date-divider">/</span> AREA MONITORING</div></header>
    <main>
      <section className="intro"><div><div className="eyebrow"><span className="eyebrow-line" /> PUSAT PEMANTAUAN TERPADU</div><h1>Jaga mata,<br /><em>jaga kota.</em></h1><p>Pantau kondisi lalu lintas dan ruang publik Yogyakarta<br className="desktop-break" /> secara langsung dari satu layar.</p></div><div className="intro-side"><div className="intro-index">01 <span>/</span> MONITORING</div><div className="coord">7°47'48.8”S<br />110°22'08.9”E</div><div className="coord-caption">YOGYAKARTA, INDONESIA</div></div></section>
      <div className="workspace" id="monitor">
        <section className="viewer-column"><div className="section-heading"><div><div className="section-kicker">01 — LIVE FEED</div><h2>Monitor kamera</h2></div><div className="feed-label"><span className="pulse" /> LIVE</div></div>
          <Player camera={selected} />
          <div className="feed-caption"><div className="feed-title">{selected ? <><span className="caption-mark"><MapPin size={14} /></span><div><strong>{selected.name}</strong><small>Dari {selected.approach} · {selected.entry_direction}</small></div></> : <><span className="caption-mark"><Camera size={15} /></span><div><strong>Belum ada kamera dipilih</strong><small>Pilih kamera berdasarkan arah mata angin</small></div></>}</div>{selected && <button className="location-link" onClick={() => window.open(`https://maps.google.com/?q=${selected.lat},${selected.lng}`, '_blank', 'noopener,noreferrer')}><MapPin size={14} /> LOKASI <ArrowUpRight size={13} /></button>}</div>
          <div className="stats-row"><div><span className="stat-icon"><Signal size={16} /></span><span className="stat-label">KUALITAS FEED</span><strong>HLS <i>•</i> ADAPTIF</strong></div><div><span className="stat-icon"><Activity size={16} /></span><span className="stat-label">JARINGAN</span><strong>TERHUBUNG</strong></div><div><span className="stat-icon"><Wifi size={16} /></span><span className="stat-label">LATENSI</span><strong>± 4 DETIK</strong></div></div>
        </section>
        <aside className="camera-panel" id="cameras"><div className="panel-head"><div><div className="section-kicker">02 — ARAH MASUK KOTA</div><h2>Kamera terpilih <span className="count">{cameras.length || '—'}</span></h2></div><button className="icon-button" title="Segarkan daftar" onClick={() => location.reload()}><Activity size={16} /></button></div>
          <label className="search-box"><Search size={16} /><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Cari kamera atau arah..." /></label>
          <div className="filter-row"><div className="filter-label">ARAH MASUK KOTA</div><div className="select-wrap"><select value={direction} onChange={e => setDirection(e.target.value)}><option>Semua arah</option>{DIRECTIONS.map(name => <option key={name}>{name}</option>)}</select><ChevronDown size={14} /></div></div>
          <div className="list-heading"><span>KORIDOR MENUJU PUSAT KOTA</span><span>{loading ? 'MEMUAT…' : `${filtered.length} KAMERA`}</span></div>
          <div className="camera-list">{loading ? <div className="list-message">Mengambil data kamera…</div> : error ? <div className="list-message error"><AlertCircle size={16} /> {error}<small>Pastikan backend FastAPI berjalan di port 8000.</small></div> : filtered.length ? grouped.map(section => <section className="direction-group" key={section.name}><div className="direction-heading"><span>{section.name}</span><small>MASUK DARI {section.name.toUpperCase()}</small></div>{section.cameras.map(camera => <button key={camera.id} className={`camera-item ${selected?.slug === camera.slug ? 'selected' : ''}`} onClick={() => setSelected(camera)}><span className="camera-thumb"><Camera size={17} /><span /></span><span className="camera-info"><strong>{camera.name}</strong><small><CircleDot size={10} /> {camera.entry_direction}</small></span><span className={`camera-state ${camera.connected ? 'connected' : ''}`} title={camera.connected ? 'Terhubung' : 'Offline'} /><ChevronDown className="item-arrow" size={15} /></button>)}</section>) : <div className="list-message">Tidak ada kamera untuk arah ini.</div>}</div>
          <div className="panel-foot"><span><span className="pulse" /> STATUS SUMBER: AKTIF</span><span>DATA PEMERINTAH DIY <X size={10} /></span></div>
        </aside>
      </div>
      <footer><div className="footer-brand"><Radio size={15} /> PANTAU JOGJA</div><span>LAYANAN INFORMASI CCTV YOGYAKARTA</span><span>UNTUK PEMANTAUAN PUBLIK <span className="footer-dot">●</span></span></footer>
    </main>
  </div>
}
