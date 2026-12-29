import { Canvas, useFrame } from '@react-three/fiber'
import { Environment, Float, OrbitControls, RoundedBox, Text } from '@react-three/drei'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import {
  Activity,
  BarChart3,
  LockKeyhole,
  Play,
  RotateCcw,
  Server,
  ShieldCheck,
  X,
} from 'lucide-react'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'
const WS_URL = 'ws://127.0.0.1:8000/ws'

type WorkflowEvent = {
  event_type: string
  mode?: 'plaintext' | 'ckks'
  partition_mode?: 'iid' | 'noniid'
  client?: string
  round?: number
  status?: string
  macro_f1?: number
  accuracy?: number
  ckks_max_error?: number
  encrypt_seconds?: number
  aggregation_seconds?: number
  decrypt_seconds?: number
  plaintext_payload_bytes?: number
  encrypted_payload_bytes?: number
  total_training_seconds?: number
  total_plaintext_bytes?: number
  total_ciphertext_bytes?: number
  payload_expansion_ratio?: number
  error?: string
}

type ExperimentResult = {
  run_id: string
  created_at?: number
  mode: 'plaintext' | 'ckks'
  partition_mode: 'iid' | 'noniid'
  rounds_count?: number
  summary?: {
    parameter_count: number
    total_training_seconds: number
    total_encrypt_seconds: number
    total_aggregation_seconds: number
    total_decrypt_seconds: number
    total_plaintext_bytes: number
    total_ciphertext_bytes: number
    payload_expansion_ratio: number
    max_ckks_error: number
  }
  test_metrics: {
    accuracy: number
    macro_precision: number
    macro_recall: number
    macro_f1: number
    per_precision: number[]
    per_recall: number[]
    per_f1: number[]
    support: number[]
  }
  metadata?: {
    source?: string
    label_mapping?: Record<string, number>
  }
}

const organizationPositions = [
  { name: 'Hospital', position: [-5.8, 0, -3.2] as [number, number, number], color: '#ef9f73' },
  { name: 'Bank', position: [0, 0, -6.2] as [number, number, number], color: '#78a9a0' },
  { name: 'Manufacturing', position: [5.8, 0, -3.2] as [number, number, number], color: '#d2b66b' },
]

function formatBytes(bytes?: number): string {
  if (!bytes || bytes <= 0) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatSeconds(seconds?: number): string {
  if (seconds === undefined || seconds === null) return '—'
  if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ms`
  return `${seconds.toFixed(2)} s`
}

function Building({
  position,
  color,
  label,
  highlighted,
}: {
  position: [number, number, number]
  color: string
  label: string
  highlighted: boolean
}) {
  return (
    <group position={position}>
      <RoundedBox
        args={[2.5, 2.2, 2.2]}
        radius={0.12}
        smoothness={4}
        position={[0, 1.1, 0]}
        castShadow
        receiveShadow
      >
        <meshStandardMaterial
          color={color}
          roughness={0.72}
          emissive={highlighted ? color : '#000000'}
          emissiveIntensity={highlighted ? 0.25 : 0}
        />
      </RoundedBox>
      <mesh position={[0, 2.38, 0]} castShadow>
        <boxGeometry args={[1.05, 0.42, 1.05]} />
        <meshStandardMaterial color="#f7f0dc" />
      </mesh>
      {[-0.72, 0, 0.72].map((x) =>
        [-0.78, 0].map((z) => (
          <mesh key={`${x}-${z}`} position={[x, 1.15, z + 1.11]}>
            <planeGeometry args={[0.34, 0.48]} />
            <meshStandardMaterial
              color="#cbe3e7"
              emissive={highlighted ? '#9ad2de' : '#8db2bb'}
              emissiveIntensity={highlighted ? 0.55 : 0.12}
            />
          </mesh>
        )),
      )}
      <Text position={[0, 3.05, 0]} fontSize={0.28} color="#4f554d" anchorX="center" anchorY="middle">
        {label}
      </Text>
    </group>
  )
}

function DataCenter({ active, encrypted }: { active: boolean; encrypted: boolean }) {
  return (
    <group position={[0, 0, 2.4]}>
      <RoundedBox
        args={[3.5, 3.7, 3]}
        radius={0.18}
        smoothness={5}
        position={[0, 1.85, 0]}
        castShadow
        receiveShadow
      >
        <meshStandardMaterial color={active ? '#7fb4a2' : '#8fa7a0'} roughness={0.62} />
      </RoundedBox>
      {[
        [-1.05, 0.9],
        [0, 0.9],
        [1.05, 0.9],
        [-1.05, 1.65],
        [0, 1.65],
        [1.05, 1.65],
      ].map(([x, y]) => (
        <mesh key={`${x}-${y}`} position={[x, y, 1.52]}>
          <boxGeometry args={[0.72, 0.48, 0.08]} />
          <meshStandardMaterial
            color="#dce9e5"
            emissive={active ? (encrypted ? '#5fa3b8' : '#d49a67') : '#5f8175'}
            emissiveIntensity={active ? 0.85 : 0.15}
          />
        </mesh>
      ))}
      <Text position={[0, 4.25, 0]} fontSize={0.34} color="#4f554d" anchorX="center">
        SENTINEL CORE
      </Text>
      {encrypted && (
        <Text position={[0, 3.85, 0]} fontSize={0.16} color="#427382" anchorX="center">
          No secret key on server
        </Text>
      )}
    </group>
  )
}

function Packet({ event, index }: { event: WorkflowEvent | null; index: number }) {
  const ref = useRef<THREE.Mesh>(null)
  const active = Boolean(
    event &&
      [
        'plaintext_update_sent',
        'encrypted_update_sent',
        'encrypted_update_received',
        'client_update_encrypted',
        'global_model_distributed',
      ].includes(event.event_type),
  )
  const encrypted =
    event?.mode === 'ckks' ||
    event?.event_type === 'encrypted_update_sent' ||
    event?.event_type === 'encrypted_update_received' ||
    event?.event_type === 'client_update_encrypted'

  useFrame(({ clock }) => {
    if (!ref.current) return
    const org = organizationPositions[index]
    const t = (clock.elapsedTime * 0.45 + index * 0.28) % 1
    const source = new THREE.Vector3(org.position[0], 1.85, org.position[2])
    const target = new THREE.Vector3(0, 2.2, 2.4)
    if (event?.event_type === 'global_model_distributed') {
      ref.current.position.lerpVectors(target, source, t)
    } else {
      ref.current.position.lerpVectors(source, target, t)
    }
    ref.current.rotation.y = clock.elapsedTime * 1.8
    ref.current.rotation.x = clock.elapsedTime * 1.1
  })

  if (!active) return null
  return (
    <mesh ref={ref} castShadow>
      <octahedronGeometry args={[encrypted ? 0.25 : 0.2, 0]} />
      <meshStandardMaterial
        color={encrypted ? '#4d8ca0' : '#d49a67'}
        emissive={encrypted ? '#4d8ca0' : '#d49a67'}
        emissiveIntensity={0.55}
      />
    </mesh>
  )
}

function City({ event, mode }: { event: WorkflowEvent | null; mode: 'plaintext' | 'ckks' }) {
  const active =
    event?.event_type === 'aggregation_started' ||
    event?.event_type === 'aggregation_completed' ||
    event?.event_type === 'encrypted_update_received'
  const isEncrypted = event?.mode ? event.mode === 'ckks' : mode === 'ckks'

  return (
    <>
      <color attach="background" args={['#eaf2ed']} />
      <fog attach="fog" args={['#eaf2ed', 13, 24]} />
      <hemisphereLight intensity={1.4} color="#fff8df" groundColor="#88a38c" />
      <directionalLight
        position={[8, 12, 6]}
        intensity={2.2}
        castShadow
        shadow-mapSize={[2048, 2048]}
      />
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <circleGeometry args={[11.5, 64]} />
        <meshStandardMaterial color="#a7b89d" roughness={0.9} />
      </mesh>
      {organizationPositions.map((org) => (
        <Building
          key={org.name}
          position={org.position}
          color={org.color}
          label={org.name}
          highlighted={event?.client === org.name}
        />
      ))}
      <DataCenter active={active} encrypted={isEncrypted} />
      {[0, 1, 2].map((index) => (
        <Packet key={index} event={event} index={index} />
      ))}
      <Float speed={1.1} rotationIntensity={0.08} floatIntensity={0.12}>
        <mesh position={[0, 0.08, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[7.8, 8.05, 64]} />
          <meshBasicMaterial color="#e8dfc8" side={THREE.DoubleSide} />
        </mesh>
      </Float>
      <Environment preset="park" />
      <OrbitControls makeDefault minDistance={8} maxDistance={22} maxPolarAngle={Math.PI / 2.05} />
    </>
  )
}

const stageLabels: Record<string, string> = {
  experiment_started: 'Experiment initialized',
  client_training_started: 'Local model training',
  client_training_completed: 'Training complete',
  client_update_created: 'Model update created',
  plaintext_update_sent: 'Plaintext update in transit',
  client_update_encrypted: 'Update encrypted with CKKS',
  encrypted_update_sent: 'Encrypted update in transit',
  encrypted_update_received: 'Ciphertext received by core',
  aggregation_started: 'Aggregating model updates',
  aggregation_completed: 'Aggregate completed',
  global_model_decrypted: 'Clients decrypted global model',
  global_model_distributed: 'Global model distributed',
  round_completed: 'Federated round complete',
  experiment_completed: 'Experiment complete',
  experiment_failed: 'Experiment failed',
}

function classNamesFromMapping(result: ExperimentResult | undefined): string[] {
  if (!result) return []
  const count = result.test_metrics.per_f1.length
  const mapping = result.metadata?.label_mapping
  if (!mapping) {
    return Array.from({ length: count }, (_, idx) => `Class ${idx}`)
  }
  const names = Array.from({ length: count }, (_, idx) => `Class ${idx}`)
  for (const [label, index] of Object.entries(mapping)) {
    if (index >= 0 && index < count) {
      names[index] = label
    }
  }
  return names
}

function App() {
  const [event, setEvent] = useState<WorkflowEvent | null>(null)
  const [events, setEvents] = useState<WorkflowEvent[]>([])
  const [results, setResults] = useState<ExperimentResult[]>([])
  const [status, setStatus] = useState<'idle' | 'running' | 'completed' | 'failed'>('idle')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [mode, setMode] = useState<'plaintext' | 'ckks'>('plaintext')
  const [partition, setPartition] = useState<'iid' | 'noniid'>('iid')
  const [rounds, setRounds] = useState<number>(3)
  const [connection, setConnection] = useState<'connecting' | 'connected' | 'offline'>(
    'connecting',
  )
  const [showCompare, setShowCompare] = useState(false)

  const loadResults = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/results`)
      if (!response.ok) return
      const data = (await response.json()) as ExperimentResult[]
      setResults(data)
    } catch {
      // Backend might be offline during initial load.
    }
  }, [])

  useEffect(() => {
    let active = true
    fetch(`${API_BASE}/api/results`)
      .then((response) => (response.ok ? (response.json() as Promise<ExperimentResult[]>) : null))
      .then((data) => {
        if (active && data) setResults(data)
      })
      .catch(() => {
        // Backend might be offline during initial load.
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    let socket: WebSocket | null = null
    let retryTimer: number | undefined
    let disposed = false

    const connect = () => {
      if (disposed) return
      setConnection('connecting')
      socket = new WebSocket(WS_URL)
      socket.onopen = () => setConnection('connected')
      socket.onerror = () => socket?.close()
      socket.onclose = () => {
        if (disposed) return
        setConnection('offline')
        retryTimer = window.setTimeout(connect, 2000)
      }
      socket.onmessage = (message) => {
        try {
          const next = JSON.parse(message.data) as WorkflowEvent
          setEvent(next)
          setEvents((previous) => [next, ...previous].slice(0, 7))
          if (next.event_type === 'experiment_completed') {
            setStatus('completed')
            setErrorMessage(null)
            loadResults()
            setShowCompare(true)
          } else if (next.event_type === 'experiment_failed') {
            setStatus('failed')
            setErrorMessage(next.error || 'Experiment failed on backend.')
          }
        } catch {
          // Ignore malformed event payload.
        }
      }
    }

    connect()
    return () => {
      disposed = true
      if (retryTimer !== undefined) window.clearTimeout(retryTimer)
      socket?.close()
    }
  }, [loadResults])

  const startExperiment = async () => {
    setErrorMessage(null)
    setStatus('running')
    setEvents([])
    try {
      const response = await fetch(
        `${API_BASE}/api/experiment?mode=${mode}&partition=${partition}&rounds=${rounds}`,
        { method: 'POST' },
      )
      if (!response.ok) {
        const body = await response.json().catch(() => null)
        const detail = body?.detail || `Request failed (${response.status})`
        setStatus('failed')
        setErrorMessage(detail)
      }
    } catch {
      setStatus('failed')
      setErrorMessage('Could not reach backend at 127.0.0.1:8000.')
    }
  }

  const stageName = useMemo(
    () => (event ? stageLabels[event.event_type] || event.event_type : 'Ready to begin'),
    [event],
  )

  const latestPlaintext = useMemo(
    () => [...results].reverse().find((item) => item.mode === 'plaintext'),
    [results],
  )
  const latestCkks = useMemo(
    () => [...results].reverse().find((item) => item.mode === 'ckks'),
    [results],
  )
  const activeResult = useMemo(
    () => (results.length > 0 ? results[results.length - 1] : undefined),
    [results],
  )
  const classLabels = useMemo(() => classNamesFromMapping(activeResult), [activeResult])

  return (
    <main className="app-shell">
      <Canvas
        className="city-canvas"
        shadows
        camera={{ position: [10, 8.5, 13], fov: 38 }}
        dpr={[1, 1.5]}
      >
        <City event={event} mode={mode} />
      </Canvas>

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={20} />
          </div>
          <div>
            <strong>SentinelFL</strong>
            <span>Privacy-preserving intrusion detection</span>
          </div>
        </div>
        <div className="topbar-actions">
          <button
            className={`compare-toggle ${showCompare ? 'active' : ''}`}
            onClick={() => setShowCompare((open) => !open)}
          >
            <BarChart3 size={14} />
            Compare ({results.length})
          </button>
          <div className={`connection ${connection}`}>
            <span />
            {connection === 'connected' ? 'Live backend' : connection}
          </div>
        </div>
      </header>

      <aside className="control-panel">
        <div className="eyebrow">
          <Activity size={14} /> Experiment console
        </div>
        <h1>{stageName}</h1>
        {event?.round ? (
          <p className="round">
            Round {event.round} · {event.client || 'Central server'}
          </p>
        ) : (
          <p className="round">Three organizations · one shared model</p>
        )}

        {errorMessage && <div className="error-banner">{errorMessage}</div>}

        <div className="segmented">
          <button
            className={mode === 'plaintext' ? 'active' : ''}
            onClick={() => setMode('plaintext')}
          >
            Plaintext
          </button>
          <button className={mode === 'ckks' ? 'active' : ''} onClick={() => setMode('ckks')}>
            <LockKeyhole size={13} /> CKKS
          </button>
        </div>

        <div className="partition-row">
          <span>Client distribution</span>
          <select
            value={partition}
            onChange={(e) => setPartition(e.target.value as 'iid' | 'noniid')}
          >
            <option value="iid">IID</option>
            <option value="noniid">Non-IID</option>
          </select>
        </div>

        <div className="partition-row">
          <span>Federated rounds</span>
          <select value={rounds} onChange={(e) => setRounds(Number(e.target.value))}>
            <option value={1}>1 round</option>
            <option value={3}>3 rounds</option>
            <option value={5}>5 rounds</option>
          </select>
        </div>

        <button
          className="primary-button"
          onClick={startExperiment}
          disabled={status === 'running'}
        >
          {status === 'running' ? <Server size={17} /> : <Play size={17} fill="currentColor" />}
          {status === 'running' ? 'Experiment running' : 'Run federated experiment'}
        </button>
        <button
          className="reset-button"
          onClick={() => {
            setEvent(null)
            setEvents([])
            setErrorMessage(null)
            setStatus('idle')
          }}
        >
          <RotateCcw size={14} /> Reset view
        </button>
      </aside>

      {event?.macro_f1 !== undefined && !showCompare && (
        <aside className="metric-panel">
          <div>
            <span>Macro F1</span>
            <strong>{event.macro_f1.toFixed(3)}</strong>
          </div>
          {event.accuracy !== undefined && (
            <div>
              <span>Accuracy</span>
              <strong>{(event.accuracy * 100).toFixed(1)}%</strong>
            </div>
          )}
          {event.ckks_max_error !== undefined && event.ckks_max_error > 0 && (
            <div>
              <span>CKKS max err</span>
              <strong>{event.ckks_max_error.toExponential(2)}</strong>
            </div>
          )}
          {event.encrypted_payload_bytes !== undefined && event.encrypted_payload_bytes > 0 && (
            <div>
              <span>Ciphertext</span>
              <strong>{formatBytes(event.encrypted_payload_bytes)}</strong>
            </div>
          )}
        </aside>
      )}

      {showCompare && (
        <aside className="compare-panel">
          <div className="compare-header">
            <div>
              <strong>Plaintext vs. CKKS</strong>
              <small>Utility, overhead &amp; minority-class metrics</small>
            </div>
            <button className="icon-button" onClick={() => setShowCompare(false)} aria-label="Close">
              <X size={15} />
            </button>
          </div>

          {!latestPlaintext && !latestCkks ? (
            <p className="empty-compare">
              Run a Plaintext and a CKKS experiment to compare accuracy, F1, latency, and
              ciphertext overhead side by side.
            </p>
          ) : (
            <>
              <table className="compare-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Plaintext</th>
                    <th>CKKS HE</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Partition</td>
                    <td>{latestPlaintext ? latestPlaintext.partition_mode.toUpperCase() : '—'}</td>
                    <td>{latestCkks ? latestCkks.partition_mode.toUpperCase() : '—'}</td>
                  </tr>
                  <tr>
                    <td>Accuracy</td>
                    <td>
                      {latestPlaintext
                        ? `${(latestPlaintext.test_metrics.accuracy * 100).toFixed(2)}%`
                        : '—'}
                    </td>
                    <td>
                      {latestCkks
                        ? `${(latestCkks.test_metrics.accuracy * 100).toFixed(2)}%`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td>Macro F1</td>
                    <td>
                      {latestPlaintext ? latestPlaintext.test_metrics.macro_f1.toFixed(3) : '—'}
                    </td>
                    <td>{latestCkks ? latestCkks.test_metrics.macro_f1.toFixed(3) : '—'}</td>
                  </tr>
                  <tr>
                    <td>Total time</td>
                    <td>{formatSeconds(latestPlaintext?.summary?.total_training_seconds)}</td>
                    <td>{formatSeconds(latestCkks?.summary?.total_training_seconds)}</td>
                  </tr>
                  <tr>
                    <td>Encrypt / Decrypt</td>
                    <td>0 ms</td>
                    <td>
                      {latestCkks?.summary
                        ? `${formatSeconds(latestCkks.summary.total_encrypt_seconds)} / ${formatSeconds(latestCkks.summary.total_decrypt_seconds)}`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td>Payload sent</td>
                    <td>{formatBytes(latestPlaintext?.summary?.total_plaintext_bytes)}</td>
                    <td>{formatBytes(latestCkks?.summary?.total_ciphertext_bytes)}</td>
                  </tr>
                  <tr>
                    <td>Expansion</td>
                    <td>1.0×</td>
                    <td>
                      {latestCkks?.summary
                        ? `${latestCkks.summary.payload_expansion_ratio.toFixed(1)}×`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td>Max error</td>
                    <td>0</td>
                    <td>
                      {latestCkks?.summary
                        ? latestCkks.summary.max_ckks_error.toExponential(2)
                        : '—'}
                    </td>
                  </tr>
                </tbody>
              </table>

              {activeResult && (
                <div className="per-class-section">
                  <div className="per-class-title">
                    <span>
                      Per-class F1 ({activeResult.mode.toUpperCase()},{' '}
                      {activeResult.partition_mode.toUpperCase()})
                    </span>
                    <small>{activeResult.metadata?.source || 'synthetic'}</small>
                  </div>
                  {classLabels.map((label, idx) => {
                    const f1 = activeResult.test_metrics.per_f1[idx] ?? 0
                    const prec = activeResult.test_metrics.per_precision[idx] ?? 0
                    const rec = activeResult.test_metrics.per_recall[idx] ?? 0
                    const sup = activeResult.test_metrics.support[idx] ?? 0
                    return (
                      <div className="class-row" key={label}>
                        <div className="class-meta">
                          <strong>{label}</strong>
                          <small>
                            P {prec.toFixed(2)} · R {rec.toFixed(2)} · n={sup}
                          </small>
                        </div>
                        <div className="class-bar-wrap">
                          <div className="class-bar" style={{ width: `${Math.max(f1 * 100, 2)}%` }} />
                        </div>
                        <span className="class-f1">{f1.toFixed(3)}</span>
                      </div>
                    )
                  })}
                </div>
              )}
            </>
          )}
        </aside>
      )}

      {!showCompare && (
        <aside className="event-log">
          {events.map((item, index) => (
            <div className="event-row" key={`${item.event_type}-${index}`}>
              <span
                className={
                  item.event_type === 'experiment_failed'
                    ? 'dot failed'
                    : item.event_type.includes('completed')
                      ? 'dot complete'
                      : 'dot'
                }
              />
              <div>
                <strong>{stageLabels[item.event_type] || item.event_type}</strong>
                <small>
                  {item.client ? `${item.client} · ` : ''}
                  {item.round ? `Round ${item.round}` : 'Central server'}
                </small>
              </div>
            </div>
          ))}
        </aside>
      )}
    </main>
  )
}

export default App
