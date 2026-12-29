import { Canvas, useFrame } from '@react-three/fiber'
import { Environment, Float, OrbitControls, RoundedBox, Text } from '@react-three/drei'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { Activity, LockKeyhole, Play, RotateCcw, Server, ShieldCheck } from 'lucide-react'
import './App.css'

type WorkflowEvent = {
  event_type: string
  client?: string
  round?: number
  status?: string
  macro_f1?: number
  accuracy?: number
  ckks_max_error?: number
}

const organizationPositions = [
  { name: 'Hospital', position: [-5.8, 0, -3.2] as [number, number, number], color: '#ef9f73' },
  { name: 'Bank', position: [0, 0, -6.2] as [number, number, number], color: '#78a9a0' },
  { name: 'Manufacturing', position: [5.8, 0, -3.2] as [number, number, number], color: '#d2b66b' },
]

function Building({ position, color, label }: { position: [number, number, number]; color: string; label: string }) {
  return (
    <group position={position}>
      <RoundedBox args={[2.5, 2.2, 2.2]} radius={0.12} smoothness={4} position={[0, 1.1, 0]} castShadow receiveShadow>
        <meshStandardMaterial color={color} roughness={0.72} />
      </RoundedBox>
      <mesh position={[0, 2.38, 0]} castShadow>
        <boxGeometry args={[1.05, 0.42, 1.05]} />
        <meshStandardMaterial color="#f7f0dc" />
      </mesh>
      {[-0.72, 0, 0.72].map((x) =>
        [-0.78, 0].map((z) => (
          <mesh key={`${x}-${z}`} position={[x, 1.15, z + 1.11]}>
            <planeGeometry args={[0.34, 0.48]} />
            <meshStandardMaterial color="#cbe3e7" emissive="#8db2bb" emissiveIntensity={0.12} />
          </mesh>
        )),
      )}
      <Text position={[0, 3.05, 0]} fontSize={0.28} color="#4f554d" anchorX="center" anchorY="middle">
        {label}
      </Text>
    </group>
  )
}

function DataCenter({ active }: { active: boolean }) {
  return (
    <group position={[0, 0, 2.4]}>
      <RoundedBox args={[3.5, 3.7, 3]} radius={0.18} smoothness={5} position={[0, 1.85, 0]} castShadow receiveShadow>
        <meshStandardMaterial color={active ? '#91bda8' : '#8fa7a0'} roughness={0.62} />
      </RoundedBox>
      {[[-1.05, 0.9], [0, 0.9], [1.05, 0.9], [-1.05, 1.65], [0, 1.65], [1.05, 1.65]].map(([x, y]) => (
        <mesh key={`${x}-${y}`} position={[x, y, 1.52]}>
          <boxGeometry args={[0.72, 0.48, 0.08]} />
          <meshStandardMaterial color="#dce9e5" emissive={active ? '#82c7ad' : '#5f8175'} emissiveIntensity={active ? 0.8 : 0.15} />
        </mesh>
      ))}
      <Text position={[0, 4.25, 0]} fontSize={0.34} color="#4f554d" anchorX="center">
        SENTINEL CORE
      </Text>
    </group>
  )
}

function Packet({ event, index }: { event: WorkflowEvent | null; index: number }) {
  const ref = useRef<THREE.Mesh>(null)
  const active = Boolean(event && ['encrypted_update_sent', 'global_model_distributed', 'client_update_encrypted'].includes(event.event_type))
  const encrypted = event?.event_type === 'encrypted_update_sent' || event?.event_type === 'client_update_encrypted'

  useFrame(({ clock }) => {
    if (!ref.current) return
    const t = (clock.elapsedTime * 0.18 + index * 0.25) % 1
    const source = new THREE.Vector3((index - 1) * 5.8, 1.8, -3.2)
    const target = new THREE.Vector3(0, 2.2, 2.4)
    if (event?.event_type === 'global_model_distributed') {
      ref.current.position.lerpVectors(target, source, t)
    } else {
      ref.current.position.lerpVectors(source, target, t)
    }
  })

  if (!active) return null
  return (
    <mesh ref={ref} castShadow>
      <octahedronGeometry args={[0.22, 0]} />
      <meshStandardMaterial color={encrypted ? '#73a7b7' : '#d49a67'} emissive={encrypted ? '#73a7b7' : '#d49a67'} emissiveIntensity={0.45} />
    </mesh>
  )
}

function City({ event }: { event: WorkflowEvent | null }) {
  const active = event?.event_type === 'aggregation_started' || event?.event_type === 'aggregation_completed'
  return (
    <>
      <color attach="background" args={['#eaf2ed']} />
      <fog attach="fog" args={['#eaf2ed', 13, 24]} />
      <hemisphereLight intensity={1.4} color="#fff8df" groundColor="#88a38c" />
      <directionalLight position={[8, 12, 6]} intensity={2.2} castShadow shadow-mapSize={[2048, 2048]} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <circleGeometry args={[11.5, 64]} />
        <meshStandardMaterial color="#a7b89d" roughness={0.9} />
      </mesh>
      {organizationPositions.map((org) => (
        <Building key={org.name} position={org.position} color={org.color} label={org.name} />
      ))}
      <DataCenter active={active} />
      {[0, 1, 2].map((index) => <Packet key={index} event={event} index={index} />)}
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
  client_update_encrypted: 'Update encrypted with CKKS',
  encrypted_update_sent: 'Encrypted update in transit',
  encrypted_update_received: 'Ciphertext received',
  aggregation_started: 'Homomorphic aggregation',
  aggregation_completed: 'Aggregate completed',
  global_model_distributed: 'Global model distributed',
  round_completed: 'Federated round complete',
  experiment_completed: 'Experiment complete',
}

function App() {
  const [event, setEvent] = useState<WorkflowEvent | null>(null)
  const [events, setEvents] = useState<WorkflowEvent[]>([])
  const [status, setStatus] = useState<'idle' | 'running' | 'completed' | 'failed'>('idle')
  const [mode, setMode] = useState<'plaintext' | 'ckks'>('plaintext')
  const [partition, setPartition] = useState<'iid' | 'noniid'>('iid')
  const [connection, setConnection] = useState<'connecting' | 'connected' | 'offline'>('connecting')

  useEffect(() => {
    const socket = new WebSocket('ws://127.0.0.1:8000/ws')
    socket.onopen = () => setConnection('connected')
    socket.onclose = () => setConnection('offline')
    socket.onmessage = (message) => {
      const next = JSON.parse(message.data) as WorkflowEvent
      setEvent(next)
      setEvents((previous) => [next, ...previous].slice(0, 7))
      if (next.event_type === 'experiment_completed') setStatus('completed')
    }
    return () => socket.close()
  }, [])

  const startExperiment = async () => {
    setStatus('running')
    setEvents([])
    await fetch(
      `http://127.0.0.1:8000/api/experiment?mode=${mode}&partition=${partition}&rounds=3`,
      { method: 'POST' },
    )
  }

  const stageName = useMemo(
    () => (event ? stageLabels[event.event_type] || event.event_type : 'Ready to begin'),
    [event],
  )

  return (
    <main className="app-shell">
      <Canvas
        className="city-canvas"
        shadows
        camera={{ position: [10, 8.5, 13], fov: 38 }}
        dpr={[1, 1.5]}
      >
        <City event={event} />
      </Canvas>

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><ShieldCheck size={20} /></div>
          <div>
            <strong>SentinelFL</strong>
            <span>Privacy-preserving intrusion detection</span>
          </div>
        </div>
        <div className={`connection ${connection}`}>
          <span />
          {connection === 'connected' ? 'Live backend' : connection}
        </div>
      </header>

      <aside className="control-panel">
        <div className="eyebrow"><Activity size={14} /> Experiment console</div>
        <h1>{stageName}</h1>
        {event?.round ? <p className="round">Round {event.round} · {event.client || 'Central server'}</p> : <p className="round">Three organizations · one shared model</p>}

        <div className="segmented">
          <button className={mode === 'plaintext' ? 'active' : ''} onClick={() => setMode('plaintext')}>Plaintext</button>
          <button className={mode === 'ckks' ? 'active' : ''} onClick={() => setMode('ckks')}>
            <LockKeyhole size={13} /> CKKS
          </button>
        </div>

        <div className="partition-row">
          <span>Client distribution</span>
          <select value={partition} onChange={(e) => setPartition(e.target.value as 'iid' | 'noniid')}>
            <option value="iid">IID</option>
            <option value="noniid">Non-IID</option>
          </select>
        </div>

        <button className="primary-button" onClick={startExperiment} disabled={status === 'running'}>
          {status === 'running' ? <Server size={17} /> : <Play size={17} fill="currentColor" />}
          {status === 'running' ? 'Experiment running' : 'Run federated experiment'}
        </button>
        <button className="reset-button" onClick={() => { setEvent(null); setEvents([]); setStatus('idle') }}>
          <RotateCcw size={14} /> Reset view
        </button>
      </aside>

      {event?.macro_f1 !== undefined && (
        <aside className="metric-panel">
          <div><span>Macro F1</span><strong>{event.macro_f1.toFixed(3)}</strong></div>
          {event.accuracy !== undefined && <div><span>Accuracy</span><strong>{event.accuracy.toFixed(3)}</strong></div>}
          {event.ckks_max_error !== undefined && <div><span>CKKS max error</span><strong>{event.ckks_max_error.toExponential(2)}</strong></div>}
        </aside>
      )}

      <aside className="event-log">
        {events.map((item, index) => (
          <div className="event-row" key={`${item.event_type}-${index}`}>
            <span className={item.event_type.includes('completed') ? 'dot complete' : 'dot'} />
            <div>
              <strong>{stageLabels[item.event_type] || item.event_type}</strong>
              <small>{item.client ? `${item.client} · ` : ''}{item.round ? `Round ${item.round}` : 'Central server'}</small>
            </div>
          </div>
        ))}
      </aside>
    </main>
  )
}

export default App
