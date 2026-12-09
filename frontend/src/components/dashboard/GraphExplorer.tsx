import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowDownLeft,
  ArrowUpRight,
  Info,
  Layers,
  Maximize2,
  Network,
  Search,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import type { Row } from './heuristics'
import {
  colorForType,
  combineGraphs,
  computeStats,
  connectedKeys,
  edgeColor,
  forceLayout,
  normalizeGraph,
  type EdgeView,
  type NodeView,
  EDGE_LIMIT,
  NODE_LIMIT,
} from './graphUtils'

const panel =
  'rounded-[26px] border border-white/80 bg-white/75 shadow-[0_10px_30px_rgba(147,51,234,.10)] backdrop-blur-xl'
const WIDTH = 760
const HEIGHT = 470

function Pill({ tone, children }: { tone: string; children: React.ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${tone}`}>
      {children}
    </span>
  )
}

function fmt(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return '—'
  return Number.isInteger(value) ? String(value) : value.toFixed(digits)
}

function graphRows(rows: Row[]): Row[] {
  return rows.filter((row) => Boolean(row.res?.model?.graphs?.length))
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border border-lilac bg-white/80 p-3 text-center">
      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-0.5 text-lg font-extrabold text-deep">{value}</p>
    </div>
  )
}

export default function GraphExplorer({
  rows,
  selectedId,
  onSelect,
  compact = false,
}: {
  rows: Row[]
  selectedId?: string | null
  onSelect?: (id: string) => void
  compact?: boolean
}) {
  const realRows = useMemo(
    () => (compact ? rows : graphRows(rows)),
    [compact, rows],
  )
  const active =
    realRows.find((row) => row.id === selectedId) ?? realRows[0] ?? null
  const graphs = active?.res?.model?.graphs ?? null
  const viewNames = useMemo(() => graphs?.map((graph) => graph.view) ?? [], [graphs])

  const [mode, setMode] = useState('')
  const [query, setQuery] = useState('')
  const [selectedNode, setSelectedNode] = useState<string | null>(null)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const svgRef = useRef<SVGSVGElement | null>(null)
  const drag = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null)

  useEffect(() => {
    setMode(viewNames[0] ?? '')
    setSelectedNode(null)
    setZoom(1)
    setPan({ x: 0, y: 0 })
    setQuery('')
  }, [active?.id, viewNames.join('|')])

  useEffect(() => {
    const element = svgRef.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      setZoom((value) => Math.max(0.45, Math.min(3, value * (event.deltaY < 0 ? 1.12 : 0.89))))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [active?.id, mode])

  const normalized = useMemo(() => {
    if (!graphs?.length) return null
    if (mode === 'multi-view') return combineGraphs(graphs)
    const graph = graphs.find((item) => item.view === mode) ?? graphs[0]
    return normalizeGraph(graph)
  }, [graphs, mode])

  const stats = useMemo(() => (normalized ? computeStats(normalized) : null), [normalized])

  const visibleNodes = useMemo(
    () => (normalized ? normalized.nodes.slice(0, NODE_LIMIT) : []),
    [normalized],
  )
  const visibleEdges = useMemo(() => {
    if (!normalized) return []
    const keys = new Set(visibleNodes.map((node) => node.key))
    return normalized.edges
      .filter((edge) => keys.has(edge.sourceKey) && keys.has(edge.targetKey))
      .slice(0, EDGE_LIMIT)
  }, [normalized, visibleNodes])
  const layout = useMemo(
    () => forceLayout(visibleNodes, visibleEdges, WIDTH, HEIGHT),
    [visibleNodes, visibleEdges],
  )

  const typeList = useMemo(
    () => Object.keys(stats?.nodeTypes ?? {}).sort((a, b) => a.localeCompare(b)),
    [stats],
  )
  const edgeTypeList = useMemo(
    () => Object.keys(stats?.edgeTypes ?? {}).sort((a, b) => a.localeCompare(b)),
    [stats],
  )

  const focus = useMemo(
    () => (normalized ? connectedKeys(normalized, selectedNode) : new Set<string>()),
    [normalized, selectedNode],
  )
  const matches = useMemo(() => {
    const term = query.trim().toLowerCase()
    if (!term) return new Set<string>()
    return new Set(
      (normalized?.nodes ?? [])
        .filter((node) => node.token.toLowerCase().includes(term))
        .map((node) => node.key),
    )
  }, [normalized, query])

  const selected: NodeView | null =
    normalized?.nodes.find((node) => node.key === selectedNode) ?? null
  const selectedEdges: EdgeView[] = normalized
    ? normalized.edges.filter(
        (edge) => edge.sourceKey === selectedNode || edge.targetKey === selectedNode,
      )
    : []
  const selectedNeighbours = useMemo(() => {
    if (!normalized || !selectedNode) return []
    const tokens = new Map(normalized.nodes.map((node) => [node.key, node.token]))
    const keys = [...connectedKeys(normalized, selectedNode)].filter((key) => key !== selectedNode)
    return keys.map((key) => ({ key, token: tokens.get(key) ?? key }))
  }, [normalized, selectedNode])

  if (!active) {
    return (
      <div className={`${panel} p-8 text-center`}>
        <span className="mx-auto grid h-16 w-16 place-items-center rounded-3xl bg-lilac text-deep">
          <Network size={34} />
        </span>
        <h3 className="mt-4 text-2xl font-extrabold">No analyzed text has a graph yet</h3>
        <p className="mx-auto mt-2 max-w-xl text-slate-600">
          The history contains demo placeholder rows, and those have no backend graph. Run a real
          analysis on the <b>Analyze Text</b> page and its lexical/syntactic graphs will appear here,
          tied to that analysis ID.
        </p>
        <p className="mx-auto mt-3 max-w-xl text-sm text-slate-500">
          Graphs are never generated from example data: an analysis without a stored graph shows an
          explicit empty state instead.
        </p>
      </div>
    )
  }

  const model = active.res?.model
  const activeGraph = graphs?.[0]
  const focusMode = selectedNode ? focus : matches.size ? matches : null

  const changeView = (name: string) => {
    setMode(name)
    setSelectedNode(null)
    setZoom(1)
    setPan({ x: 0, y: 0 })
  }

  return (
    <div className="space-y-5">
      {!compact && (
        <div className={`${panel} flex flex-wrap items-center gap-3 p-4`}>
          <label className="flex items-center gap-2 text-sm font-semibold text-slate-600">
            <Layers size={18} className="text-violet" />
            Analysis
          </label>
          <select
            value={active.id}
            onChange={(event) => onSelect?.(event.target.value)}
            className="min-w-[260px] flex-1 rounded-2xl border border-lilac bg-white/90 px-4 py-2.5 text-sm font-semibold outline-none focus:border-purple"
          >
            {realRows.map((row) => (
              <option key={row.id} value={row.id}>
                {row.id} · {row.preview}
              </option>
            ))}
          </select>
          <Pill tone="bg-[#d9f7e4] text-[#12823f]">Real graph · {realRows.length} stored</Pill>
        </div>
      )}

      <div className={compact ? 'grid gap-5' : 'grid gap-5 xl:grid-cols-[1.55fr_1fr]'}>
        <div className={`${panel} p-5`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-2">
              {viewNames.map((name) => (
                <button
                  key={name}
                  onClick={() => changeView(name)}
                  className={`rounded-full px-3.5 py-1.5 text-sm font-semibold capitalize ${
                    mode === name ? 'bg-deep text-white' : 'bg-lilac text-deep'
                  }`}
                >
                  {name === 'syntactic' ? 'Syntactic / structural' : name}
                </button>
              ))}
              {viewNames.length > 1 && (
                <button
                  onClick={() => changeView('multi-view')}
                  className={`rounded-full px-3.5 py-1.5 text-sm font-semibold ${
                    mode === 'multi-view' ? 'bg-deep text-white' : 'bg-lilac text-deep'
                  }`}
                >
                  Multi-view
                </button>
              )}
              <button
                disabled
                title="The backend graph builder produces lexical and syntactic graphs only; no semantic graph view exists."
                className="cursor-not-allowed rounded-full bg-slate-100 px-3.5 py-1.5 text-sm font-semibold text-slate-400"
              >
                Semantic (unavailable)
              </button>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => setZoom((value) => Math.max(0.45, value * 0.85))}
                className="rounded-full border border-lilac bg-white p-2 text-deep"
                aria-label="Zoom out"
              >
                <ZoomOut size={17} />
              </button>
              <button
                onClick={() => setZoom((value) => Math.min(3, value * 1.15))}
                className="rounded-full border border-lilac bg-white p-2 text-deep"
                aria-label="Zoom in"
              >
                <ZoomIn size={17} />
              </button>
              <button
                onClick={() => {
                  setZoom(1)
                  setPan({ x: 0, y: 0 })
                }}
                className="rounded-full border border-lilac bg-white p-2 text-deep"
                aria-label="Reset view"
              >
                <Maximize2 size={17} />
              </button>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <label className="flex flex-1 items-center gap-2 rounded-full border border-lilac bg-white/90 px-4 py-2">
              <Search size={17} className="text-violet" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Find a token in this graph…"
                className="min-w-0 flex-1 bg-transparent text-sm outline-none"
              />
            </label>
            <span className="text-xs text-slate-500">
              {normalized?.view} · {normalized?.specVersion}
            </span>
          </div>

          {!normalized || normalized.empty ? (
            <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50 p-5 text-amber-950">
              <p className="flex items-center gap-2 font-bold">
                <AlertTriangle size={20} />
                {!model ? 'No stored graph for this record' : model.graphReason ? 'Graph evidence unavailable' : 'This graph is empty'}
              </p>
              <p className="mt-1 text-sm">
                {!model
                  ? 'This demonstration record has no backend prediction or graph. Run a real analysis to generate the lexical and syntactic graphs for a text.'
                  : model.graphReason ||
                    `The backend returned an empty ${normalized?.view ?? 'selected'} graph for this text. Nothing is drawn because there are no real nodes.`}
              </p>
            </div>
          ) : (
            <>
              <svg
                ref={svgRef}
                viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
                role="img"
                aria-label={`${normalized.view} graph for analysis ${active.id}`}
                className="mt-3 w-full touch-none rounded-2xl bg-white/70"
                style={{ cursor: drag.current ? 'grabbing' : 'grab' }}
                onPointerDown={(event) => {
                  drag.current = { x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y }
                  ;(event.currentTarget as SVGSVGElement).setPointerCapture(event.pointerId)
                }}
                onPointerMove={(event) => {
                  if (!drag.current) return
                  setPan({
                    x: drag.current.panX + (event.clientX - drag.current.x),
                    y: drag.current.panY + (event.clientY - drag.current.y),
                  })
                }}
                onPointerUp={() => {
                  drag.current = null
                }}
                onPointerLeave={() => {
                  drag.current = null
                }}
              >
                <defs>
                  {edgeTypeList.map((edgeType) => (
                    <marker
                      key={edgeType}
                      id={`arrow-${edgeType}`}
                      viewBox="0 0 10 10"
                      refX="9"
                      refY="5"
                      markerWidth="5"
                      markerHeight="5"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 0 L 10 5 L 0 10 z" fill={edgeColor(edgeType)} />
                    </marker>
                  ))}
                </defs>
                <g
                  transform={`translate(${pan.x} ${pan.y}) translate(${WIDTH / 2} ${HEIGHT / 2}) scale(${zoom}) translate(${-WIDTH / 2} ${-HEIGHT / 2})`}
                >
                  {visibleEdges.map((edge) => {
                    const from = layout.get(edge.sourceKey)
                    const to = layout.get(edge.targetKey)
                    if (!from || !to) return null
                    const activeEdge =
                      selectedNode != null &&
                      (edge.sourceKey === selectedNode || edge.targetKey === selectedNode)
                    const dimmed =
                      (focusMode != null && selectedNode != null && !focusMode.has(edge.sourceKey) && !focusMode.has(edge.targetKey)) ||
                      (selectedNode == null && matches.size > 0 && !matches.has(edge.sourceKey) && !matches.has(edge.targetKey))
                    return (
                      <g key={edge.key} opacity={dimmed ? 0.08 : activeEdge ? 0.95 : 0.35}>
                        <line
                          x1={from.x}
                          y1={from.y}
                          x2={to.x}
                          y2={to.y}
                          stroke={edgeColor(edge.edge_type)}
                          strokeWidth={activeEdge ? 2.4 : Math.max(0.7, Math.min(2, edge.weight))}
                          markerEnd={edge.directed ? `url(#arrow-${edge.edge_type})` : undefined}
                        />
                        {activeEdge && selectedEdges.length <= 40 && (
                          <text
                            x={(from.x + to.x) / 2}
                            y={(from.y + to.y) / 2 - 3}
                            textAnchor="middle"
                            fontSize="8"
                            fill="#334155"
                          >
                            {edge.dependency || edge.edge_type}
                          </text>
                        )}
                      </g>
                    )
                  })}
                  {visibleNodes.map((node) => {
                    const point = layout.get(node.key)
                    if (!point) return null
                    const degree = stats?.degree[node.key]?.total ?? 0
                    const radius = 5 + Math.min(11, Math.sqrt(degree + 1) * 2.4)
                    const isSelected = node.key === selectedNode
                    const isMatch = matches.has(node.key)
                    const dimmed =
                      (focusMode != null && selectedNode != null && !focusMode.has(node.key)) ||
                      (selectedNode == null && matches.size > 0 && !isMatch)
                    return (
                      <g
                        key={node.key}
                        className="cursor-pointer"
                        opacity={dimmed ? 0.18 : 1}
                        onPointerDown={(event) => event.stopPropagation()}
                        onClick={() => setSelectedNode(isSelected ? null : node.key)}
                      >
                        <circle
                          cx={point.x}
                          cy={point.y}
                          r={isSelected ? radius + 3 : radius}
                          fill={colorForType(node.type, typeList)}
                          stroke={isSelected ? '#111827' : isMatch ? '#f59e0b' : '#ffffff'}
                          strokeWidth={isSelected || isMatch ? 3 : 1.5}
                        />
                        <text
                          x={point.x}
                          y={point.y + radius + 10}
                          textAnchor="middle"
                          fontSize="9"
                          fill="#3b2f62"
                        >
                          {node.token.length > 14 ? `${node.token.slice(0, 13)}…` : node.token}
                        </text>
                      </g>
                    )
                  })}
                </g>
              </svg>
              <p className="mt-2 text-xs text-slate-500">
                Drag to pan, scroll or use the buttons to zoom, click a node to inspect it. Showing{' '}
                {visibleNodes.length} of {normalized.nodes.length} nodes and {visibleEdges.length} of{' '}
                {normalized.edges.length} edges for performance.
                {normalized.truncated || normalized.nodes.length > NODE_LIMIT
                  ? ' The graph was truncated for display; statistics below still describe the full returned graph.'
                  : ''}
              </p>
            </>
          )}
        </div>

        <div className="space-y-4">
          <div className={`${panel} p-4`}>
            <h4 className="text-lg font-bold">Graph statistics</h4>
            {stats && normalized ? (
              <>
                <p className="mt-1 text-xs text-slate-500">
                  Complete backend graph statistics are computed from the full response before any
                  display limit is applied.
                </p>
                <p className="mt-3 text-xs font-bold uppercase tracking-wide text-slate-500">Complete backend graph</p>
                <div className="mt-1 grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-2">
                  <Stat label="Total nodes" value={String(stats.nodeCount)} />
                  <Stat label="Total edges" value={String(stats.edgeCount)} />
                  <Stat label="Components" value={String(stats.components)} />
                  <Stat label="Density" value={fmt(stats.density)} />
                </div>

                <p className="mt-3 text-xs font-bold uppercase tracking-wide text-slate-500">Currently rendered</p>
                <div className="mt-1 grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-2">
                  <Stat label="Displayed nodes" value={String(visibleNodes.length)} />
                  <Stat label="Displayed edges" value={String(visibleEdges.length)} />
                  <Stat label="Hidden nodes" value={String(Math.max(0, stats.nodeCount - visibleNodes.length))} />
                  <Stat label="Hidden edges" value={String(Math.max(0, stats.edgeCount - visibleEdges.length))} />
                </div>
                {(stats.nodeCount > visibleNodes.length || stats.edgeCount > visibleEdges.length) && (
                  <p className="mt-2 text-xs text-slate-500">
                    Rendering limits: {NODE_LIMIT} nodes and {EDGE_LIMIT} edges. Hidden items remain in the
                    complete statistics and in selection, search and node details.
                  </p>
                )}

                <p className="mt-3 text-xs font-bold uppercase tracking-wide text-slate-500">Complete node-type distribution</p>
                <div className="mt-1 grid gap-2 sm:grid-cols-2">
                  <ul className="space-y-1 text-sm">
                    {Object.entries(stats.nodeTypes).map(([name, count]) => (
                      <li key={name} className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5">
                          <i className="h-2.5 w-2.5 rounded-full" style={{ background: colorForType(name, typeList) }} />
                          {name}
                        </span>
                        <b>{count}</b>
                      </li>
                    ))}
                  </ul>
                  <div>
                    <p className="text-xs font-bold uppercase tracking-wide text-slate-500">Complete edge-type distribution</p>
                    <ul className="mt-1 space-y-1 text-sm">
                      {Object.entries(stats.edgeTypes).map(([name, count]) => (
                        <li key={name} className="flex items-center justify-between gap-2">
                          <span className="flex items-center gap-1.5">
                            <i className="h-0.5 w-3 rounded-full" style={{ background: edgeColor(name) }} />
                            {name}
                          </span>
                          <b>{count}</b>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </>
            ) : (
              <p className="mt-2 text-sm text-slate-500">No graph statistics are available.</p>
            )}
          </div>

          <div className={`${panel} p-4`}>
            <h4 className="flex items-center gap-2 text-lg font-bold">
              <Info size={18} className="text-violet" />
              Node details
            </h4>
            {selected ? (
              <div className="mt-2 space-y-2 text-sm">
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Node ID</span>
                  <b>{selected.node_id}</b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Graph view</span>
                  <b>{selected.view}</b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Type</span>
                  <b>{selected.type}</b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Token</span>
                  <b className="break-all text-right">{selected.token}</b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Degree (in / out / total)</span>
                  <b>
                    {stats?.degree[selected.key]?.in ?? 0} / {stats?.degree[selected.key]?.out ?? 0} /{' '}
                    {stats?.degree[selected.key]?.total ?? 0}
                  </b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Position / sentence</span>
                  <b>
                    {selected.position} / {selected.sentence_index}
                  </b>
                </p>
                <p className="flex items-center justify-between">
                  <span className="text-slate-500">Stopword / POS</span>
                  <b>
                    {selected.is_stopword ? 'yes' : 'no'} / {selected.pos ?? '—'}
                  </b>
                </p>

                <div>
                  <p className="mt-2 text-xs font-bold uppercase tracking-wide text-slate-500">
                    Connected nodes ({selectedNeighbours.length})
                  </p>
                  {selectedNeighbours.length ? (
                    <div className="mt-1 flex flex-wrap gap-1.5">
                      {selectedNeighbours.slice(0, 24).map((item) => (
                        <button
                          key={item.key}
                          onClick={() => setSelectedNode(item.key)}
                          className="rounded-full bg-lilac px-2 py-0.5 text-xs font-semibold text-deep"
                        >
                          {item.token}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">This node has no connected nodes.</p>
                  )}
                </div>

                <div>
                  <p className="mt-2 text-xs font-bold uppercase tracking-wide text-slate-500">
                    Relationships ({selectedEdges.length})
                  </p>
                  {selectedEdges.length ? (
                    <ul className="mt-1 max-h-40 space-y-1 overflow-auto text-xs">
                      {selectedEdges.slice(0, 40).map((edge) => {
                        const outgoing = edge.sourceKey === selected.key
                        const other = outgoing ? edge.targetKey : edge.sourceKey
                        const otherNode = normalized?.nodes.find((node) => node.key === other)
                        return (
                          <li key={edge.key} className="flex items-center gap-1.5">
                            {outgoing ? (
                              <ArrowUpRight size={13} className="text-[#0f766e]" />
                            ) : (
                              <ArrowDownLeft size={13} className="text-[#0f766e]" />
                            )}
                            <span className="font-semibold">{edge.dependency || edge.edge_type}</span>
                            <span className="text-slate-400">{outgoing ? '→' : '←'}</span>
                            <span>{otherNode?.token ?? other}</span>
                            <span className="ml-auto text-slate-400">w={fmt(edge.weight, 2)}</span>
                          </li>
                        )
                      })}
                    </ul>
                  ) : (
                    <p className="text-sm text-slate-500">No relationship edges.</p>
                  )}
                </div>
              </div>
            ) : (
              <div className="mt-2 text-sm text-slate-600">
                <p>Click any node to see its ID, type, token, degree and relationships.</p>
                <p className="mt-2 text-xs text-slate-500">
                  Search highlights matching tokens; selecting a node highlights its neighbours and
                  dims everything else.
                </p>
              </div>
            )}
          </div>

          <div className={`${panel} p-4`}>
            <h4 className="text-lg font-bold">Legend</h4>
            <p className="mt-2 text-xs font-bold uppercase tracking-wide text-slate-500">Node colour = type</p>
            <div className="mt-1 flex flex-wrap gap-2">
              {typeList.map((type) => (
                <span key={type} className="inline-flex items-center gap-1.5 rounded-full bg-white/80 px-2.5 py-1 text-xs">
                  <i className="h-2.5 w-2.5 rounded-full" style={{ background: colorForType(type, typeList) }} />
                  {type}
                </span>
              ))}
            </div>
            <p className="mt-3 text-xs font-bold uppercase tracking-wide text-slate-500">Edge colour = type</p>
            <div className="mt-1 flex flex-wrap gap-2">
              {edgeTypeList.map((type) => (
                <span key={type} className="inline-flex items-center gap-1.5 rounded-full bg-white/80 px-2.5 py-1 text-xs">
                  <i className="h-1 w-4 rounded-full" style={{ background: edgeColor(type) }} />
                  {type}
                </span>
              ))}
            </div>
            <p className="mt-3 text-xs text-slate-500">
              Node size grows with degree. Arrows mark directed edges. Only views the backend actually
              returned are selectable; the semantic view does not exist in the graph builder.
            </p>
          </div>
        </div>
      </div>

      <div className={`${panel} p-4`}>
        <h4 className="text-lg font-bold">Graph source</h4>
        <p className="mt-1 text-sm text-slate-600">
          Analysis <b>{active.id}</b> · task <b>{model?.task}</b> · graph build{' '}
          <b>{activeGraph?.graph_spec_version ?? '—'}</b> · status{' '}
          <b>{model?.status === 'ok' ? 'scored' : model?.status ?? 'unknown'}</b>. These nodes and edges
          come from the backend graph builder for this exact text, not from a sample or demo graph.
        </p>
      </div>
    </div>
  )
}
