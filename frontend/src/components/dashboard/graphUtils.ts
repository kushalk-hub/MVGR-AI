import type { GraphEdge, GraphNode, GraphView } from '../../lib/api'

/**
 * Pure helpers for rendering the graphs returned by the backend. Every value
 * here is derived from the nodes/edges the API actually returned; nothing is
 * seeded, sampled or invented.
 */

export interface NodeView extends GraphNode {
  key: string
  view: string
  type: string
}

export interface EdgeView extends GraphEdge {
  key: string
  view: string
  sourceKey: string
  targetKey: string
}

export interface NormalizedGraph {
  view: string
  label: string
  specVersion: string
  nodes: NodeView[]
  edges: EdgeView[]
  empty: boolean
  truncated: boolean
}

export interface GraphStats {
  nodeCount: number
  edgeCount: number
  components: number
  density: number
  nodeTypes: Record<string, number>
  edgeTypes: Record<string, number>
  degree: Record<string, { in: number; out: number; total: number }>
  maxDegree: number
}

/** Rendering limits of the displayed graph (never used for statistics). */
export const NODE_LIMIT = 140
export const EDGE_LIMIT = 700

export function nodeType(node: GraphNode): string {
  if (node.pos) return node.pos
  return node.is_stopword ? 'stopword' : 'content'
}

export function normalizeGraph(graph: GraphView): NormalizedGraph {
  const key = (id: number) => `${graph.view}:${id}`
  const nodes: NodeView[] = graph.nodes.map((node) => ({
    ...node,
    key: key(node.node_id),
    view: graph.view,
    type: nodeType(node),
  }))
  const edges: EdgeView[] = graph.edges.map((edge, index) => ({
    ...edge,
    key: `${graph.view}:${edge.source}->${edge.target}:${index}`,
    view: graph.view,
    sourceKey: key(edge.source),
    targetKey: key(edge.target),
  }))
  return {
    view: graph.view,
    label: graph.view,
    specVersion: graph.graph_spec_version,
    nodes,
    edges,
    empty: graph.empty,
    truncated: graph.truncated,
  }
}

export function combineGraphs(graphs: GraphView[]): NormalizedGraph {
  const parts = graphs.map(normalizeGraph)
  const nodes = parts.flatMap((part) => part.nodes)
  const edges = parts.flatMap((part) => part.edges)
  const specVersions = [...new Set(parts.map((part) => part.specVersion))]
  return {
    view: 'multi-view',
    label: 'Multi-view',
    specVersion: specVersions.join(' + '),
    nodes,
    edges,
    empty: nodes.length === 0,
    truncated: parts.some((part) => part.truncated),
  }
}

function unionFindSets(keys: string[], edges: EdgeView[]): number {
  const parent = new Map<string, string>()
  keys.forEach((key) => parent.set(key, key))
  const find = (key: string): string => {
    let root = key
    while (parent.get(root) !== root) root = parent.get(root) as string
    while (parent.get(key) !== key) {
      const next = parent.get(key) as string
      parent.set(key, root)
      key = next
    }
    return root
  }
  const union = (a: string, b: string) => {
    if (!parent.has(a) || !parent.has(b)) return
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent.set(ra, rb)
  }
  edges.forEach((edge) => union(edge.sourceKey, edge.targetKey))
  const roots = new Set(keys.map((key) => find(key)))
  return roots.size
}

export function computeStats(graph: NormalizedGraph): GraphStats {
  const keys = graph.nodes.map((node) => node.key)
  const nodeTypes: Record<string, number> = {}
  const edgeTypes: Record<string, number> = {}
  const degree: Record<string, { in: number; out: number; total: number }> = {}
  keys.forEach((key) => {
    degree[key] = { in: 0, out: 0, total: 0 }
  })

  graph.nodes.forEach((node) => {
    nodeTypes[node.type] = (nodeTypes[node.type] ?? 0) + 1
  })
  graph.edges.forEach((edge) => {
    edgeTypes[edge.edge_type] = (edgeTypes[edge.edge_type] ?? 0) + 1
    const source = degree[edge.sourceKey]
    const target = degree[edge.targetKey]
    if (source) {
      source.out += 1
      source.total += 1
    }
    if (target) {
      target.in += 1
      target.total += 1
    }
    if (!edge.directed && source && target && edge.sourceKey !== edge.targetKey) {
      // an undirected edge contributes to both directions; the target already
      // counted once above, so only the label distribution differs.
    }
  })

  const nodeCount = graph.nodes.length
  const edgeCount = graph.edges.length
  const directed = graph.edges.some((edge) => edge.directed)
  const possible = directed
    ? nodeCount * (nodeCount - 1)
    : (nodeCount * (nodeCount - 1)) / 2
  const density = possible > 0 ? Math.min(1, edgeCount / possible) : 0
  const components = nodeCount === 0 ? 0 : unionFindSets(keys, graph.edges)
  const maxDegree = Object.values(degree).reduce(
    (value, item) => Math.max(value, item.total),
    0,
  )

  return { nodeCount, edgeCount, components, density, nodeTypes, edgeTypes, degree, maxDegree }
}

export function connectedKeys(graph: NormalizedGraph, selected: string | null): Set<string> {
  if (!selected) return new Set()
  const keys = new Set<string>([selected])
  graph.edges.forEach((edge) => {
    if (edge.sourceKey === selected) keys.add(edge.targetKey)
    if (edge.targetKey === selected) keys.add(edge.sourceKey)
  })
  return keys
}

export interface Point {
  x: number
  y: number
}

/**
 * Small deterministic force-directed layout. It runs on the (already capped)
 * set of visible nodes and edges only, so large graphs stay responsive.
 */
export function forceLayout(
  nodes: NodeView[],
  edges: EdgeView[],
  width: number,
  height: number,
  iterations = 140,
): Map<string, Point> {
  const positions = new Map<string, Point>()
  const count = Math.max(nodes.length, 1)
  const radius = Math.min(width, height) * 0.36
  nodes.forEach((node, index) => {
    const angle = (index / count) * Math.PI * 2
    const jitter = ((index * 2654435761) % 1000) / 1000
    positions.set(node.key, {
      x: width / 2 + Math.cos(angle) * radius * (0.6 + jitter * 0.4),
      y: height / 2 + Math.sin(angle) * radius * (0.6 + jitter * 0.4),
    })
  })

  const present = new Set(nodes.map((node) => node.key))
  const links = edges.filter(
    (edge) => present.has(edge.sourceKey) && present.has(edge.targetKey) && edge.sourceKey !== edge.targetKey,
  )
  const area = width * height
  const k = Math.sqrt(area / count)
  const cooling = 0.9 / iterations

  for (let step = 0; step < iterations; step += 1) {
    const temperature = Math.max(0.4, (1 - step / iterations) * k * 0.12)
    // repulsion
    for (let i = 0; i < nodes.length; i += 1) {
      const a = positions.get(nodes[i].key) as Point
      for (let j = i + 1; j < nodes.length; j += 1) {
        const b = positions.get(nodes[j].key) as Point
        let dx = a.x - b.x
        let dy = a.y - b.y
        let dist = Math.hypot(dx, dy)
        if (dist < 0.01) {
          dx = (i - j) * 0.1 + 0.01
          dy = (j - i) * 0.1 + 0.01
          dist = Math.hypot(dx, dy)
        }
        const force = (k * k) / dist
        const fx = (dx / dist) * force
        const fy = (dy / dist) * force
        a.x += fx * 0.01
        a.y += fy * 0.01
        b.x -= fx * 0.01
        b.y -= fy * 0.01
      }
    }
    // attraction along real edges
    links.forEach((edge) => {
      const a = positions.get(edge.sourceKey) as Point
      const b = positions.get(edge.targetKey) as Point
      const dx = a.x - b.x
      const dy = a.y - b.y
      const dist = Math.max(0.01, Math.hypot(dx, dy))
      const force = (dist * dist) / k
      const fx = (dx / dist) * force * 0.01
      const fy = (dy / dist) * force * 0.01
      a.x -= fx
      a.y -= fy
      b.x += fx
      b.y += fy
    })
    // gravity toward centre + cooling
    const cx = width / 2
    const cy = height / 2
    nodes.forEach((node) => {
      const point = positions.get(node.key) as Point
      point.x += (cx - point.x) * cooling
      point.y += (cy - point.y) * cooling
      point.x = Math.max(24, Math.min(width - 24, point.x))
      point.y = Math.max(24, Math.min(height - 24, point.y))
      point.x += ((node.node_id * 37) % 7 - 3) * temperature * 0.02
      point.y += ((node.node_id * 53) % 7 - 3) * temperature * 0.02
    })
  }
  return positions
}

export const VIEW_PALETTE = [
  '#7c3aed',
  '#2563eb',
  '#0d9488',
  '#db2777',
  '#d97706',
  '#4f46e5',
  '#059669',
  '#9333ea',
]

export function colorForType(type: string, types: string[]): string {
  const index = Math.max(0, types.indexOf(type))
  return VIEW_PALETTE[index % VIEW_PALETTE.length]
}

export function edgeColor(edgeType: string): string {
  if (edgeType === 'dependency') return '#0f766e'
  if (edgeType === 'cooccurrence') return '#7c3aed'
  return '#64748b'
}
