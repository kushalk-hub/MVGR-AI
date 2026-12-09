import { describe, expect, it } from 'vitest'
import {
  combineGraphs,
  computeStats,
  EDGE_LIMIT,
  NODE_LIMIT,
  normalizeGraph,
  type GraphStats,
} from './graphUtils'
import type { GraphView, GraphNode, GraphEdge } from '../../lib/api'

function makeView(view: string, nodeCount: number, edgeCount: number, truncated = false): GraphView {
  const nodes: GraphNode[] = Array.from({ length: nodeCount }, (_, index) => ({
    node_id: index,
    token: `tok${index}`,
    node_type: index % 2 === 0 ? 'content' : 'stopword',
    position: index,
    sentence_index: 0,
    is_stopword: index % 2 === 1,
  }))
  const edges: GraphEdge[] = Array.from({ length: Math.max(0, edgeCount) }, (_, index) => ({
    source: index,
    target: (index * 7 + 3) % Math.max(1, nodeCount),
    edge_type: 'cooccurrence',
    weight: 0.5,
    directed: false,
    distance: 1,
    dependency: null,
    sentence_index: 0,
  }))
  return { view, graph_spec_version: 'graph.v1', nodes, edges, empty: nodeCount === 0, truncated }
}

describe('graph statistics', () => {
  it('computes statistics from the complete backend graph before rendering limits', () => {
    const normalized = normalizeGraph(makeView('lexical', 5, 3))
    const stats: GraphStats = computeStats(normalized)

    expect(stats.nodeCount).toBe(5)
    expect(stats.edgeCount).toBe(3)
    expect(stats.nodeTypes).toEqual({ content: 3, stopword: 2 })
    expect(stats.edgeTypes['cooccurrence']).toBe(3)
  })

  it('keeps complete statistics ahead of frontend display caps', () => {
    const normalized = normalizeGraph(makeView('lexical', 200, 800))
    const stats = computeStats(normalized)

    expect(stats.nodeCount).toBe(200)
    expect(stats.edgeCount).toBe(800)

    const displayedNodes = normalized.nodes.slice(0, NODE_LIMIT)
    const displayedEdges = normalized.edges.slice(0, EDGE_LIMIT)
    expect(displayedNodes.length).toBe(NODE_LIMIT)
    expect(displayedEdges.length).toBe(EDGE_LIMIT)
    expect(normalized.nodes.length - displayedNodes.length).toBe(60)
    expect(normalized.edges.length - displayedEdges.length).toBe(100)
  })

  it('computes components and density from the complete graph', () => {
    const graph: GraphView = {
      view: 'lexical',
      graph_spec_version: 'graph.v1',
      nodes: [0, 1, 2, 3].map((i) => ({
        node_id: i,
        token: `tok${i}`,
        node_type: i % 2 === 0 ? 'content' : 'stopword',
        position: i,
        sentence_index: 0,
        is_stopword: i % 2 === 1,
      })),
      edges: [
        { source: 0, target: 1, edge_type: 'cooccurrence', weight: 0.5, directed: false, distance: 1, dependency: null, sentence_index: 0 },
        { source: 1, target: 2, edge_type: 'cooccurrence', weight: 0.5, directed: false, distance: 1, dependency: null, sentence_index: 0 },
        { source: 2, target: 3, edge_type: 'dependency', weight: 0.75, directed: true, distance: 2, dependency: 'nsubj', sentence_index: 0 },
      ],
      empty: false,
      truncated: false,
    }
    const stats = computeStats(normalizeGraph(graph))

    // 4 nodes and 3 edges => connected complete graph; one edge is directed,
    // so density is computed on the directed pair count (4 * 3 = 12).
    expect(stats.components).toBe(1)
    expect(stats.density).toBe(0.25)
  })

  it('reports an isolated node as its own component', () => {
    const normalized = normalizeGraph(makeView('lexical', 3, 0))
    const stats = computeStats(normalized)

    expect(stats.components).toBe(3)
    expect(stats.density).toBe(0)
  })

  it('combines multi-view graphs by summing real returned nodes and edges', () => {
    const lexical = makeView('lexical', 2, 1)
    const syntactic = makeView('syntactic', 2, 1)
    const combined = combineGraphs([lexical, syntactic])

    expect(combined.view).toBe('multi-view')
    expect(combined.nodes.length).toBe(4)
    expect(combined.edges.length).toBe(2)
    expect(computeStats(combined).nodeCount).toBe(4)
  })
})
