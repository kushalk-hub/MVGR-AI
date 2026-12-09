import { useMemo } from 'react'
import { Fingerprint, Layers, Network, ScanText, ShieldCheck } from 'lucide-react'
import type { Row } from './heuristics'
import { combineGraphs, computeStats, normalizeGraph } from './graphUtils'

const panel =
  'rounded-[26px] border border-white/80 bg-white/75 shadow-[0_10px_30px_rgba(147,51,234,.10)] backdrop-blur-xl'

interface Entry {
  category: string
  feature: string
  value: string
  explanation: string
  source: string
  status: string
}

function fmt(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return 'Not available'
  if (Number.isInteger(value)) return value.toLocaleString()
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 2 })
  if (Math.abs(value) < 0.001 && value !== 0) return value.toExponential(2)
  return Number(value.toFixed(4)).toString()
}

function tone(status: string): string {
  const value = status.toLowerCase()
  if (value.includes('available') || value.includes('computed') || value.includes('detected'))
    return 'bg-[#d9f7e4] text-[#12823f]'
  if (value.includes('unsupported') || value.includes('unavailable') || value.includes('no evidence'))
    return 'bg-slate-100 text-slate-600'
  return 'bg-amber-100 text-amber-800'
}

function Category({ icon, title, status, detail }: { icon: React.ReactNode; title: string; status: string; detail: string }) {
  return (
    <div className={`${panel} p-4`}>
      <div className="flex items-center justify-between gap-2">
        <h4 className="flex items-center gap-2 font-bold">
          {icon}
          {title}
        </h4>
        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${tone(status)}`}>{status}</span>
      </div>
      <p className="mt-1 text-xs text-slate-600">{detail}</p>
    </div>
  )
}

export default function EvidenceExplorer({
  rows,
  selectedId,
  onSelect,
}: {
  rows: Row[]
  selectedId?: string | null
  onSelect?: (id: string) => void
}) {
  const candidates = useMemo(
    () => rows.filter((row) => Boolean(row.res?.model)),
    [rows],
  )
  const active = candidates.find((row) => row.id === selectedId) ?? candidates[0] ?? null
  const model = active?.res?.model
  const evidence = model?.evidence ?? null
  const graphs = model?.graphs ?? null

  const entries = useMemo<Entry[]>(() => {
    if (!active || !model) return []
    const items: Entry[] = []

    items.push({
      category: 'Model prediction',
      feature: 'Predicted class',
      value: model.label ?? model.status.replace(/_/g, ' '),
      explanation: `Decision threshold ${fmt(model.threshold)} under the finalized ${model.candidate ?? 'fusion'} rule.`,
      source: `backend fusion · ${model.candidate ?? model.architecture ?? 'multi-view'}`,
      status: model.status,
    })
    if (model.probability != null) {
      items.push({
        category: 'Model prediction',
        feature: 'Fused positive-class probability',
        value: fmt(model.probability),
        explanation: 'Probability of the positive class after the frozen fusion arithmetic; not an authorship proof.',
        source: 'backend fusion · weighted/stacked rule',
        status: 'computed',
      })
    }
    Object.entries(model.familyProbabilities ?? {}).forEach(([family, value]) => {
      items.push({
        category: 'Model prediction',
        feature: `${family} branch probability`,
        value: fmt(value),
        explanation: 'Per-branch probability averaged across the configured views/seeds before fusion.',
        source: `backend branch · ${family}`,
        status: 'computed',
      })
    })

    if (graphs?.length) {
      const views = graphs.length > 1 ? [...graphs, ...[]] : graphs
      views.forEach((graph) => {
        const stats = computeStats(normalizeGraph(graph))
        const source = `graph_engine · ${graph.view}`
        items.push(
          {
            category: 'Graph-derived evidence',
            feature: `${graph.view} nodes`,
            value: fmt(stats.nodeCount),
            explanation: 'Distinct nodes returned by the configured graph builder for this text.',
            source,
            status: graph.empty ? 'empty' : 'computed',
          },
          {
            category: 'Graph-derived evidence',
            feature: `${graph.view} edges`,
            value: fmt(stats.edgeCount),
            explanation: 'Edges returned by the configured graph builder; direction and type are preserved.',
            source,
            status: graph.empty ? 'empty' : 'computed',
          },
          {
            category: 'Graph-derived evidence',
            feature: `${graph.view} components / density`,
            value: `${stats.components} / ${fmt(stats.density)}`,
            explanation: 'Connected components (undirected) and density computed from the returned graph only.',
            source,
            status: graph.empty ? 'empty' : 'computed',
          },
        )
      })
      if (graphs.length > 1) {
        const combined = computeStats(combineGraphs(graphs))
        items.push({
          category: 'Graph-derived evidence',
          feature: 'Multi-view nodes / edges',
          value: `${fmt(combined.nodeCount)} / ${fmt(combined.edgeCount)}`,
          explanation: 'Sum of the real lexical and syntactic graphs; no cross-view edges are invented.',
          source: 'graph_engine · multi-view',
          status: 'computed',
        })
      }
    } else {
      items.push({
        category: 'Graph-derived evidence',
        feature: 'Graph views',
        value: 'Unavailable',
        explanation: model.graphReason || 'No graph was returned for this prediction.',
        source: 'graph_engine',
        status: 'unavailable',
      })
    }

    if (evidence) {
      evidence.fingerprint.groups.forEach((group) => {
        if (!group.features.length) {
          items.push({
            category: 'Fingerprint feature',
            feature: `${group.name} features`,
            value: 'Not available',
            explanation: group.reason || 'No features were returned for this group.',
            source: `fingerprinting · ${group.name}`,
            status: group.status,
          })
          return
        }
        group.features.forEach((feature) => {
          const label = feature.label.startsWith(`${group.name} `)
            ? feature.label.slice(group.name.length + 1)
            : feature.label
          items.push({
            category: 'Fingerprint feature',
            feature: `${group.name} · ${label}`,
            value: fmt(feature.value),
            explanation: 'Stylometric value measured on this text. It describes style; it is not a match to an author.',
            source: `fingerprinting · ${group.name}`,
            status: group.status,
          })
        })
      })
      items.push({
        category: 'Fingerprint feature',
        feature: 'Reference matching',
        value: 'Not computed',
        explanation: evidence.fingerprint.reference_index.reason,
        source: 'fingerprinting · reference index',
        status: evidence.fingerprint.reference_index.status,
      })

      evidence.watermark.feature_extraction.features.forEach((feature) => {
        items.push({
          category: 'Watermark feature',
          feature: feature.label,
          value: fmt(feature.value),
          explanation: 'Green-list statistic computed from the text. Feature extraction is not detection.',
          source: `watermark · ${evidence.watermark.feature_extraction.provider}`,
          status: evidence.watermark.feature_extraction.status,
        })
      })
      items.push({
        category: 'Watermark detection',
        feature: 'Detection verdict',
        value: evidence.watermark.detection.status.replace(/_/g, ' '),
        explanation: evidence.watermark.detection.details || evidence.watermark.detection.note,
        source: `watermark · ${evidence.watermark.detection.provider}`,
        status: evidence.watermark.detection.key_configured ? evidence.watermark.detection.status : 'unsupported (no key)',
      })
    } else {
      items.push({
        category: 'Fingerprint feature',
        feature: 'Fingerprint / watermark evidence',
        value: 'Not available',
        explanation: model.evidenceReason || 'This record has no stored evidence payload.',
        source: 'backend evidence',
        status: 'unavailable',
      })
    }

    return items
  }, [active, model, graphs, evidence])

  if (!active || !model) {
    return (
      <div className={`${panel} p-8 text-center`}>
        <span className="mx-auto grid h-16 w-16 place-items-center rounded-3xl bg-lilac text-deep">
          <Layers size={34} />
        </span>
        <h3 className="mt-4 text-2xl font-extrabold">No real evidence to explore yet</h3>
        <p className="mx-auto mt-2 max-w-xl text-slate-600">
          Demo history rows contain labels only. Run a real analysis to store classification, graph,
          fingerprint and watermark evidence; every value here is then read from that analysis.
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-5">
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
          {candidates.map((row) => (
            <option key={row.id} value={row.id}>
              {row.id} · {row.preview}
            </option>
          ))}
        </select>
        <span className="rounded-full bg-lilac px-3 py-1 text-xs font-semibold text-deep">
          {entries.length} evidence rows
        </span>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Category
          icon={<ScanText size={20} className="text-violet" />}
          title="Classification"
          status={model.status === 'ok' ? 'available' : model.status}
          detail={`${model.label ?? 'No label'} · ${model.task}`}
        />
        <Category
          icon={<Network size={20} className="text-[#1d4ed8]" />}
          title="Graph evidence"
          status={graphs?.length ? 'available' : 'unavailable'}
          detail={graphs?.map((graph) => `${graph.view}: ${graph.nodes.length}n/${graph.edges.length}e`).join(' · ') || 'No graph'}
        />
        <Category
          icon={<Fingerprint size={20} className="text-[#7e22ce]" />}
          title="Fingerprint"
          status={evidence?.fingerprint.status ?? 'unavailable'}
          detail={
            evidence
              ? `${evidence.fingerprint.words} words · ${evidence.fingerprint.sentences} sentences · reference index ${evidence.fingerprint.reference_index.status}`
              : model.evidenceReason || 'No stored fingerprint features'
          }
        />
        <Category
          icon={<ShieldCheck size={20} className="text-[#0f766e]" />}
          title="Watermark"
          status={evidence?.watermark.detection.status ?? 'unavailable'}
          detail={
            evidence
              ? `feature extraction ${evidence.watermark.feature_extraction.status} · key ${evidence.watermark.detection.key_configured ? 'configured' : 'not configured'}`
              : 'No stored watermark features'
          }
        />
      </div>

      <div className={`${panel} p-5`}>
        <h3 className="text-xl font-bold">Evidence table</h3>
        <p className="mt-1 text-sm text-slate-600">
          Extracted features, model predictions, graph-derived evidence and watermark indicators are
          labelled separately. Statistical evidence is evidence, not definitive proof.
        </p>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[860px] text-left text-sm">
            <thead>
              <tr className="border-b border-lilac text-xs uppercase tracking-wide text-slate-500">
                <th className="py-2 pr-3 font-bold">Category</th>
                <th className="py-2 pr-3 font-bold">Extracted feature</th>
                <th className="py-2 pr-3 font-bold">Observed value</th>
                <th className="py-2 pr-3 font-bold">Explanation</th>
                <th className="py-2 pr-3 font-bold">Source / method</th>
                <th className="py-2 font-bold">Status</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry, index) => (
                <tr key={`${entry.category}-${entry.feature}-${index}`} className="border-b border-lilac/50 align-top">
                  <td className="py-2 pr-3 font-semibold text-deep">{entry.category}</td>
                  <td className="py-2 pr-3">{entry.feature}</td>
                  <td className="py-2 pr-3 font-semibold">{entry.value}</td>
                  <td className="py-2 pr-3 text-slate-600">{entry.explanation}</td>
                  <td className="py-2 pr-3 text-slate-500">{entry.source}</td>
                  <td className="py-2">
                    <span className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${tone(entry.status)}`}>
                      {entry.status.replace(/_/g, ' ')}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className={`${panel} p-5`}>
        <h3 className="text-xl font-bold">Input text (actual stored text)</h3>
        <p className="mt-2 whitespace-pre-wrap text-[15px] leading-snug text-slate-700">{active.text}</p>
      </div>
    </div>
  )
}
