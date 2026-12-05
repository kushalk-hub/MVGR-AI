import { useState } from 'react'
import type { Result } from './heuristics'

export default function SentenceGraph({ res }: { res: Result }) {
  const [sel, setSel] = useState('')
  const pos = res.sentences.map((_, i) => { const t = i / res.sentences.length * Math.PI * 2 - Math.PI / 2; return [210 + 110 * Math.cos(t), 150 + 94 * Math.sin(t)] })
  return (<>
    <svg viewBox="0 0 420 300" className="mx-auto w-full max-w-xl">{res.edges.map((e, i) => <line key={i} x1={pos[e[0]][0]} y1={pos[e[0]][1]} x2={pos[e[1]][0]} y2={pos[e[1]][1]} stroke="#9a4be8" strokeWidth={1 + e[2] * 6} opacity=".6" />)}
      {res.sentences.map((s, i) => <g key={i} className="cursor-pointer" onClick={() => setSel(`S${i + 1}: ${s}`)}><circle cx={pos[i][0]} cy={pos[i][1]} r={10 + Math.min(8, res.lens[i] / 3)} fill="#7b34d4" stroke="#fff" strokeWidth="2" /><text x={pos[i][0]} y={pos[i][1] + 4} textAnchor="middle" fontSize="11" fill="#fff" fontWeight="700">{i + 1}</text></g>)}</svg>
    <p className="text-xs text-slate-500">Nodes are sentences; links join sentences that share vocabulary. Click a node to read it.</p><p className="mt-1 text-sm">{sel}</p></>)
}
