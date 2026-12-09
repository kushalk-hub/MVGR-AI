import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Fingerprint,
  HelpCircle,
  Info,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react'
import type { EvidenceSummary } from '../../lib/api'

const panel =
  'rounded-[26px] border border-white/80 bg-white/75 shadow-[0_10px_30px_rgba(147,51,234,.10)] backdrop-blur-xl'

function statusTone(status: string): string {
  if (status === 'available' || status === 'detected') return 'bg-[#d9f7e4] text-[#12823f]'
  if (status === 'partial' || status === 'inconclusive') return 'bg-amber-100 text-amber-800'
  if (status === 'not_detected') return 'bg-[#dbeafe] text-[#1e3a8a]'
  if (status === 'unsupported' || status === 'unavailable') return 'bg-slate-100 text-slate-600'
  return 'bg-lilac text-deep'
}

function StatusPill({ status }: { status: string }) {
  return (
    <span className={`rounded-full px-3 py-1 text-xs font-bold capitalize ${statusTone(status)}`}>
      {status.replace(/_/g, ' ')}
    </span>
  )
}

function formatValue(value: number | null): string {
  if (value == null || !Number.isFinite(value)) return 'Not available'
  if (Number.isInteger(value)) return value.toLocaleString()
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 2 })
  if (Math.abs(value) < 0.001 && value !== 0) return value.toExponential(2)
  return Number(value.toFixed(4)).toString()
}

function FeatureList({ features }: { features: { name: string; label: string; value: number | null }[] }) {
  if (!features.length) return <p className="text-sm text-slate-500">No features were returned.</p>
  return (
    <dl className="mt-2 grid gap-x-4 gap-y-1.5 text-sm sm:grid-cols-2">
      {features.map((feature) => (
        <div key={feature.name} className="flex items-baseline justify-between gap-3 border-b border-lilac/60 pb-1">
          <dt className="text-slate-600">{feature.label}</dt>
          <dd className="text-right font-semibold">{formatValue(feature.value)}</dd>
        </div>
      ))}
    </dl>
  )
}

function DetectionIcon({ status }: { status: string }) {
  if (status === 'detected') return <ShieldAlert size={26} className="text-[#b45309]" />
  if (status === 'not_detected') return <XCircle size={24} className="text-[#1e3a8a]" />
  if (status === 'inconclusive') return <HelpCircle size={24} className="text-amber-600" />
  return <Ban size={24} className="text-slate-500" />
}

export default function FingerprintWatermark({
  evidence,
  reason,
}: {
  evidence: EvidenceSummary | null
  reason?: string | null
}) {
  if (!evidence) {
    return (
      <div className={`${panel} p-6`}>
        <h3 className="flex items-center gap-2 text-2xl font-bold">
          <Fingerprint className="text-violet" /> Fingerprint &amp; watermark
        </h3>
        <div className="mt-3 rounded-2xl border border-slate-200 bg-slate-50 p-4 text-slate-700">
          <p className="font-semibold">No evidence is stored for this record.</p>
          <p className="mt-1 text-sm">
            {reason ||
              'Demo and historical placeholder rows carry no fingerprint or watermark features. Run a real analysis to compute them; nothing is filled in with example values.'}
          </p>
        </div>
      </div>
    )
  }

  const fingerprint = evidence.fingerprint
  const watermark = evidence.watermark
  const detection = watermark.detection
  const thresholds = Object.entries(watermark.thresholds ?? {})

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <div className={`${panel} p-6`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-2xl font-bold">
            <Fingerprint className="text-violet" /> Fingerprint features
          </h3>
          <StatusPill status={fingerprint.status} />
        </div>
        <p className="mt-1 text-sm text-slate-600">
          Extracted from this exact text by the live stylometric, Writeprints and GLTR extractors.
        </p>

        <div className="mt-3 grid grid-cols-3 gap-2 text-center">
          <div className="rounded-xl bg-lilac/60 p-2">
            <p className="text-[11px] font-semibold uppercase text-slate-500">Characters</p>
            <p className="text-lg font-bold">{fingerprint.characters.toLocaleString()}</p>
          </div>
          <div className="rounded-xl bg-lilac/60 p-2">
            <p className="text-[11px] font-semibold uppercase text-slate-500">Words</p>
            <p className="text-lg font-bold">{fingerprint.words.toLocaleString()}</p>
          </div>
          <div className="rounded-xl bg-lilac/60 p-2">
            <p className="text-[11px] font-semibold uppercase text-slate-500">Sentences</p>
            <p className="text-lg font-bold">{fingerprint.sentences.toLocaleString()}</p>
          </div>
        </div>

        <p className="mt-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
          {fingerprint.hash_algorithm || 'SHA-256'} exact text hash (not author identification)
        </p>
        <code className="mt-1 block break-all rounded-xl bg-white/80 p-2 text-[11px] text-slate-700">{fingerprint.sha256}</code>
        {fingerprint.sha256_note && <p className="mt-1 text-xs text-slate-500">{fingerprint.sha256_note}</p>}

        <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">
          <p className="flex items-center gap-2 font-bold">
            <AlertTriangle size={17} /> {fingerprint.reference_index.label || 'Reference matching'}: {fingerprint.reference_index.status.replace(/_/g, ' ')}
          </p>
          <p className="mt-1">{fingerprint.reference_index.reason}</p>
        </div>

        <div className="mt-4 space-y-3">
          {fingerprint.groups.map((group) => (
            <div key={group.name} className="rounded-2xl border border-lilac bg-white/70 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="font-bold">{group.name}</h4>
                  {group.description && <p className="text-xs text-slate-500">{group.description}</p>}
                </div>
                <StatusPill status={group.status} />
              </div>
              {group.status === 'available' ? (
                <FeatureList
                  features={group.features.map((feature) => ({
                    name: feature.name,
                    label: feature.label.startsWith(`${group.name} `)
                      ? feature.label.slice(group.name.length + 1).replace(/^(\w)/, (c) => c.toUpperCase())
                      : feature.label,
                    value: feature.value,
                  }))}
                />
              ) : (
                <p className="mt-1 text-sm text-slate-600">{group.reason || 'Not available for this text.'}</p>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className={`${panel} p-6`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-2xl font-bold">
            <ShieldCheck className="text-violet" /> Watermark
          </h3>
          <StatusPill status={detection.status} />
        </div>

        <div className="mt-3 rounded-2xl border border-lilac bg-white/70 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="font-bold">Feature extraction</h4>
            <StatusPill status={watermark.feature_extraction.status} />
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Provider: <b>{watermark.feature_extraction.provider}</b>. These are green-list statistics computed
            from the text, not a verdict.
          </p>
          {watermark.feature_extraction.status === 'available' ? (
            <FeatureList features={watermark.feature_extraction.features} />
          ) : (
            <p className="mt-2 text-sm text-slate-600">{watermark.feature_extraction.reason || 'Watermark feature extraction is not available for this text.'}</p>
          )}
        </div>

        <div className="mt-3 rounded-2xl border border-lilac bg-white/70 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="flex items-center gap-2 font-bold">
              <DetectionIcon status={detection.status} /> Detection
            </h4>
            <StatusPill status={detection.status} />
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Key configured: <b>{detection.key_configured ? 'yes' : 'no'}</b>
            {detection.detected != null && (
              <>
                {' '}· Detected: <b>{detection.detected ? 'yes' : 'no'}</b>
              </>
            )}
            {detection.confidence != null && (
              <>
                {' '}· Confidence: <b>{formatValue(detection.confidence)}</b>
              </>
            )}
          </p>
          {detection.details && <p className="mt-2 text-sm text-slate-700">{detection.details}</p>}
          {thresholds.length > 0 && (
            <div className="mt-2 rounded-xl border border-lilac bg-white/70 p-2 text-sm text-slate-700">
              <p className="flex items-center gap-2 font-semibold">
                <Info size={16} /> Configured watermark thresholds
              </p>
              <p className="mt-1">
                {thresholds.map(([key, value]) => (
                  <span key={key} className="mr-2 rounded-full bg-lilac/70 px-2 py-0.5 text-xs font-semibold text-deep">
                    {key.replace(/_/g, ' ')}: {String(value)}
                  </span>
                ))}
              </p>
              <p className="mt-1 text-xs">
                These are public scheme thresholds. The verification key is stored on the backend only and is
                never sent to this interface.
              </p>
            </div>
          )}
          {!detection.key_configured && (
            <div className="mt-2 rounded-xl border border-slate-200 bg-slate-50 p-2 text-sm text-slate-700">
              <p className="flex items-center gap-2 font-semibold">
                <Ban size={16} /> Detection is not available
              </p>
              <p className="mt-1">
                A reliable watermark test requires the exact scheme and the key used at generation time.
                Without them the result is reported as unsupported — never as “no watermark”.
              </p>
            </div>
          )}
          {detection.status === 'not_detected' && (
            <div className="mt-2 rounded-xl border border-[#bfdbfe] bg-[#eff6ff] p-2 text-sm text-[#1e3a8a]">
              <p className="flex items-center gap-2 font-semibold">
                <CheckCircle2 size={16} /> Tested scheme not detected
              </p>
              <p className="mt-1">
                This only rules out the configured scheme with this key. It is not evidence of human
                authorship.
              </p>
            </div>
          )}
          <p className="mt-2 text-xs italic text-slate-500">{detection.note}</p>
        </div>

        {evidence.limitations.length > 0 && (
          <ul className="mt-4 space-y-1.5 text-xs text-slate-600">
            {evidence.limitations.map((limit) => (
              <li key={limit} className="flex items-start gap-2">
                <i className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-violet" />
                {limit}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
