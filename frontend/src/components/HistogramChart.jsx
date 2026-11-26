import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts'
import { getChartPalette } from '../theme'

function formatBalanceLabel(dollars) {
  if (Math.abs(dollars) < 1) return '$0'
  if (Math.abs(dollars) < 1e6) return `$${Math.round(dollars / 1e3)}k`
  return `$${(dollars / 1e6).toFixed(1)}M`
}

function binData(values, successFlags, numBins = 60) {
  const successful = values.filter((v, i) =>
    successFlags?.length === values.length ? successFlags[i] : v > 1,
  )
  const successfulCount = successful.length
  const successRate = values.length
    ? ((successfulCount / values.length) * 100).toFixed(1)
    : '0.0'
  if (successfulCount === 0) return { bins: [], median: 0, successRate }

  const sorted = [...successful].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  const median =
    sorted.length % 2
      ? sorted[middle]
      : (sorted[middle - 1] + sorted[middle]) / 2
  const min = sorted[0]
  const max = sorted[sorted.length - 1]

  if (max <= min) {
    return {
      bins: [{ id: 0, label: formatBalanceLabel(min), count: successfulCount, mid: min / 1e6 }],
      median: median / 1e6,
      medianDollars: median,
      successRate,
    }
  }

  const width = (max - min) / numBins
  const bins = Array.from({ length: numBins }, (_, i) => ({
    start: min + i * width,
    end: min + (i + 1) * width,
    count: 0,
  }))

  successful.forEach((v) => {
    const idx = Math.min(Math.floor((v - min) / width), numBins - 1)
    bins[idx].count++
  })

  return {
    bins: bins.map((b, i) => ({
      id: i,
      label: formatBalanceLabel((b.start + b.end) / 2),
      count: b.count,
      mid: (b.start + b.end) / 2 / 1e6,
    })),
    median: median / 1e6,
    medianDollars: median,
    successRate,
  }
}

function HistTooltip({ active, payload }) {
  if (!active || !payload?.length) return null
  const d = payload[0]?.payload
  return (
    <div className="chart-tooltip">
      <p className="tooltip-title">{d.label}</p>
      <p>Count: {d.count}</p>
    </div>
  )
}

export default function HistogramChart({
  finalBalances,
  successFlags,
  successProbability,
  theme = 'light',
}) {
  if (!finalBalances?.length) return null

  const { bins, median, medianDollars, successRate } = binData(finalBalances, successFlags)
  const { grid, tick, bar, median: medianColor } = getChartPalette(theme)

  if (bins.length === 0) {
    return (
      <div className="card chart-card">
        <h3>Final Balance Distribution</h3>
        <p className="empty-chart">No successful paths to display.</p>
      </div>
    )
  }

  const medianBin = bins.reduce(
    (best, b) => (Math.abs(b.mid - median) < Math.abs(best.mid - median) ? b : best),
    bins[0],
  )

  return (
    <div className="card chart-card" data-theme-chart={theme}>
      <h3>
        Final Balance Distribution{' '}
        <span className="chart-subtitle">
          Successful paths (including $0) · Success rate: {successProbability ?? successRate}%
        </span>
      </h3>
      <ResponsiveContainer width="100%" height={360}>
        <BarChart data={bins} margin={{ top: 24, right: 20, bottom: 20, left: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={grid} />
          <XAxis
            dataKey="id"
            tickFormatter={(id) => bins[id]?.label ?? ''}
            tick={{ fontSize: 10, fill: tick }}
            interval={Math.max(0, Math.floor(bins.length / 10) - 1)}
            label={{
              value: 'Final Balance',
              position: 'insideBottom',
              offset: -10,
              fontSize: 12,
              fill: tick,
            }}
          />
          <YAxis
            tick={{ fontSize: 11, fill: tick }}
            label={{
              value: 'Frequency',
              angle: -90,
              position: 'insideLeft',
              offset: 0,
              fontSize: 12,
              fill: tick,
            }}
          />
          <Tooltip content={<HistTooltip />} />
          <Bar dataKey="count" fill={bar} radius={[2, 2, 0, 0]} />
          <ReferenceLine
            x={medianBin.id}
            stroke={medianColor}
            strokeDasharray="6 3"
            strokeWidth={2}
            label={{
              value: `Median: ${formatBalanceLabel(medianDollars)}`,
              position: 'top',
              fontSize: 11,
              fill: medianColor,
            }}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
