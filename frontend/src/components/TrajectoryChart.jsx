import { useState } from 'react'
import {
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from 'recharts'
import { getChartPalette } from '../theme'

function formatMillionsTick(millions) {
  if (Math.abs(millions) < 1e-6) return '$0'
  if (Math.abs(millions) < 1) {
    return `$${Math.round(millions * 1000)}k`
  }
  return Math.abs(millions) < 10
    ? `$${millions.toFixed(1)}M`
    : `$${millions.toFixed(0)}M`
}

function formatYearLabel(year) {
  return `Year ${Number(Number(year).toFixed(2))}`
}

function buildChartData(trajectory) {
  const { years, percentiles, sample_paths } = trajectory
  const p5 = percentiles.p5 || []
  const p25 = percentiles.p25 || []
  const p50 = percentiles.p50 || []
  const p75 = percentiles.p75 || []
  const p95 = percentiles.p95 || []

  return years.map((year, i) => {
    const entry = {
      year,
      base: (p5[i] || 0) / 1e6,
      lower_band: ((p25[i] || 0) - (p5[i] || 0)) / 1e6,
      inner_band: ((p75[i] || 0) - (p25[i] || 0)) / 1e6,
      upper_band: ((p95[i] || 0) - (p75[i] || 0)) / 1e6,
      median: (p50[i] || 0) / 1e6,
      _p5: (p5[i] || 0) / 1e6,
      _p25: (p25[i] || 0) / 1e6,
      _p50: (p50[i] || 0) / 1e6,
      _p75: (p75[i] || 0) / 1e6,
      _p95: (p95[i] || 0) / 1e6,
    }
    if (sample_paths) {
      sample_paths.forEach((path, j) => {
        entry[`s${j}`] = (path[i] || 0) / 1e6
      })
    }
    return entry
  })
}

function CustomTooltip({ active, payload, palette }) {
  if (!active || !payload?.length) return null
  const d = payload[0]?.payload
  if (!d) return null

  return (
    <div className="chart-tooltip">
      <p className="tooltip-title">{formatYearLabel(d.year)}</p>
      <p style={{ color: palette.p95 }}>P95: ${d._p95?.toFixed(2)}M</p>
      <p style={{ color: palette.p75 }}>P75: ${d._p75?.toFixed(2)}M</p>
      <p style={{ color: palette.p50, fontWeight: 600 }}>
        Median: ${d._p50?.toFixed(2)}M
      </p>
      <p style={{ color: palette.p75 }}>P25: ${d._p25?.toFixed(2)}M</p>
      <p style={{ color: palette.p95 }}>P5: ${d._p5?.toFixed(2)}M</p>
    </div>
  )
}

const REF_LINE_COLORS_LIGHT = [
  '#15803d', '#7c3aed', '#c2410c', '#0e7490', '#be123c', '#4338ca',
]
const REF_LINE_COLORS_DARK = [
  '#4ade80', '#c4b5fd', '#fb923c', '#22d3ee', '#fb7185', '#a5b4fc',
]

function prepareReferenceMarkers(lines, maxYear, refColors, retirementColor) {
  const visible = [...lines]
    .filter((rl) => rl.year >= 0 && rl.year <= maxYear)
    .sort((a, b) => a.year - b.year)

  return visible.map((rl, i) => {
    const isRetirement = rl.name === 'Retirement Starts'
    const stroke = isRetirement ? retirementColor : refColors[i % refColors.length]
    return {
      year: rl.year,
      stroke,
      isRetirement,
      marker: String(i + 1),
      items: [{
        name: rl.name,
        year: rl.year,
        stroke,
      }],
    }
  })
}

/** Short numeric badge on the line — full names live in the legend chips. */
function RefMarkerLabel({ viewBox, marker, fill, lane = 0 }) {
  const x = viewBox?.x ?? 0
  const y = viewBox?.y ?? 0
  return (
    <g transform={`translate(${x}, ${y - 8 - lane * 18})`}>
      <circle r={9} fill={fill} opacity={0.95} />
      <text
        textAnchor="middle"
        dominantBaseline="central"
        fill="#fff"
        fontSize={10}
        fontWeight={700}
      >
        {marker}
      </text>
    </g>
  )
}

export default function TrajectoryChart({
  trajectory,
  trajectoryReal = null,
  referenceLines = [],
  theme = 'light',
}) {
  const [mode, setMode] = useState('nominal') // 'nominal' | 'real'
  const active =
    mode === 'real' && trajectoryReal ? trajectoryReal : trajectory
  if (!active) return null

  const data = buildChartData(active)
  const maxYear = data.at(-1)?.year ?? 0
  const sampleKeys = active.sample_paths
    ? active.sample_paths.map((_, i) => `s${i}`)
    : []

  const palette = getChartPalette(theme)
  const { grid, tick, median, bandOuter, bandInner, sample, ref: refDefault } = palette
  const refColors = theme === 'dark' ? REF_LINE_COLORS_DARK : REF_LINE_COLORS_LIGHT
  const markers = prepareReferenceMarkers(referenceLines, maxYear, refColors, refDefault)
  const isReal = mode === 'real' && trajectoryReal

  // Flatten for the chip legend (one chip per original event, shared color if clustered)
  const legendChips = markers.flatMap((m) =>
    m.items.map((item) => ({
      ...item,
      marker: m.marker,
    }))
  )

  return (
    <div className="card chart-card trajectory-chart-card">
      <div className="chart-title-row">
        <h3>Portfolio Trajectories</h3>
        {trajectoryReal && (
          <div className="chart-mode-toggle" role="group" aria-label="Balance units">
            <button
              type="button"
              className={mode === 'nominal' ? 'active' : ''}
              onClick={() => setMode('nominal')}
            >
              Nominal
            </button>
            <button
              type="button"
              className={mode === 'real' ? 'active' : ''}
              onClick={() => setMode('real')}
            >
              Real (today&apos;s $)
            </button>
          </div>
        )}
      </div>
      <p className="chart-subtitle">
        {isReal
          ? 'Inflation-adjusted balances in today’s purchasing power.'
          : 'Nominal dollar balances (not adjusted for inflation).'}
      </p>
      {legendChips.length > 0 && (
        <ul className="traj-ref-legend" aria-label="Timeline markers">
          {legendChips.map((chip, i) => (
            <li key={`${chip.name}-${chip.year}-${i}`} className="traj-ref-chip">
              <span className="traj-ref-badge" style={{ background: chip.stroke }}>
                {chip.marker}
              </span>
              <span className="traj-ref-name">{chip.name}</span>
              <span className="traj-ref-year">
                yr {Number(chip.year.toFixed(2))}
              </span>
            </li>
          ))}
        </ul>
      )}
      <ResponsiveContainer width="100%" height={420}>
        <ComposedChart data={data} margin={{ top: 60, right: 24, bottom: 48, left: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={grid} />
          <XAxis
            dataKey="year"
            type="number"
            domain={[0, maxYear]}
            label={{
              value: 'Years from Start',
              position: 'insideBottom',
              offset: -8,
              fontSize: 12,
              fill: tick,
            }}
            tick={{ fontSize: 11, fill: tick }}
          />
          <YAxis
            tickFormatter={formatMillionsTick}
            tick={{ fontSize: 11, fill: tick }}
            label={{
              value: isReal ? 'Real balance (today’s $)' : 'Balance ($)',
              angle: -90,
              position: 'insideLeft',
              offset: 0,
              fontSize: 12,
              fill: tick,
            }}
          />
          <Tooltip content={<CustomTooltip palette={palette} />} />

          <Area
            stackId="bands"
            type="monotone"
            dataKey="base"
            stroke="none"
            fill="transparent"
            fillOpacity={0}
            activeDot={false}
            legendType="none"
          />
          <Area
            stackId="bands"
            type="monotone"
            dataKey="lower_band"
            stroke="none"
            fill={bandOuter}
            fillOpacity={theme === 'dark' ? 0.25 : 0.3}
            activeDot={false}
            name="P5–P25 / P75–P95"
          />
          <Area
            stackId="bands"
            type="monotone"
            dataKey="inner_band"
            stroke="none"
            fill={bandInner}
            fillOpacity={theme === 'dark' ? 0.3 : 0.35}
            activeDot={false}
            name="P25–P75"
          />
          <Area
            stackId="bands"
            type="monotone"
            dataKey="upper_band"
            stroke="none"
            fill={bandOuter}
            fillOpacity={theme === 'dark' ? 0.25 : 0.3}
            activeDot={false}
            legendType="none"
          />

          {sampleKeys.map((key) => (
            <Line
              key={key}
              type="monotone"
              dataKey={key}
              stroke={sample}
              strokeWidth={0.7}
              dot={false}
              activeDot={false}
              legendType="none"
              opacity={0.45}
            />
          ))}

          <Line
            type="monotone"
            dataKey="median"
            stroke={median}
            strokeWidth={2.5}
            dot={false}
            name="Median (P50)"
          />

          {markers.map((m, i) => (
            <ReferenceLine
              key={`ref-${m.marker}-${m.year}`}
              x={m.year}
              stroke={m.stroke}
              strokeDasharray={m.isRetirement ? '6 3' : '4 2'}
              strokeWidth={1.5}
              ifOverflow="extendDomain"
              label={
                <RefMarkerLabel
                  marker={m.marker}
                  fill={m.stroke}
                  lane={i % 3}
                />
              }
            />
          ))}

          <Legend
            wrapperStyle={{ fontSize: 11, paddingTop: 20, paddingBottom: 4, color: tick }}
            layout="horizontal"
            align="center"
            verticalAlign="bottom"
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
