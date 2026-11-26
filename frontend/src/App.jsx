import { useState, useCallback, useRef, useLayoutEffect } from 'react'
import ConfigEditor from './components/ConfigEditor'
import SummaryCard from './components/SummaryCard'
import TrajectoryChart from './components/TrajectoryChart'
import WithdrawalRateChart from './components/WithdrawalRateChart'
import SearchCurveChart from './components/SearchCurveChart'
import RuinHistogramChart from './components/RuinHistogramChart'
import HistogramChart from './components/HistogramChart'
import SimulationProgress from './components/SimulationProgress'
import { runSimulationStream } from './api'
import { triggerDownload } from './download'
import { applyTheme, getInitialTheme } from './theme'

function downloadResultsJson(results, config) {
  const { seed: resultSeed, ...body } = results
  const envelope = {
    generated_at: new Date().toISOString(),
    seed: resultSeed ?? config?.seed ?? null,
    config: config ?? null,
    ...body,
  }
  const name = (results.scenario || 'results')
    .replace(/[^\w\-]+/g, '_')
    .replace(/^_|_$/g, '')
  const now = new Date()
  const stamp =
    now.getFullYear().toString() +
    String(now.getMonth() + 1).padStart(2, '0') +
    String(now.getDate()).padStart(2, '0') +
    '_' +
    String(now.getHours()).padStart(2, '0') +
    String(now.getMinutes()).padStart(2, '0') +
    String(now.getSeconds()).padStart(2, '0')
  const blob = new Blob([JSON.stringify(envelope, null, 2) + '\n'], {
    type: 'application/json',
  })
  triggerDownload(blob, `ret_proj_${name || 'results'}_${stamp}_RESULTS.json`)
}

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme)
  const [results, setResults] = useState(null)
  const [runConfig, setRunConfig] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [elapsed, setElapsed] = useState(null)
  const [phase, setPhase] = useState(null)
  const [iterations, setIterations] = useState([])
  const t0 = useRef(0)

  useLayoutEffect(() => {
    applyTheme(theme)
  }, [theme])

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
  }

  const handleSimulate = useCallback(async (config, workingMonthsOverride) => {
    setLoading(true)
    setError(null)
    setResults(null)
    setRunConfig(config)
    setElapsed(null)
    setPhase(null)
    setIterations([])
    t0.current = performance.now()

    try {
      await runSimulationStream(config, workingMonthsOverride, {
        onProgress(event) {
          if (event.type === 'phase') {
            setPhase(event.phase)
          } else if (event.type === 'search_iter') {
            setIterations((prev) => [...prev, event])
          } else if (event.type === 'search_refining') {
            setPhase('search')
          } else if (event.type === 'search_complete') {
            setPhase('final_sim')
          }
        },
        onResult(data) {
          setResults(data)
          setElapsed(((performance.now() - t0.current) / 1000).toFixed(1))
        },
        onError(message) {
          setError(message)
        },
      })
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  const refLines =
    results?.reference_lines?.length
      ? results.reference_lines
      : results?.summary?.required_working_years != null
        ? [{ name: 'Retirement Starts', year: results.summary.required_working_years }]
        : []

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-header-text">
            <h1>MC Retirement</h1>
            <span className="subtitle">Monte Carlo Simulator</span>
          </div>
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
          >
            {theme === 'dark' ? '☀' : '☾'}
          </button>
        </div>
        <ConfigEditor onSimulate={handleSimulate} loading={loading} />
        {error && <div className="error-banner">{error}</div>}
      </aside>

      <main className="content">
        {!results && !loading && (
          <div className="empty-state">
            <div className="empty-icon">&#x1F4CA;</div>
            <h2>No simulation results yet</h2>
            <p>Configure your scenario and click &ldquo;Run Simulation&rdquo; to begin.</p>
          </div>
        )}

        {loading && (
          <SimulationProgress phase={phase} iterations={iterations} />
        )}

        {results && (
          <div className="results">
            <div className="results-header">
              <h2>{results.scenario}</h2>
              {elapsed && <span className="elapsed">Completed in {elapsed}s</span>}
              <button
                type="button"
                className="btn btn-sm results-download"
                onClick={() => downloadResultsJson(results, runConfig)}
                title="Download results as JSON"
              >
                Download results
              </button>
            </div>
            {results.warnings?.length > 0 && (
              <div className="warnings-banner" role="status">
                <strong>Model caveats</strong>
                <ul>
                  {results.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
            <SummaryCard summary={results.summary} />
            {results.search_curve && (
              <SearchCurveChart theme={theme} searchCurve={results.search_curve} />
            )}
            {results.trajectory && (
              <TrajectoryChart
                theme={theme}
                trajectory={results.trajectory}
                trajectoryReal={results.trajectory_real}
                referenceLines={refLines}
              />
            )}
            {results.withdrawal_rate && (
              <WithdrawalRateChart
                theme={theme}
                withdrawalRate={results.withdrawal_rate}
                referenceLines={results.reference_lines || []}
              />
            )}
            {results.ruin_histogram && (
              <RuinHistogramChart theme={theme} ruinHistogram={results.ruin_histogram} />
            )}
            <HistogramChart
              theme={theme}
              finalBalances={results.histogram.final_balances}
              successFlags={results.histogram.success_flags}
              successProbability={results.summary.success_probability}
            />
          </div>
        )}
      </main>
    </div>
  )
}
