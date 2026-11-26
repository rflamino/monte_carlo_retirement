const STORAGE_KEY = 'mc-retirement-theme'

export function getInitialTheme() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (stored === 'light' || stored === 'dark') return stored
  } catch {
    /* ignore */
  }
  if (typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    return 'dark'
  }
  return 'light'
}

export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme
  document.documentElement.style.colorScheme = theme
  try {
    localStorage.setItem(STORAGE_KEY, theme)
  } catch {
    /* ignore */
  }
}

/** Deterministic chart palettes so theme switches never read stale CSS vars. */
export const CHART_PALETTES = {
  light: {
    grid: '#e2e8f0',
    tick: '#64748b',
    median: '#2563eb',
    bandOuter: '#fca5a5',
    bandInner: '#93c5fd',
    sample: '#9ca3af',
    bar: '#60a5fa',
    ref: '#0f172a',
    p95: '#dc2626',
    p75: '#2563eb',
    p50: '#1d4ed8',
  },
  dark: {
    grid: '#334155',
    tick: '#94a3b8',
    median: '#60a5fa',
    bandOuter: '#f87171',
    bandInner: '#3b82f6',
    sample: '#64748b',
    bar: '#60a5fa',
    ref: '#e2e8f0',
    p95: '#f87171',
    p75: '#93c5fd',
    p50: '#60a5fa',
  },
}

export function getChartPalette(theme) {
  return theme === 'dark' ? CHART_PALETTES.dark : CHART_PALETTES.light
}

/** Read a CSS custom property from :root (resolved for current theme). */
export function cssVar(name, fallback = '') {
  if (typeof window === 'undefined') return fallback
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
  return value || fallback
}
