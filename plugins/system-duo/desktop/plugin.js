// Unified Hermes Desktop plugin for System Duo (@hermes/plugin-sdk).
// Loaded directly as plain ESM with zero build step when system-duo is enabled.
import { host, useValue } from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const TONE = {
  deny: '#DC2626',
  block: '#DC2626',
  removed: '#DC2626',
  ask: '#D97706',
  approve: '#D97706',
  continue: '#D97706',
  masked: '#30A2FF',
  allow: '#16A34A',
  stop: '#16A34A',
}

function DecisionRow({ item }) {
  const verdict = String(item.verdict || item.ev || 'ok')
  const color = TONE[verdict] || '#30A2FF'
  const latency = typeof item.ms === 'number'
    ? (item.ms < 1000 ? `${Math.round(item.ms)} ms` : `${(item.ms / 1000).toFixed(1)} s`)
    : (typeof item.seconds === 'number' ? `${item.seconds} s` : '')

  return jsxs('div', {
    className: 'rounded-md border border-(--ui-border-subtle) p-2 text-xs flex flex-col gap-1',
    children: [
      jsxs('div', {
        className: 'flex items-center justify-between gap-2',
        children: [
          jsxs('div', {
            className: 'flex items-center gap-1.5 font-medium',
            children: [
              jsx('span', { style: { color: '#30A2FF' }, children: 'System One' }),
              jsx('span', { className: 'uppercase text-[10px] opacity-75', children: item.reflex || item.ev || 'event' }),
              jsx('span', {
                className: 'px-1.5 py-0.5 rounded text-[10px] font-semibold',
                style: { backgroundColor: `${color}22`, color },
                children: verdict,
              }),
            ],
          }),
          jsx('span', { className: 'text-[10px] opacity-60', children: latency }),
        ],
      }),
      item.tool && jsx('div', { className: 'opacity-80 truncate', children: `${item.tool}${item.call ? `: ${item.call}` : ''}` }),
      item.why && jsx('div', { className: 'opacity-70', children: item.why }),
      item.error && jsx('div', { style: { color: '#DC2626' }, children: item.error }),
    ],
  })
}

function SystemDuoPane() {
  const activeSession = useValue(host.state.activeSessionId)
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(false)

  const refresh = async () => {
    setLoading(true)
    try {
      const res = await host.request('plugin.system-duo.trace.recent', {
        session_id: activeSession || undefined,
        limit: 30,
      })
      if (Array.isArray(res?.entries)) setItems(res.entries.slice().reverse())
    } catch {
      // Gateway may not have plugin-rpc-v1 or plugin disabled
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
    const off = host.onGatewayEvent?.('plugin.system-duo.decision', (payload) => {
      if (!payload) return
      setItems((prev) => [payload, ...prev].slice(0, 50))
    })
    return () => { if (typeof off === 'function') off() }
  }, [activeSession])

  return jsxs('div', {
    className: 'flex h-full flex-col gap-2 p-3 text-sm',
    children: [
      jsxs('div', {
        className: 'flex items-center justify-between',
        children: [
          jsx('div', { className: 'font-semibold', style: { color: '#30A2FF' }, children: 'System Duo · Decisions' }),
          jsx('button', {
            type: 'button',
            onClick: refresh,
            className: 'text-xs px-2 py-0.5 rounded border border-(--ui-border-subtle)',
            children: loading ? 'Loading…' : 'Refresh',
          }),
        ],
      }),
      items.length === 0
        ? jsx('div', { className: 'text-xs opacity-60', children: 'No System One decisions recorded yet.' })
        : jsx('div', {
            className: 'flex flex-col gap-1.5 overflow-y-auto',
            children: items.map((entry, idx) => jsx(DecisionRow, { item: entry }, `${entry.t || idx}-${idx}`)),
          }),
    ],
  })
}

export default {
  id: 'system-duo',
  name: 'System Duo',
  register(ctx) {
    ctx.register({
      id: 'pane',
      type: 'pane',
      title: 'System Duo',
      component: SystemDuoPane,
    })
  },
}
