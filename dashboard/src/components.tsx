import type { ComponentChildren } from 'preact';
import { useId, useState } from 'preact/hooks';
import type { Remote } from './hooks';
import type { AnalysisResult, Chart, Metric, Table } from './types';

export function Page({ title, intro, children }: { title: string; intro?: string; children: ComponentChildren }) {
  return (
    <article>
      <h1 id="page-title" tabIndex={-1}>{title}</h1>
      {intro && <p class="intro">{intro}</p>}
      {children}
    </article>
  );
}

export function DataTable({ table, limit = 12 }: { table: Table; limit?: number }) {
  const id = useId();
  const [all, setAll] = useState(false);
  const rows = all ? table.rows : table.rows.slice(0, limit);
  return (
    <div class="table-block">
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrollable table must be reachable by keyboard */}
      <div class="scroll" role="region" aria-labelledby={`${id}-caption`} tabIndex={0}>
        <table>
          <caption id={`${id}-caption`}>{table.caption}</caption>
          <thead>
            <tr>{table.columns.map((c, i) => <th key={c} scope="col" class={table.numericColumns[i] ? 'num' : undefined}>{c}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r}>
                {row.map((cell, i) => (i === 0
                  ? <th key={i} scope="row">{cell ?? ''}</th>
                  : <td key={i} class={table.numericColumns[i] ? 'num' : undefined}>{cell ?? ''}</td>))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.rows.length > limit && (
        <button type="button" class="secondary" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? `Show first ${limit} rows` : `Show all ${table.rows.length} rows`}
        </button>
      )}
    </div>
  );
}

export function MetricList({ metrics }: { metrics: Metric[] }) {
  return (
    <dl class="metrics">
      {metrics.map((m) => <div key={m.label}><dt>{m.label}</dt><dd>{m.value}</dd></div>)}
    </dl>
  );
}

export function ChartFigure({ chart }: { chart: Chart }) {
  const id = useId();
  return (
    <figure>
      <img src={`data:image/png;base64,${chart.pngBase64}`} alt={chart.title} aria-describedby={`${id}-description`}
        loading="lazy" decoding="async" />
      <figcaption><strong>{chart.title}.</strong> <span id={`${id}-description`}>{chart.alt}</span></figcaption>
    </figure>
  );
}

export function ResultView({ result }: { result: AnalysisResult }) {
  const id = useId();
  return (
    <section aria-labelledby={id}>
      <h2 id={id}>{result.title}</h2>
      {result.elapsedSeconds !== null && <p class="muted">Computed in {result.elapsedSeconds} seconds.</p>}
      {result.metrics.length > 0 && <MetricList metrics={result.metrics} />}
      {result.charts.map((c) => <ChartFigure key={c.name} chart={c} />)}
      {result.tables.map((t) => <DataTable key={t.name} table={t} />)}
      {result.notes.length > 0 && (
        <>
          <h3>Notes</h3>
          <ul>{result.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </>
      )}
    </section>
  );
}

export function AsyncView<T>({ remote, recompute = false, children }: {
  remote: Remote<T>; recompute?: boolean; children: (data: T) => ComponentChildren;
}) {
  return (
    <div aria-busy={remote.loading}>
      {recompute && (
        <div class="toolbar">
          <button type="button" class="secondary" disabled={remote.loading} onClick={() => remote.reload(true)}>Recompute from the data</button>
        </div>
      )}
      <p role="status" class="status">
        {remote.loading ? (remote.data === undefined ? 'Loading. The first run can take up to 30 seconds.' : 'Updating.') : ''}
      </p>
      {remote.error && (
        <div role="alert" class="error">
          <p>{remote.error}</p>
          <button type="button" onClick={() => remote.reload()}>Try again</button>
        </div>
      )}
      {remote.data !== undefined && children(remote.data)}
    </div>
  );
}

export function Busy({ loading, error, label }: { loading: boolean; error?: string; label: string }) {
  return (
    <>
      <p role="status" class="status">{loading ? label : ''}</p>
      {error && <div role="alert" class="error"><p>{error}</p></div>}
    </>
  );
}
