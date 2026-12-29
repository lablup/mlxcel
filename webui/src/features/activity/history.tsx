// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useId, useMemo } from 'react';
import { DataTable, Timestamp, useOverflowRegion, type DataTableColumn } from '../../design-system/primitives';
import type { WebUiSnapshot } from '../../api/types';
import { t, type Locale } from '../../i18n/catalog';
import { formatCount, pluralKey } from './format';

type Samples = WebUiSnapshot['runtimeHistory'];
export type HistoryPoint = { readonly time: number; readonly value: number };

const WINDOW_MS = 300_000;
const WIDTH = 120;
const HEIGHT = 32;
const INSET = 3;

// Discrete observations only: missing measurements and polling gaps stay blank, and
// cumulative counters never become rates by a guessed token/time conversion.
export function activePoints(samples: Samples): HistoryPoint[] {
  return samples.flatMap((sample) => {
    const value = sample.runtime.measurements.active_requests?.value;
    return value === null || value === undefined || !Number.isFinite(value) ? [] : [{ time: sample.receivedAt, value }];
  });
}

/**
 * Active requests over the five-minute window as thin bars on a base line, one vertical
 * subpath per sample in one <path>, so a full 150-sample ring costs one DOM node per poll.
 * The base line spans the whole window: the first few samples, and a window of zeros, read as
 * a chart that has just begun rather than as a stray mark beside the figure.
 * The right edge is `end`, the latest runtime sample whether or not it carried a
 * measurement, so a trailing run of missing measurements stays blank instead of sliding
 * older bars to the edge where they would read as current.
 */
export function Sparkline({ points, end, locale }: { points: readonly HistoryPoint[]; end: number; locale: Locale }): React.JSX.Element {
  const max = Math.max(1, ...points.map((point) => point.value));
  const span = WIDTH - 2 * INSET;
  const d = points.map((point) => {
    const x = INSET + Math.max(0, (point.time - end + WINDOW_MS) / WINDOW_MS) * span;
    const y = HEIGHT - INSET - point.value / max * (HEIGHT - 2 * INSET);
    return `M${x.toFixed(1)} ${HEIGHT - INSET}V${y.toFixed(1)}`;
  }).join('');
  return <svg className="activity-sparkline" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" role="img" aria-label={t(locale, 'activity.chart.label')}><path d={d} /><path className="activity-sparkline__base" d={`M${INSET} ${HEIGHT - INSET}H${WIDTH - INSET}`} /></svg>;
}

const historyColumns = (locale: Locale): DataTableColumn<HistoryPoint>[] => [
  { id: 'time', header: t(locale, 'activity.col.time'), render: (point) => <Timestamp value={point.time} locale={locale} form="exact" />, className: 'activity-history-col-time' },
  { id: 'value', header: t(locale, 'activity.metric.active_requests'), render: (point) => t(locale, pluralKey(point.value, ['activity.chart.point_one', 'activity.chart.point'], locale), { value: formatCount(point.value, locale) }), className: 'activity-history-col-value' },
];

/** The text alternative: every sample with its exact time, rendered only inside the open disclosure. */
export function HistoryTable({ points, locale }: { points: readonly HistoryPoint[]; locale: Locale }): React.JSX.Element {
  const headingId = useId();
  const columns = useMemo(() => historyColumns(locale), [locale]);
  const region = useOverflowRegion({ labelledBy: headingId });
  return <>
    <h3 id={headingId}>{t(locale, 'activity.chart.title')}</h3>
    <p>{t(locale, 'activity.history.note')}</p>
    {points.length === 0 ? <p>{t(locale, 'activity.history.empty')}</p> : <div className="activity-history" ref={region}>
      <DataTable columns={columns} rows={[...points]} getRowKey={(point) => String(point.time)} ariaLabel={t(locale, 'activity.chart.title')} testId="activity-history-table" />
    </div>}
  </>;
}
