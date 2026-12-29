// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useId } from 'react';
import type { MeasuredValue } from '../../api/types';
import { Badge, EmptyState, ErrorBanner, NoticeBanner, StatCard, StatCardRow } from '../../design-system/primitives';
import { formatTokensPerSecond, splitUnit } from '../../design-system/format';
import { BLOCKER_KEYS } from '../../provider-surfaces';
import type { RuntimeObservation } from '../../state/runtime';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { Disclosure } from './disclosure';
import { clockTime, metricValue } from './format';
import { HistoryTable, Sparkline, type HistoryPoint } from './history';
import { metricReasonKey, SLOT_REASON_KEYS } from './reasons';
import { SlotTable } from './slots';
import { activityStrings, type ActivityMetricKey } from './strings';

const metricKeys = new Set<string>(activityStrings.map((entry) => entry.key).filter((key) => key.startsWith('activity.metric.')));
const isMetricKey = (key: string): key is ActivityMetricKey => metricKeys.has(key);
const metricLabel = (name: string, locale: Locale): string => { const key = `activity.metric.${name}`; return isMetricKey(key) ? t(locale, key) : name.replaceAll('_', ' '); };
const measured = (metric: MeasuredValue | undefined): metric is MeasuredValue => metric !== undefined && metric.value !== null && Number.isFinite(metric.value);

// The counters always shown after the rate, in this order, whether or not the server reported each.
const PRIMARY = ['active_requests', 'completed_requests_total', 'completion_tokens_total', 'queued_requests'] as const;
const SCOPE_KEYS = { model: 'activity.scope.model', slot: 'activity.scope.slot', pool: 'activity.scope.pool', server: 'activity.scope.server', unknown: 'activity.scope.unknown' } as const;
// `metric.scope` is a closed union today (schema validation enforces it), but this reads
// server JSON: a future scope the schema has not caught up to must still fall back to the
// localized "unknown" label instead of printing an undefined lookup as raw text.
const scopeKey = (scope: string): StringKey => (SCOPE_KEYS as Record<string, StringKey>)[scope] ?? SCOPE_KEYS.unknown;

type RuntimeViewProps = { observation: RuntimeObservation; points: readonly HistoryPoint[]; historyEnd: number | null; locale: Locale; stale: boolean; runtimeStale: boolean };

/**
 * The tokens-per-second card: the same figure, from the same samples, as the status bar
 * (state/runtime.ts), and the only raw number on the page outside a details disclosure.
 */
function RateCard({ observation, locale }: { observation: RuntimeObservation; locale: Locale }): React.JSX.Element {
  const rate = observation.tokensPerSecond;
  const hint = rate === null ? t(locale, 'activity.rate_pending') : t(locale, observation.busy ? 'activity.rate_busy' : 'activity.rate_last');
  const figure = rate !== null ? splitUnit(formatTokensPerSecond(rate, locale)) : { value: t(locale, 'format.not_measured') };
  return <StatCard className="activity-metric activity-metric--rate" label={t(locale, 'status.throughput.label')} {...figure} hint={hint} testId="activity-rate" />;
}

export function RuntimeView({ observation, points, historyEnd, locale, stale, runtimeStale }: RuntimeViewProps): React.JSX.Element {
  const headingId = useId();
  const runtime = observation.runtime;
  if (runtime === undefined && stale) return <EmptyState title={t(locale, 'activity.runtime')} body={t(locale, 'activity.unavailable')} />;
  const heading = <h2 id={headingId} className="sr-only">{t(locale, 'activity.runtime')}</h2>;
  const figures = t(locale, 'activity.figures');
  // Live connection, no sample yet for this model: one localized status for the waiting
  // cards, whose skeletons are decorative. A model chosen again keeps its last runtime, which
  // is not a sample of this observation: wait for one rather than show old cards under a
  // "stopped refreshing" banner.
  if (runtime === undefined || (historyEnd === null && !stale)) {
    return <section className="activity-runtime" aria-labelledby={headingId} aria-busy="true">{heading}
      <p className="activity-note" role="status">{t(locale, 'activity.waiting')}</p>
      <StatCardRow label={figures} testId="runtime-summary">
        <StatCard className="activity-metric activity-metric--rate" label={t(locale, 'status.throughput.label')} value="" hint=" " loading />
        {PRIMARY.map((name) => <StatCard className="activity-metric" key={name} label={metricLabel(name, locale)} value="" hint=" " loading />)}
      </StatCardRow>
    </section>;
  }
  const entries = Object.entries(runtime.measurements);
  const unavailable = entries.filter(([, metric]) => !measured(metric)).length;
  // An endpoint that is off or a model that is not running is said once, in the status bar's words
  // and with its precedence. It takes the rate's place even when older samples would give a rate
  // (a model stopped after a measurement, slots off with metrics on), so the page and the bar agree.
  const blocked = observation.blockers.length > 0 ? observation.blockers.map((blocker) => t(locale, BLOCKER_KEYS[blocker])) : !observation.running ? [t(locale, 'activity.reason.not_loaded')] : [];
  // With metrics off the notice may leave out why there are no slots (no registry, or a model that is not running), and then the slot section still says it.
  const slotsExplained = observation.blockers.includes('slots-disabled') || (blocked.length > 0 && observation.blockers.length === 0);
  // Cards that could only repeat one reason give way to that notice.
  const figuresKnown = PRIMARY.some((name) => measured(runtime.measurements[name]));
  const showFigures = blocked.length === 0 || figuresKnown;
  const tiles = PRIMARY.map((name) => {
    const metric = runtime.measurements[name];
    // When each was observed is in "All measurements and sources"; the page says its snapshot time once.
    const hint = measured(metric) ? undefined : t(locale, metricReasonKey(metric));
    const sparkline = name === 'active_requests' && points.length >= 2 && historyEnd !== null ? <Sparkline points={points} end={historyEnd} locale={locale} /> : undefined;
    // Rounded here; the exact value is in "All measurements and sources".
    return <StatCard className="activity-metric" key={name} label={metricLabel(name, locale)} {...(metric === undefined ? { value: t(locale, 'format.unknown') } : splitUnit(metricValue(metric, locale, true)))} hint={hint} sparkline={sparkline} />;
  });
  return <section className="activity-runtime" aria-labelledby={headingId}>{heading}
    {runtimeStale && !stale ? <ErrorBanner tone="warning" title={t(locale, 'activity.stale')} body={t(locale, 'activity.runtime_stale')} /> : null}
    {blocked.length > 0 ? <NoticeBanner tone="info" title={blocked[0]} body={blocked.slice(1).join(' ') || undefined} testId="activity-blocked" /> : null}
    {showFigures ? <StatCardRow label={figures} testId="runtime-summary">{blocked.length > 0 ? null : <RateCard observation={observation} locale={locale} />}{tiles}</StatCardRow> : null}
    <Disclosure className="activity-disclosure activity-measurement-details" summary={<>{t(locale, 'activity.metric_details')}{unavailable > 0 ? <>{' '}<Badge>{t(locale, 'activity.unavailable_badge', { count: String(unavailable) })}</Badge></> : null}</>}>
      {() => <>
        <p>{t(locale, 'activity.memory')}</p>
        <p>{t(locale, 'activity.timing')}</p>
        <ul className="activity-measurements">{entries.map(([name, metric]) => <li key={name}>
          <span className="activity-measurement__name">{metricLabel(name, locale)}</span>
          <span className="activity-measurement__value">{metricValue(metric, locale)}</span>
          <span className="activity-muted">{t(locale, 'activity.scope', { scope: t(locale, scopeKey(metric.scope)) })}</span>
          <span className="activity-muted">{metric.measured_at === null ? t(locale, 'activity.unknown_time') : t(locale, 'activity.observed_at', { time: clockTime(metric.measured_at, locale) })}</span>
          {/* The server's own provenance or availability text, kept verbatim for diagnosis. */}
          {metric.reason === null ? null : <span className="activity-raw">{metric.reason}</span>}
        </li>)}</ul>
        <HistoryTable points={points} locale={locale} />
      </>}
    </Disclosure>
    {!runtime.slots.available && slotsExplained && (runtime.slots.reason === null || SLOT_REASON_KEYS.has(runtime.slots.reason)) ? null : <SlotTable slots={runtime.slots} locale={locale} />}
  </section>;
}
