// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import type { MeasuredValue, Operation, WebUiSnapshot } from '../../api/types';
import { cached, formatBytes, localeTag } from '../../design-system/format';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { runtimeObservation } from '../../state/runtime';

// Server units with a catalog template, as [plural "one", every other count]. `bytes`
// goes through formatBytes; any other unit is shown raw after the localized number,
// the only place a raw unit remains.
type UnitKeys = readonly [one: StringKey, other: StringKey];
const UNIT_KEYS: ReadonlyMap<string, UnitKeys> = new Map<string, UnitKeys>([
  ['requests', ['activity.unit.request_one', 'activity.unit.requests']],
  ['tokens', ['activity.unit.token_one', 'activity.unit.tokens']],
  ['ms', ['activity.unit.ms', 'activity.unit.ms']],
  ['us', ['activity.unit.us', 'activity.unit.us']],
  ['percent', ['activity.unit.percent', 'activity.unit.percent']],
  ['entries', ['activity.unit.entry_one', 'activity.unit.entries']],
  ['tokens/s', ['activity.unit.tokens_per_second', 'activity.unit.tokens_per_second']],
]);

// Formatters are cached per locale: every 2 s runtime poll formats every tile and row.
const numberFormats = new Map<Locale, Intl.NumberFormat>();
const pluralRules = new Map<Locale, Intl.PluralRules>();
const timeFormats = new Map<Locale, Intl.DateTimeFormat>();
const dateTimeFormats = new Map<Locale, Intl.DateTimeFormat>();

// Counts show at most two fraction digits; the plural form is chosen from that same rounding.
const COUNT_OPTIONS = { maximumFractionDigits: 2 } as const;

export function formatCount(value: number, locale: Locale): string {
  if (!Number.isFinite(value)) return t(locale, 'format.unknown');
  return cached(numberFormats, locale, () => new Intl.NumberFormat(localeTag(locale), COUNT_OPTIONS)).format(value);
}

/**
 * Picks the catalog key for a count: English "1 request", "2 requests"; Korean has one form.
 * The form follows the number as formatCount shows it, rounded the same way: 1.004 reads "1 request".
 */
export function pluralKey(value: number, [one, other]: UnitKeys, locale: Locale): StringKey {
  return cached(pluralRules, locale, () => new Intl.PluralRules(localeTag(locale), COUNT_OPTIONS)).select(value) === 'one' ? one : other;
}

const roundedFormats = new Map<Locale, Intl.NumberFormat>();

/**
 * A figure outside the details disclosure: compact and rounded to one fraction digit
 * ("1.2M", "98.8K"; Korean "123.5만"). Below a thousand it reads as the count itself.
 */
export function formatRounded(value: number, locale: Locale): string {
  if (!Number.isFinite(value)) return t(locale, 'format.unknown');
  return cached(roundedFormats, locale, () => new Intl.NumberFormat(localeTag(locale), { notation: 'compact', maximumFractionDigits: 1 })).format(value);
}

/**
 * A measurement with its unit. `rounded` is the stat-card form (formatRounded); the default is
 * the exact value the details disclosure lists. Tokens per second is never rounded this way.
 */
export function metricValue(metric: MeasuredValue, locale: Locale, rounded = false): string {
  if (metric.value === null || !Number.isFinite(metric.value)) return t(locale, 'format.unknown');
  if (metric.unit === 'bytes') return formatBytes(metric.value, locale);
  const value = rounded ? formatRounded(metric.value, locale) : formatCount(metric.value, locale);
  const keys = UNIT_KEYS.get(metric.unit);
  return keys === undefined ? `${value} ${metric.unit}` : t(locale, pluralKey(metric.value, keys, locale), { value });
}

export function tokenCount(value: number | null, locale: Locale): string {
  return value === null ? t(locale, 'format.unknown') : t(locale, pluralKey(value, ['activity.unit.token_one', 'activity.unit.tokens'], locale), { value: formatCount(value, locale) });
}

// The server reports RFC 3339 with nanoseconds; not every engine's Date parser accepts more than
// millisecond precision, so the extra fraction digits are dropped before parsing.
const SUB_MILLISECOND_DIGITS = /(T\d{2}:\d{2}:\d{2}\.\d{3})\d+/;

function toDate(at: string | number | null): Date | null {
  if (at === null) return null;
  const date = new Date(typeof at === 'string' ? at.replace(SUB_MILLISECOND_DIGITS, '$1') : at);
  return Number.isFinite(date.getTime()) ? date : null;
}

/** Whether `at` is a time `clockTime` can show, rather than its "no observation time" fallback. */
export function hasClockTime(at: string | number | null): boolean {
  return toDate(at) !== null;
}

/** Wall-clock time of an observation, or the localized "no observation time". */
export function clockTime(at: string | number | null, locale: Locale): string {
  const date = toDate(at);
  return date === null ? t(locale, 'activity.unknown_time') : cached(timeFormats, locale, () => new Intl.DateTimeFormat(localeTag(locale), { timeStyle: 'medium' })).format(date);
}

export function dateTime(at: string | number | null, locale: Locale): string {
  const date = toDate(at);
  return date === null ? t(locale, 'activity.unknown_time') : cached(dateTimeFormats, locale, () => new Intl.DateTimeFormat(localeTag(locale), { dateStyle: 'medium', timeStyle: 'medium' })).format(date);
}

export function operationProgress(operation: Operation): number | undefined {
  const progress = operation.progress;
  return !progress.indeterminate && progress.total_bytes !== null && progress.total_bytes > 0
    ? Math.min(100, 100 * progress.completed_bytes / progress.total_bytes) : undefined;
}

// Export an allowlist, never a redacted copy of the server snapshot: even debug
// slots, operation error messages, target repo names and paths are excluded.
export function diagnostics(snapshot: WebUiSnapshot): string {
  // The observed model's runtime: the one the page and the status bar show.
  const observation = runtimeObservation(snapshot);
  const runtime = observation.runtime;
  return JSON.stringify({
    format: 'mlxcel-webui-diagnostics-v1',
    connection: snapshot.connection,
    last_successful_at: snapshot.lastSuccessfulAt,
    operation_counts: Object.fromEntries(['queued', 'running', 'cancelling', 'succeeded', 'failed', 'cancelled'].map((state) => [state, [...snapshot.operations.values()].filter((op) => op.state === state).length])),
    catalog_count: snapshot.catalog.length,
    runtime_present: runtime !== undefined,
    history_samples: observation.history.length,
    // Export only numeric value and availability, not server-provided strings.
    measurements: runtime === undefined ? [] : Object.values(runtime.measurements).map((metric) => ({ value: metric.value, available: metric.value !== null })),
  }, null, 2);
}

export function downloadDiagnostics(snapshot: WebUiSnapshot): void {
  const url = URL.createObjectURL(new Blob([diagnostics(snapshot)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'mlxcel-diagnostics.json';
  link.click();
  URL.revokeObjectURL(url);
}
