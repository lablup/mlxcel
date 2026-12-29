// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useId, useMemo, useState } from 'react';
import type { ErrorCode, Operation, OperationKind, OperationState } from '../../api/types';
import { Button, DataTable, EmptyState, IconButton, ProgressBar, SmoothHeight, StatusBadge, Timestamp, Tooltip, type DataTableColumn, type LifecycleState } from '../../design-system/primitives';
import { formatBytes } from '../../design-system/format';
import { useWebUiActions } from '../../state';
import { isTerminal } from '../../state/observation';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { Disclosure } from './disclosure';
import { dateTime, operationProgress } from './format';

const KIND_KEYS: Record<OperationKind, StringKey> = {
  catalog_refresh: 'activity.kind.catalog_refresh',
  model_load: 'activity.kind.model_load',
  model_unload: 'activity.kind.model_unload',
  download: 'activity.kind.download',
  model_removal: 'activity.kind.model_removal',
  settings_patch: 'activity.kind.settings_patch',
};
const STATE_KEYS: Record<OperationState, StringKey> = {
  queued: 'activity.state.queued',
  running: 'activity.state.running',
  cancelling: 'activity.state.cancelling',
  succeeded: 'activity.state.succeeded',
  failed: 'activity.state.failed',
  cancelled: 'activity.state.cancelled',
};
const ERROR_KEYS: Record<ErrorCode, StringKey> = {
  invalid_request: 'activity.error.invalid_request',
  unauthorized: 'activity.error.unauthorized',
  forbidden: 'activity.error.forbidden',
  not_found: 'activity.error.not_found',
  stale_revision: 'activity.error.stale_revision',
  conflict: 'activity.error.conflict',
  unsupported: 'activity.error.unsupported',
  rate_limited: 'activity.error.rate_limited',
  unavailable: 'activity.error.unavailable',
  payload_too_large: 'activity.error.payload_too_large',
  server_restarted: 'activity.error.server_restarted',
  event_gap: 'activity.error.event_gap',
  partial_success: 'activity.error.partial_success',
};

export const operationKindLabel = (kind: OperationKind, locale: Locale): string => t(locale, KIND_KEYS[kind]);
export const operationStateLabel = (state: OperationState, locale: Locale): string => t(locale, STATE_KEYS[state]);

// A failed operation reads as a localized reason, never the enum word. The runtime value
// can be a code newer than this build, so an unmapped one gets the generic reason; the
// raw code stays in Operation details and the server's message is never rendered.
function errorLabel(error: Operation['error'], locale: Locale): string {
  if (error === null) return t(locale, 'activity.failure_no_code');
  return t(locale, Object.hasOwn(ERROR_KEYS, error.code) ? ERROR_KEYS[error.code] : 'activity.error.other');
}

function badgeState(operation: Operation): LifecycleState {
  if (operation.state === 'failed') return 'failed';
  if (isTerminal(operation)) return 'unloaded';
  return operation.state === 'cancelling' ? 'draining' : 'loading';
}

// What the operation acts on, in user terms: a model's display name or a download's
// repository. Catalog and settings operations add nothing the kind label does not say,
// and an opaque model id never becomes the label.
function targetLabel(operation: Operation, names: ReadonlyMap<string, string>, locale: Locale): string | null {
  const target = operation.target;
  if (target.target_kind === 'model') return names.get(target.model_id) ?? t(locale, 'activity.target.unknown_model');
  if (target.target_kind === 'download') return target.repo_id;
  return null;
}

type OperationsProps = { operations: ReadonlyMap<string, Operation>; names: ReadonlyMap<string, string>; locale: Locale; stale: boolean; now: number };
type OperationRow = { operation: Operation; target: string | null };

// Server time against client time: an event is never later than the instant the list renders
// against, so a browser clock behind the server reads "just now" instead of a future time.
const renderedAt = (operation: Operation, now: number): number => { const at = Date.parse(operation.updated_at); return Number.isFinite(at) ? Math.max(now, at) : now; };

function operationColumns(locale: Locale, stale: boolean, now: number): DataTableColumn<OperationRow>[] {
  return [
    { id: 'operation', header: t(locale, 'activity.col.operation'), className: 'activity-operation-col-operation', render: ({ operation, target }) => <OperationCell operation={operation} target={target} locale={locale} /> },
    { id: 'state', header: t(locale, 'activity.col.state'), className: 'activity-operation-col-state', render: ({ operation }) => <StateCell operation={operation} locale={locale} stale={stale} /> },
    { id: 'updated', header: t(locale, 'activity.col.updated'), className: 'activity-operation-col-updated', render: ({ operation }) => <Timestamp value={operation.updated_at} locale={locale} now={renderedAt(operation, now)} /> },
  ];
}

export function Operations({ operations, names, locale, stale, now }: OperationsProps): React.JSX.Element {
  const headingId = useId();
  // Every 2 s poll re-renders with a new `now`; sort and count only when the operations or locale change.
  const { rows, counts } = useMemo(() => {
    const sorted = [...operations.values()].sort((a, b) => Number(isTerminal(a)) - Number(isTerminal(b)) || b.updated_at.localeCompare(a.updated_at));
    return {
      rows: sorted.map((operation) => ({ operation, target: targetLabel(operation, names, locale) })),
      counts: t(locale, 'activity.operations.counts', { active: String(sorted.filter((operation) => !isTerminal(operation)).length), failed: String(sorted.filter((operation) => operation.state === 'failed').length) }),
    };
  }, [operations, names, locale]);
  const columns = useMemo(() => operationColumns(locale, stale, now), [locale, stale, now]);
  return <section className="activity-operations-section" aria-labelledby={headingId}>
    <div className="activity-section-head">
      <h2 id={headingId}>{t(locale, 'activity.operations')}</h2>
      <p className="activity-counts" role="status" aria-live="polite">{counts}</p>
      {rows.length > 0 ? <Tooltip content={t(locale, 'activity.session')}><IconButton icon="help" className="ds-help" label={t(locale, 'activity.session_help')} /></Tooltip> : null}
    </div>
    <SmoothHeight animate={rows.some(({ operation }) => !isTerminal(operation))}>{rows.length === 0
      ? <EmptyState title={t(locale, 'activity.operations.empty.title')} body={t(locale, 'activity.session')} />
      : <div className="activity-operations"><DataTable columns={columns} rows={rows} getRowKey={({ operation }) => operation.operation_id} rowClassName={() => 'activity-operation'} ariaLabel={t(locale, 'activity.operations')} testId="activity-operations-table" overflowRegionLabel={t(locale, 'activity.operations')} /></div>}
    </SmoothHeight>
  </section>;
}

// What ran and on what, its download progress, and its identifiers behind a disclosure.
function OperationCell({ operation, target, locale }: { operation: Operation; target: string | null; locale: Locale }): React.JSX.Element {
  const progress = operation.progress;
  const modelId = operation.target.target_kind === 'download' ? null : operation.target.model_id ?? null;
  return <div className="activity-operation__cell">
    <span className="activity-operation__kind">{operationKindLabel(operation.kind, locale)}</span>
    {target === null ? null : <span className="activity-operation__target">{target}</span>}
    {!isTerminal(operation) && operation.kind === 'download' ? <ProgressBar label={t(locale, 'activity.bytes')} value={operationProgress(operation)} detail={progress.total_bytes === null ? t(locale, 'activity.progress.indeterminate', { bytes: formatBytes(progress.completed_bytes, locale) }) : t(locale, 'activity.download_progress', { completed: formatBytes(progress.completed_bytes, locale), total: formatBytes(progress.total_bytes, locale) })} /> : null}
    {/* Identifiers are diagnostics, not copy: they appear only inside this disclosure. */}
    <Disclosure className="activity-disclosure activity-operation__details" summary={t(locale, 'activity.details')}>{() => <ul className="activity-raw-list">
      <li><code>{t(locale, 'activity.details.operation_id', { id: operation.operation_id })}</code></li>
      {modelId === null ? null : <li><code>{t(locale, 'activity.details.model_id', { id: modelId })}</code></li>}
      {operation.error === null ? null : <li><code>{t(locale, 'activity.details.error_code', { code: operation.error.code })}</code></li>}
      <li>{t(locale, 'activity.details.updated', { time: dateTime(operation.updated_at, locale) })}</li>
    </ul>}</Disclosure>
  </div>;
}

// The state badge, then what the reader can do or needs to know about it: cancel, the
// cancellation in flight, or the localized reason it failed.
function StateCell({ operation, locale, stale }: { operation: Operation; locale: Locale; stale: boolean }): React.JSX.Element {
  const actions = useWebUiActions();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const terminal = isTerminal(operation);
  const cancel = async (): Promise<void> => {
    setBusy(true); setFailed(false);
    try { await actions.cancelOperation(operation.operation_id); } catch { setFailed(true); } finally { setBusy(false); }
  };
  return <div className="activity-operation__cell">
    <StatusBadge state={badgeState(operation)}>{operationStateLabel(operation.state, locale)}</StatusBadge>
    {operation.state === 'failed' ? <><p className="activity-operation__reason">{errorLabel(operation.error, locale)}</p><p className="activity-note">{t(locale, 'activity.failure')}</p></> : null}
    {operation.state === 'cancelling' ? <span className="activity-muted" role="status">{t(locale, 'activity.cancelling')}</span> : null}
    {!terminal && operation.state !== 'cancelling' ? operation.cancellable ? <Button disabled={stale} busy={busy} onClick={() => { void cancel(); }}>{t(locale, 'activity.cancel')}</Button> : <span className="activity-muted">{t(locale, 'activity.cancel_unsupported')}</span> : null}
    {failed ? <p className="activity-operation__reason" role="alert">{t(locale, 'activity.cancel_failed')}</p> : null}
  </div>;
}
