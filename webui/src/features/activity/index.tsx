// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useMemo } from 'react';
import type { CatalogEntry } from '../../api/types';
import { Button, EmptyState, PageHeader, Select } from '../../design-system/primitives';
import { t, testId, type Locale } from '../../i18n/catalog';
import { useWebUi, useWebUiActions } from '../../state';
import { runtimeObservation } from '../../state/runtime';
import { activePoints } from './history';
import { clockTime, downloadDiagnostics } from './format';
import { Operations } from './operations';
import { RuntimeView } from './runtime';

const LIVE = new Set(['ready', 'streaming', 'polling']);

// Loaded models first so the one being served is the first choice, otherwise catalog
// order (Array.prototype.sort is stable). Labels stay the verbatim display name:
// scripts/activity-performance.mjs selects the option by that exact name. The empty option
// is the automatic choice when a model runs (`automatic` is its display name), otherwise the
// prompt to choose one.
export function modelOptions(catalog: ReadonlyArray<CatalogEntry>, locale: Locale, automatic?: string): { value: string; label: string }[] {
  const ready = (entry: CatalogEntry): number => Number(entry.lifecycle.state === 'ready');
  const empty = automatic === undefined ? t(locale, 'activity.select') : t(locale, 'activity.auto', { name: automatic });
  return [{ value: '', label: empty }, ...[...catalog].sort((a, b) => ready(b) - ready(a)).map((entry) => ({ value: entry.identity.id, label: entry.identity.display_name }))];
}

/**
 * Activity is a dashboard: its header (the route's title, Refresh and Export) is the shell's
 * fixed header, and the body (the model picker, one stat-card row, the slot table and the
 * operations table) scrolls under it in the shell's main landmark. It reads the runtime
 * through the same observation as the status bar (state/runtime.ts), so the two never disagree.
 */
export function ActivityPage({ locale }: { locale: Locale }): React.JSX.Element {
  const snapshot = useWebUi();
  const actions = useWebUiActions();
  const observation = runtimeObservation(snapshot);
  const names = useMemo(() => new Map(snapshot.catalog.map((entry) => [entry.identity.id, entry.identity.display_name])), [snapshot.catalog]);
  const automatic = observation.modelId !== null && !observation.selected ? names.get(observation.modelId) : undefined;
  // The catalog changes rarely; runtime polls every 2 s must not re-sort it or rebuild the name index.
  const options = useMemo(() => modelOptions(snapshot.catalog, locale, automatic), [snapshot.catalog, locale, automatic]);
  const points = useMemo(() => activePoints(observation.history), [observation.history]);
  const stale = !LIVE.has(snapshot.connection);
  const latestRuntimeAt = observation.history.at(-1)?.receivedAt ?? null;
  const runtimeStale = stale || latestRuntimeAt === null || (snapshot.lastUpdatedAt !== null && snapshot.lastUpdatedAt - latestRuntimeAt > 4_000);
  const lastSnapshot = snapshot.lastSuccessfulAt === null ? t(locale, 'activity.pending') : t(locale, 'activity.updated', { time: clockTime(snapshot.lastSuccessfulAt, locale) });
  return <div className="screen-stack activity-page" data-screen-kind="dashboard" data-testid="activity-page">
    <PageHeader
      className="activity-header"
      title={t(locale, 'activity.title')}
      titleTestId={testId('activity.title')}
      description={`${t(locale, 'activity.intro')} ${lastSnapshot}`}
      descriptionTestId={testId('activity.intro')}
      actions={<>
        <Button onClick={() => { void actions.refresh(); }} data-testid={testId('activity.refresh')}>{t(locale, 'activity.refresh')}</Button>
        <Button onClick={() => downloadDiagnostics(snapshot)} data-testid={testId('activity.export')}>{t(locale, 'activity.export')}</Button>
      </>}
      error={stale ? t(locale, 'activity.stale') : null}
      errorTestId={testId('activity.stale')}
      onRetry={() => { void actions.refresh(); }}
      retryLabel={t(locale, 'activity.refresh')}
    />
    {/* The model picker scopes the whole page, so it stays in the content column at every width rather than among the header actions, which fold behind the overflow menu when the bar is narrow. */}
    <div className="activity-model-picker"><Select locale={locale} label={t(locale, 'activity.model')} value={snapshot.selectedModelId ?? ''} onChange={(id) => actions.selectModel(id || null)} options={options} testId={testId('activity.model')} /></div>
    {observation.modelId === null ? <EmptyState title={t(locale, 'activity.select')} body={t(locale, 'activity.select_body')} /> : <RuntimeView observation={observation} points={points} historyEnd={latestRuntimeAt} locale={locale} stale={stale} runtimeStale={runtimeStale} />}
    <Operations operations={snapshot.operations} names={names} locale={locale} stale={stale} now={snapshot.lastUpdatedAt ?? Date.now()} />
  </div>;
}
