// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The model library's search field and its state, source and task filters, as chips with counts.
import React, { useMemo } from 'react';
import type { CatalogEntry } from '../../api/types';
import { Field, FilterChips, Icon, type FilterChip } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { sourceLabel, taskLabel } from './labels';
import { stateLabel } from './state-label';
import { filterCounts, isListedTask, type InventoryFilter } from './policy';

const LIFECYCLE_FILTERS = ['ready', 'loading', 'draining', 'unloading', 'failed', 'unloaded'] as const;

export type LibraryToolbarProps = {
  locale: Locale;
  catalog: readonly CatalogEntry[];
  filter: InventoryFilter;
  onChange: (patch: Partial<InventoryFilter>) => void;
};

export function LibraryToolbar({ locale, catalog, filter, onChange }: LibraryToolbarProps): React.JSX.Element {
  const present = useMemo(
    () => ({
      status: LIFECYCLE_FILTERS.filter((value) => catalog.some((entry) => entry.lifecycle.state === value)),
      source: [...new Set(catalog.map((entry) => entry.identity.source))].sort(),
      task: [...new Set(catalog.flatMap((entry) => entry.capabilities.map((cap) => cap.task)))].filter(isListedTask).sort(),
    }),
    [catalog],
  );
  // One value that every model has filters nothing, so its chip is left out (a model may have no task at all); a chosen one stays, so it can be cleared.
  const chips = <Value extends string>(dimension: 'status' | 'source' | 'task', all: readonly Value[], label: (value: Value) => string): FilterChip[] => {
    const chosen = filter[dimension] as Value | '';
    const values = all.length > 1 || (dimension === 'task' && catalog.some((entry) => !entry.capabilities.some((cap) => cap.task === all[0]))) ? [...all] : [];
    if (chosen && !values.includes(chosen)) values.push(chosen);
    const counts = filterCounts(catalog, filter, dimension);
    return values.map((value) => ({ value, label: label(value), count: (counts.get(value) ?? 0).toLocaleString(locale) }));
  };
  return (
    <div className="models-toolbar">
      <div className="ds-search">
        <Field icon={<Icon name="search" />} isLabelHidden label={t(locale, 'models.library.search')} placeholder={t(locale, 'models.library.search')} value={filter.query} onChange={(query) => onChange({ query })} testId="models-search" />
      </div>
      <FilterChips label={t(locale, 'models.library.status')} chips={chips('status', present.status, (value) => stateLabel(locale, value))} value={filter.status} onChange={(status) => onChange({ status })} testId="models-filter-status" />
      <FilterChips label={t(locale, 'models.library.source')} chips={chips('source', present.source, (value) => sourceLabel(locale, value))} value={filter.source} onChange={(source) => onChange({ source })} testId="models-filter-source" />
      <FilterChips label={t(locale, 'models.library.task')} chips={chips('task', present.task, (value) => taskLabel(locale, value))} value={filter.task} onChange={(task) => onChange({ task })} testId="models-filter-task" />
    </div>
  );
}
