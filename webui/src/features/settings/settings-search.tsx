// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Settings search: one field above the tabs. While it holds a query, the tabs give way to the
// matching rows across every tab, grouped by tab; choosing one opens its tab (and drill-down
// level) and moves focus to that row's control.
import React, { useId, useRef } from 'react';
import { Button, EmptyState, Icon, IconButton, RowButton } from '../../design-system/primitives';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { LEVEL_TITLE, type IndexEntry } from './settings-index';
import { SETTINGS_SECTIONS, type SettingsSection } from './sections';

export const SECTION_LABEL: Readonly<Record<SettingsSection, StringKey>> = { appearance: 'settings.section.appearance', requests: 'settings.section.requests', model: 'settings.section.model', server: 'settings.section.server' };

/** Up and Down move between results and back to the field; Home and End jump to either end. */
function moveFocus(event: React.KeyboardEvent<HTMLElement>, list: HTMLElement | null, input: HTMLInputElement | null): void {
  if (list === null || event.nativeEvent.isComposing) return;
  const buttons = [...list.querySelectorAll<HTMLButtonElement>('button.settings-result')];
  const index = buttons.indexOf(event.target as HTMLButtonElement);
  const next = event.key === 'ArrowDown' ? index + 1 : event.key === 'ArrowUp' ? index - 1 : event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : null;
  if (next === null || index === -1) return;
  event.preventDefault();
  if (next < 0) input?.focus(); else buttons[Math.min(next, buttons.length - 1)]?.focus();
}

export function SettingsSearch(props: { locale: Locale; query: string; onQuery: (query: string) => void; results: readonly IndexEntry[]; onPick: (entry: IndexEntry) => void; inputRef: React.RefObject<HTMLInputElement | null>; listId: string }): React.JSX.Element {
  const { locale } = props;
  const id = useId();
  const label = t(locale, 'settings.search.label');
  return (
    <div className="settings-search" role="search">
      <Icon name="search" />
      <label className="ds-field settings-search-field" htmlFor={id}>
        <span className="sr-only">{label}</span>
        <input
          id={id}
          ref={props.inputRef}
          type="search"
          value={props.query}
          placeholder={label}
          autoComplete="off"
          spellCheck={false}
          aria-controls={props.results.length > 0 ? props.listId : undefined}
          data-testid="settings-search"
          onChange={(event) => props.onQuery(event.currentTarget.value)}
          onKeyDown={(event) => {
            // A composing IME owns Enter and Escape until the text is committed.
            if (event.nativeEvent.isComposing) return;
            if (event.key === 'Enter' && props.results.length > 0) { event.preventDefault(); props.onPick(props.results[0]); }
            else if (event.key === 'Escape' && props.query !== '') { event.preventDefault(); props.onQuery(''); }
            else if (event.key === 'ArrowDown' && props.results.length > 0) { event.preventDefault(); document.getElementById(props.listId)?.querySelector<HTMLButtonElement>('button.settings-result')?.focus(); }
          }}
        />
      </label>
      {props.query ? <IconButton label={t(locale, 'settings.search.clear')} icon="close" onClick={() => { props.onQuery(''); props.inputRef.current?.focus(); }} className="settings-search-clear" /> : null}
    </div>
  );
}

export function SettingsSearchResults(props: { locale: Locale; results: readonly IndexEntry[]; modelReady: boolean; onPick: (entry: IndexEntry) => void; onClear: () => void; inputRef: React.RefObject<HTMLInputElement | null>; listId: string }): React.JSX.Element {
  const { locale, results } = props;
  const list = useRef<HTMLDivElement>(null);
  if (results.length === 0) {
    return <EmptyState icon="search" title={t(locale, 'settings.search.empty.title')} body={t(locale, 'settings.search.empty.body')} testId="settings-search-empty" action={<Button onClick={props.onClear}>{t(locale, 'settings.search.clear')}</Button>} />;
  }
  return (
    <div className="screen-stack settings-results" id={props.listId} ref={list} data-testid="settings-search-results" onKeyDown={(event) => moveFocus(event, list.current, props.inputRef.current)}>
      <p className="settings-note" role="status" data-testid="settings-search-count">{t(locale, 'settings.search.count', { count: String(results.length) })}</p>
      {SETTINGS_SECTIONS.map((section) => {
        const entries = results.filter((entry) => entry.section === section);
        if (entries.length === 0) return null;
        return (
          <section key={section} className="settings-section" aria-label={t(locale, SECTION_LABEL[section])}>
            <div className="settings-section-header"><h2>{t(locale, SECTION_LABEL[section])}</h2></div>
            <ul className="settings-rows settings-result-list">
              {entries.map((entry) => {
                const path = [t(locale, SECTION_LABEL[entry.section]), entry.level === null ? null : t(locale, LEVEL_TITLE[entry.level])].filter(Boolean).join(' › ');
                const description = entry.description?.[locale];
                return (
                  <li key={`${entry.section}:${entry.anchor}:${entry.raw ?? ''}`} className="settings-row">
                    <RowButton className="settings-result" data-anchor={entry.anchor} onClick={() => props.onPick(entry)}>
                      <span className="settings-result-label">{entry.label[locale]}</span>
                      <small>{path}{entry.raw && entry.raw !== entry.label[locale] ? ` · ${entry.raw}` : ''}</small>
                      {description && description !== entry.label[locale] ? <small className="settings-result-description">{description}</small> : null}
                      {entry.needsModel && !props.modelReady ? <small>{t(locale, 'settings.search.needs_model')}</small> : null}
                    </RowButton>
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
    </div>
  );
}
