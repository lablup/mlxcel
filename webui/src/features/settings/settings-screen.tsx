// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Settings route: one PageHeader, the settings search, then one tab per scope. Only the active tab's panel is mounted; while the search holds
// a query, the matching rows of every tab replace the tabs (which stay mounted, so a draft in the
// active tab survives a search). A tab can open one drill-down level, which resets on a tab change.
import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { AppearancePreferences } from '../../design-system/preferences';
import { PageHeader, Tabs } from '../../design-system/primitives';
import { t, testId, type Locale, type StringKey } from '../../i18n/catalog';
import { AppearanceSettings } from './appearance-settings';
import { GenerationSettings } from './generation-settings';
import { SETTINGS_SECTIONS, type SettingsSection } from './sections';
import { ModelSettings, ServerSettings } from './server-settings';
import { useOnlyReadyModel } from '../chat/ready-model';
import { recordServerSettings, useServerSettingsRecord } from './server-defaults';
import { HelpTip } from './setting-control';
import { schemaIndex, searchSettings, STATIC_INDEX, type IndexEntry } from './settings-index';
import { drillAnchor, rowAnchorId, SettingsLevelProvider, type SettingsLevel } from './settings-layout';
import { SECTION_LABEL, SettingsSearch, SettingsSearchResults } from './settings-search';
import { useSettingsTarget } from './settings-target';

// Where the values of the browser tabs live, said under their rows. The server tabs show the server's own values.
const STORAGE_NOTE: Partial<Readonly<Record<SettingsSection, StringKey>>> = { appearance: 'settings.browser_only', requests: 'settings.section.requests.description' };
const STORAGE_NOTE_TEST_ID: Partial<Readonly<Record<SettingsSection, string>>> = { appearance: testId('settings.appearance'), requests: testId('settings.section.requests.description') };

function panel(section: SettingsSection, locale: Locale, appearance: AppearancePreferences, setAppearance: (next: AppearancePreferences) => void): React.ReactNode {
  if (section === 'appearance') return <AppearanceSettings appearance={appearance} setAppearance={setAppearance} />;
  if (section === 'requests') return <GenerationSettings locale={locale} />;
  if (section === 'model') return <ModelSettings locale={locale} />;
  return <ServerSettings locale={locale} />;
}

// Frames to wait for a row that renders after a server read (live and startup rows) before giving up.
const FOCUS_FRAMES = 240;
// A row that needs a Ready model while none is Ready will not appear: fall back on the next frames.
const NO_MODEL_FRAMES = 2;
const FOCUSABLE = 'input:not([disabled], [aria-disabled="true"], [type="hidden"], [tabindex="-1"]), textarea:not([disabled], [aria-disabled="true"]), button:not(:disabled, [aria-disabled="true"]), [role="combobox"]:not([aria-disabled="true"]), [role="slider"], a[href]';

/** Moves focus into a row once it is rendered and visible; a row with no control of its own takes focus itself. */
function focusRow(anchor: string): boolean {
  const row = document.getElementById(rowAnchorId(anchor));
  if (row === null || row.closest('[hidden]') !== null) return false;
  const target = row.querySelector<HTMLElement>(FOCUSABLE);
  if (target === null) row.tabIndex = -1;
  (target ?? row).focus({ preventScroll: true });
  row.scrollIntoView?.({ block: 'nearest' });
  return true;
}

export function SettingsScreen(props: { appearance: AppearancePreferences; setAppearance: (next: AppearancePreferences) => void; section: SettingsSection; onSectionChange: (section: SettingsSection) => void }): React.JSX.Element {
  const locale = props.appearance.locale;
  const target = useSettingsTarget();
  useOnlyReadyModel();
  const record = useServerSettingsRecord(target.scope);
  const [query, setQuery] = useState('');
  const [at, setAt] = useState<{ section: SettingsSection; level: SettingsLevel | null }>({ section: props.section, level: null });
  const level = at.section === props.section ? at.level : null;
  // A level belongs to one visit of its tab: leaving the tab by any route (a tab, a link, the hash) closes it.
  useEffect(() => { setAt((old) => (old.section === props.section ? old : { section: props.section, level: null })); }, [props.section]);
  // The row to focus once it renders, and how many frames to wait for it.
  const [pending, setPending] = useState<{ anchor: string; frames: number } | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listId = useId();
  const tabsRef = useRef<HTMLDivElement>(null);
  const index = useMemo(() => [...STATIC_INDEX, ...schemaIndex(record)], [record]);
  const results = useMemo(() => searchSettings(query, index), [query, index]);
  const searching = query.trim() !== '';
  const storageNote = STORAGE_NOTE[props.section];

  useEffect(() => {
    if (pending === null) return undefined;
    let frame = 0;
    let handle = 0;
    // Someone who has moved on (clicked or typed elsewhere) keeps their focus: stop waiting for the row.
    const stop = (): void => { cancelAnimationFrame(handle); setPending(null); };
    const attempt = (): void => {
      if (focusRow(pending.anchor)) { setPending(null); return; }
      frame += 1;
      // The row never appeared (no Ready model, --settings off): focus the active tab instead.
      if (frame > pending.frames) { tabsRef.current?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')?.focus(); setPending(null); return; }
      handle = requestAnimationFrame(attempt);
    };
    handle = requestAnimationFrame(attempt);
    document.addEventListener('pointerdown', stop, true);
    document.addEventListener('keydown', stop, true);
    return () => { cancelAnimationFrame(handle); document.removeEventListener('pointerdown', stop, true); document.removeEventListener('keydown', stop, true); };
  }, [pending, props.section, level]);

  // Live and startup rows are indexed from the last /settings read. A search that starts on a tab
  // that does not read it (Appearance) reads it once, as the Model and Server tabs would.
  const { actions, readyId, scope, liveEnabled } = target;
  const needsRead = searching && record === null && readyId !== null && scope !== null && liveEnabled;
  useEffect(() => {
    if (!needsRead || readyId === null || scope === null) return undefined;
    const controller = new AbortController();
    void actions.getSettings(readyId, controller.signal).then((response) => { if (!controller.signal.aborted) recordServerSettings(scope, response); }).catch(() => undefined);
    return () => controller.abort();
  // The scope object is rebuilt on every render; its fields are the real dependency.
  }, [needsRead, actions, readyId, scope?.instance, scope?.revision]);

  const levelContext = useMemo(() => ({
    level,
    open: (next: SettingsLevel) => setAt({ section: props.section, level: next }),
    back: () => { const from = level; setAt({ section: props.section, level: null }); if (from !== null) setPending({ anchor: drillAnchor(from), frames: FOCUS_FRAMES }); },
  }), [level, props.section]);

  const pick = (entry: IndexEntry): void => {
    setQuery('');
    setAt({ section: entry.section, level: entry.level });
    if (entry.section !== props.section) props.onSectionChange(entry.section);
    setPending({ anchor: entry.anchor, frames: entry.needsModel && target.readyId === null ? NO_MODEL_FRAMES : FOCUS_FRAMES });
  };

  return (
    <div className="screen-stack settings-screen">
      <PageHeader title={t(locale, 'settings.title')} titleTestId={testId('settings.title')} actions={<HelpTip label={t(locale, 'settings.help.storage')} content={t(locale, 'settings.server.privacy.body')} />} />
      <SettingsSearch locale={locale} query={query} onQuery={setQuery} results={results} onPick={pick} inputRef={inputRef} listId={listId} />
      {searching ? <SettingsSearchResults locale={locale} results={results} modelReady={target.readyId !== null} onPick={pick} onClear={() => { setQuery(''); inputRef.current?.focus(); }} inputRef={inputRef} listId={listId} /> : null}
      <div ref={tabsRef} className="settings-tabs" hidden={searching}>
        <SettingsLevelProvider value={levelContext}>
          <Tabs label={t(locale, 'settings.sections')} active={props.section} onChange={(id) => { setAt({ section: id as SettingsSection, level: null }); props.onSectionChange(id as SettingsSection); }} tabs={SETTINGS_SECTIONS.map((section) => ({ id: section, label: t(locale, SECTION_LABEL[section]), panel: section === props.section ? panel(section, locale, props.appearance, props.setAppearance) : null }))} />
        </SettingsLevelProvider>
        {storageNote === undefined ? null : <p className="settings-note settings-storage-note" data-testid={STORAGE_NOTE_TEST_ID[props.section]}>{t(locale, storageNote)}</p>}
      </div>
    </div>
  );
}
