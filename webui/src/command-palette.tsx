// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { CommandPalette as SharedPalette, CommandPaletteInput } from '@lablup/ui-common/CommandPalette';
import type { CatalogEntry, ModelId } from './api/types';
import { IconButton } from './design-system/common-adapters';
import { restoreModalFocus } from './design-system/dialog';
import type { RouteId } from './design-system/shell';
import type { Locale, StringKey } from './i18n/catalog';
import { t, testId } from './i18n/catalog';
import { compareByLoadedThenName, lifecycleLabel } from './provider-surfaces';

/** Model hits past this many are dropped; the palette is a jump list, not a library. */
export const PALETTE_MODEL_LIMIT = 20;

// Gallery is not listed: it stays a direct, hash-only `#gallery` route.
type PaletteCommand = { readonly id: Exclude<RouteId, 'gallery'> | 'new-chat'; readonly key: StringKey; readonly testId: string };
const COMMANDS: ReadonlyArray<PaletteCommand> = [
  { id: 'models', key: 'nav.models', testId: 'command-route-models' },
  { id: 'chat', key: 'nav.chat', testId: 'command-route-chat' },
  { id: 'activity', key: 'nav.activity', testId: 'command-route-activity' },
  { id: 'settings', key: 'nav.settings', testId: 'command-route-settings' },
  { id: 'new-chat', key: 'chat.new_conversation', testId: 'command-new-chat' },
];

/** Catalog entries whose display name or id contains `query` (case-insensitive), loaded first, then by name. */
export function paletteModelMatches(catalog: ReadonlyArray<CatalogEntry>, query: string, limit = PALETTE_MODEL_LIMIT): CatalogEntry[] {
  const needle = query.trim().toLowerCase();
  if (needle === '') return [];
  return catalog
    .filter((entry) => entry.identity.display_name.toLowerCase().includes(needle) || entry.identity.id.toLowerCase().includes(needle))
    .sort(compareByLoadedThenName)
    .slice(0, Math.max(0, limit));
}

export interface CommandPaletteProps {
  readonly open: boolean;
  readonly locale: Locale;
  readonly catalog: ReadonlyArray<CatalogEntry>;
  /** The running models of the status bar, listed while the query is empty. */
  readonly loaded: ReadonlyArray<CatalogEntry>;
  readonly onClose: () => void;
  readonly onNavigate: (route: Exclude<RouteId, 'gallery'>) => void;
  readonly onNewChat: () => void;
  /** Selects the model and opens its detail dialog on Models; never runs it. */
  readonly onOpenModel: (id: ModelId) => void;
}

type PaletteItem = { readonly id: string; readonly label: string; readonly auxiliaryData: { readonly group: string; readonly testId: string; readonly run: () => void } };

/** ui-common's CommandPalette over the product's commands and catalog. Its own chunk: app.tsx loads it after first paint. */
export function CommandPalette(props: CommandPaletteProps): React.JSX.Element {
  const { locale, catalog, loaded, open } = props;
  // The actions are read when an item runs, so a new callback identity does not restart the search.
  const actions = useRef(props);
  actions.current = props;
  const items = useRef(new Map<string, PaletteItem>());
  // ui-common keeps its query and results when its owner closes it, so each closing replaces it with a
  // fresh, closed one. Focus then goes where the product's other dialogs send it, which includes the
  // page heading when the opener is gone.
  const [generation, setGeneration] = useState(0);
  const opener = useRef<HTMLElement | null>(null);
  const wasOpen = useRef(false);
  useLayoutEffect(() => { if (open && !wasOpen.current && document.activeElement instanceof HTMLElement) opener.current = document.activeElement; }, [open]);
  useEffect(() => {
    if (wasOpen.current && !open) {
      setGeneration((current) => current + 1);
      window.setTimeout(() => restoreModalFocus(null, opener.current), 0);
    }
    wasOpen.current = open;
  }, [open]);
  const source = useMemo(() => {
    const commandGroup = t(locale, 'command.section.commands');
    const modelGroup = t(locale, 'command.section.models');
    const results = (query: string): PaletteItem[] => {
      const needle = query.trim().toLowerCase();
      const commands = COMMANDS.filter((command) => needle === '' || command.id.includes(needle) || t(locale, command.key).toLowerCase().includes(needle))
        .map((command): PaletteItem => ({ id: `command:${command.id}`, label: t(locale, command.key), auxiliaryData: { group: commandGroup, testId: command.testId, run: () => { if (command.id === 'new-chat') actions.current.onNewChat(); else actions.current.onNavigate(command.id); } } }));
      const models = (needle === '' ? loaded : paletteModelMatches(catalog, needle))
        .map((entry): PaletteItem => ({ id: `model:${entry.identity.id}`, label: `${entry.identity.display_name} · ${lifecycleLabel(locale, entry.lifecycle.state)}`, auxiliaryData: { group: modelGroup, testId: 'command-model', run: () => actions.current.onOpenModel(entry.identity.id) } }));
      const all = [...commands, ...models];
      items.current = new Map(all.map((item) => [item.id, item]));
      return all;
    };
    return { bootstrap: () => results(''), search: results };
  }, [locale, catalog, loaded]);
  return (
    <SharedPalette<PaletteItem>
      key={generation}
      className="ds-palette"
      isOpen={open}
      onOpenChange={(next: boolean) => { if (!next) actions.current.onClose(); }}
      searchSource={source}
      value=""
      onValueChange={(id: string) => items.current.get(id)?.auxiliaryData.run()}
      label={t(locale, 'command.title')}
      data-testid="command-dialog"
      // ui-common's palette has no close button of its own, and a narrow screen has no Escape key.
      input={<CommandPaletteInput label={t(locale, 'command.search')} placeholder={t(locale, 'command.search')} data-testid={testId('command.search')} endContent={<IconButton label={t(locale, 'common.close')} icon="close" data-testid="dialog-close" onClick={() => actions.current.onClose()} />} />}
      renderItem={(item: PaletteItem) => <span className="command-item" title={item.label} data-testid={item.auxiliaryData.testId}>{item.label}</span>}
      emptySearchText={<span data-testid={testId('command.no_results')}>{t(locale, 'command.no_results')}</span>}
    />
  );
}
