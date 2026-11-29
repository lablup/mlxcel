// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import type { CatalogEntry } from '../../api/types';
import { useWebUi, useWebUiActions } from '../../state';
import { serverDefaultsScope, type ServerDefaultsScope } from './server-defaults';

/** The model every server-scoped Settings tab reads: the app-wide selection, observed only once it is Ready. */
export interface SettingsTarget {
  readonly snapshot: ReturnType<typeof useWebUi>;
  readonly actions: ReturnType<typeof useWebUiActions>;
  readonly selected: CatalogEntry | null;
  readonly connected: boolean;
  /**
   * Signed in. A session that briefly leaves the live phases (a
   * stale observation, a tab coming back into view) keeps its selector and its next-load profile
   * mounted, so an open list or an edit in progress survives the blip; only what reads the live
   * server is replaced by the unavailable banner meanwhile.
   */
  readonly signedIn: boolean;
  /** Selection never loads: a model that is not Ready is never observed. */
  readonly readyId: string | null;
  readonly revision: number | null;
  /** Where reads of this model's /settings are recorded for the Requests tab and the Chat hint. */
  readonly scope: ServerDefaultsScope | null;
  /** The operator started the server with --settings. */
  readonly liveEnabled: boolean;
  readonly single: boolean;
}

export function useSettingsTarget(): SettingsTarget {
  const snapshot = useWebUi();
  const actions = useWebUiActions();
  const selected = snapshot.catalog.find((entry) => entry.identity.id === snapshot.selectedModelId) ?? null;
  const connected = snapshot.auth.status === 'authenticated' && ['ready', 'streaming', 'polling'].includes(snapshot.connection);
  const readyId = connected && selected?.lifecycle.state === 'ready' ? selected.identity.id : null;
  return {
    snapshot,
    actions,
    selected,
    connected,
    signedIn: snapshot.auth.status === 'authenticated',
    readyId,
    revision: readyId === null || selected === null ? null : selected.identity.revision,
    scope: readyId === null ? null : serverDefaultsScope(snapshot, selected),
    liveEnabled: snapshot.bootstrap?.features.includes('settings') === true,
    single: snapshot.bootstrap?.server.mode === 'single_model',
  };
}
