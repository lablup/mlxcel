// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The one lifecycle pill a row and the detail dialog show: Run while a model is not running,
// Preparing while the server starts it, Stop while it runs or drains. The API underneath keeps
// its names (load and unload actions); only the copy says Run and Stop.
import React from 'react';
import type { CatalogEntry, WebUiSnapshot } from '../../api/types';
import { ActionButton, actionVerb, Button } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { isolate } from './labels';
import { canLoad, canUnload } from './policy';

export type PillMode = 'run' | 'preparing' | 'stop';

/** Which pill an entry shows. A model that is draining or unloading keeps a disabled, busy Stop. */
export function pillMode(entry: CatalogEntry): PillMode {
  const state = entry.lifecycle.state;
  if (state === 'loading') return 'preparing';
  return state === 'ready' || state === 'draining' || state === 'unloading' ? 'stop' : 'run';
}

export type RunStopPillProps = {
  entry: CatalogEntry;
  state: WebUiSnapshot;
  locale: Locale;
  busy: boolean;
  onRun: () => void;
  onStop: () => void;
  /** Test ids for the Run (and Preparing) and the Stop forms: `models-row-load` and `models-row-unload` in a row. */
  runTestId: string;
  stopTestId: string;
  /** In a row the pill's name carries the model's, since every row holds one. */
  named?: boolean;
  /** Registers the Run and Stop forms with the row-focus registry, which tells them apart by slot. */
  register?: (slot: 'load' | 'unload') => (element: HTMLButtonElement | null) => void;
  onClick?: (run: () => void) => (event: React.MouseEvent<HTMLButtonElement>) => void;
};

export function RunStopPill({ entry, state, locale, busy, onRun, onStop, runTestId, stopTestId, named = false, register, onClick }: RunStopPillProps): React.JSX.Element {
  const mode = pillMode(entry);
  // Isolated: a name holding bidi controls (U+202E) must not reorder the words around it.
  const name = isolate(entry.identity.display_name);
  const wrap = onClick ?? ((run: () => void) => () => run());
  if (mode === 'stop') {
    const settling = entry.lifecycle.state !== 'ready';
    return (
      <ActionButton
        verb="stop"
        className="ds-button-outline-danger"
        locale={locale}
        data-testid={stopTestId}
        aria-label={named ? t(locale, 'models.library.unload_named', { name }) : actionVerb(locale, 'stop')}
        busy={settling}
        disabled={busy || !canUnload(state, entry)}
        onClick={wrap(onStop)}
        ref={register?.('unload')}
      />
    );
  }
  // Preparing keeps the Run slot (its test id and its registry entry), disabled, so a model that
  // is starting cannot be submitted twice.
  const preparing = mode === 'preparing';
  return (
    <Button
      // A list holds one of these per row, so there it stays a grey pill; the detail dialog's is its one main action.
      tone={named ? 'secondary' : 'primary'}
      icon="run"
      data-testid={runTestId}
      // Always named: a busy button's spinner carries its own label, which would join the visible word.
      aria-label={named ? t(locale, preparing ? 'notice.model.preparing' : 'models.library.load_named', preparing ? { model: name } : { name }) : t(locale, preparing ? 'status.model.preparing' : 'models.run')}
      busy={preparing}
      disabled={busy || preparing || !canLoad(state, entry)}
      onClick={wrap(onRun)}
      ref={register?.('load')}
    >
      {t(locale, preparing ? 'status.model.preparing' : 'models.run')}
    </Button>
  );
}
