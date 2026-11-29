// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';
import bootstrap from '../../../../tests/fixtures/webui/examples/bootstrap.model-free.json';
import catalog from '../../../../tests/fixtures/webui/examples/catalog.page.json';
import { initialSnapshot } from '../../state/reducer';
import type { BootstrapResponse, CatalogEntry, WebUiSnapshot } from '../../api/types';
import type { SettingsResponse } from '../../api/settings';
import { DEFAULT_APPEARANCE } from '../../design-system/preferences';
import { t } from '../../i18n/catalog';
import { SettingsScreen } from './settings-screen';
const mocks = vi.hoisted(() => ({ snapshot: null as WebUiSnapshot | null, actions: { selectModel: vi.fn(), getModelProps: vi.fn(), getSettings: vi.fn(), patchSettings: vi.fn() } }));
vi.mock('../../state', () => ({ useWebUi: () => mocks.snapshot, useWebUiActions: () => mocks.actions }));

it('reads the schema for a search that starts on a tab that does not read it, so live rows are found', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  const entry = structuredClone(catalog.items[0]) as unknown as CatalogEntry;
  const ready = { ...entry, lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false } };
  const connected = { ...bootstrap, features: [...bootstrap.features, 'settings'], server: { ...bootstrap.server, mode: 'router_pool' as const, server_instance_id: 'search-read-instance' } };
  mocks.snapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', bootstrap: connected as unknown as BootstrapResponse, catalog: [ready], selectedModelId: ready.identity.id };
  const response: SettingsResponse = { schema: [{ name: 'default_dry_base', type: 'float', default: 1.75, mutable: true, allowed: null, help: 'DRY base' }], current: { default_dry_base: 1.75 }, fingerprint: 'a'.repeat(64) };
  mocks.actions.getSettings.mockResolvedValue(response);
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  try {
    await act(async () => root.render(<SettingsScreen appearance={DEFAULT_APPEARANCE} setAppearance={() => undefined} section="appearance" onSectionChange={() => undefined} />));
    // Appearance reads nothing from the server on its own.
    expect(mocks.actions.getSettings).not.toHaveBeenCalled();
    const input = host.querySelector<HTMLInputElement>('[data-testid="settings-search"]') as HTMLInputElement;
    await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, t('en', 'settings.live.default_dry_base')); input.dispatchEvent(new Event('input', { bubbles: true })); });
    expect(mocks.actions.getSettings).toHaveBeenCalledTimes(1);
    expect(mocks.actions.getSettings).toHaveBeenCalledWith(ready.identity.id, expect.any(AbortSignal));
    expect([...host.querySelectorAll('.settings-result')].map((item) => item.getAttribute('data-anchor'))).toContain('live.default_dry_base');
  } finally { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals(); }
});
