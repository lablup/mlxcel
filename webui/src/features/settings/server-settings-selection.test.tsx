import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';
import bootstrap from '../../../../tests/fixtures/webui/examples/bootstrap.model-free.json';
import catalog from '../../../../tests/fixtures/webui/examples/catalog.page.json';
import { initialSnapshot } from '../../state/reducer';
import type { BootstrapResponse, CatalogEntry, WebUiSnapshot } from '../../api/types';
import { validateAgainstSchema } from '../../api/jsonSchema';
import { DEFAULT_APPEARANCE } from '../../design-system/preferences';
import { ModelSettings, ServerSettings } from './server-settings';
import { SettingsScreen } from './settings-screen';
const mocks = vi.hoisted(() => ({ snapshot: null as WebUiSnapshot | null, actions: { selectModel: vi.fn(), loadModel: vi.fn(), unloadModel: vi.fn(), getModelProps: vi.fn(), getSettings: vi.fn() } }));
vi.mock('../../state', () => ({ useWebUi: () => mocks.snapshot, useWebUiActions: () => mocks.actions }));
it('selects an opaque ready model through the sole provider authority without loading it', async () => {
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() });
  const entry = structuredClone(catalog.items[0]) as unknown as CatalogEntry;
  const ready = { ...entry, lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false } };
  const connectedBootstrap = {...bootstrap, server: {...bootstrap.server, mode: 'router_pool' as const}};
  validateAgainstSchema('CatalogEntry', ready, '$');
  validateAgainstSchema('BootstrapResponse', connectedBootstrap, '$');
  mocks.snapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', bootstrap: connectedBootstrap as unknown as BootstrapResponse, catalog: [ready] };
  mocks.actions.getSettings.mockResolvedValue({schema: [], current: {}, fingerprint: 'a'.repeat(64)});
  mocks.actions.getModelProps.mockResolvedValue({ nCtx: 2048, totalSlots: 1, kvCacheMode: 'fp16', geometry: null });
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  try {
    await act(async () => root.render(<ModelSettings locale="en" />));
    expect(mocks.actions.getModelProps).not.toHaveBeenCalled();
    const trigger = host.querySelector('[data-testid="settings-model-selector"] [role="combobox"]');
    expect(trigger).not.toBeNull();
    act(() => { trigger?.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true })); });
    act(() => { trigger?.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true })); });
    act(() => { trigger?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); });
    expect(mocks.actions.selectModel).toHaveBeenCalledWith(ready.identity.id);
    expect(mocks.actions.loadModel).not.toHaveBeenCalled(); expect(mocks.actions.unloadModel).not.toHaveBeenCalled();
    mocks.snapshot = { ...mocks.snapshot, selectedModelId: ready.identity.id };
    await act(async () => root.render(<ServerSettings locale="en" />));
    expect(mocks.actions.getModelProps).toHaveBeenCalledWith(ready.identity.id, expect.any(AbortSignal));
    expect(host.querySelector('[data-testid="settings-context-n-ctx"]')?.textContent).toBe('2,048');
  } finally { act(() => root.unmount()); host.remove(); }
});
it('shows the /props-unavailable banner and falls back to "Unknown" context values when the probe fails', async () => {
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() });
  const entry = structuredClone(catalog.items[0]) as unknown as CatalogEntry;
  const ready = { ...entry, lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false } };
  const connectedBootstrap = {...bootstrap, server: {...bootstrap.server, mode: 'router_pool' as const}};
  validateAgainstSchema('CatalogEntry', ready, '$');
  validateAgainstSchema('BootstrapResponse', connectedBootstrap, '$');
  mocks.snapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', bootstrap: connectedBootstrap as unknown as BootstrapResponse, catalog: [ready], selectedModelId: ready.identity.id };
  mocks.actions.getSettings.mockResolvedValue({ schema: [], current: {}, fingerprint: 'a'.repeat(64) });
  mocks.actions.getModelProps.mockRejectedValue(new Error('no /props'));
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  try {
    await act(async () => root.render(<ServerSettings locale="en" />));
    expect(host.querySelector('[data-testid="settings-props-unavailable"]')).not.toBeNull();
    expect(host.textContent).toContain('Context unavailable');
    expect(host.querySelector('[data-testid="settings-context-n-ctx"]')?.textContent).toBe('Unknown');
  } finally { act(() => root.unmount()); host.remove(); }
});
it('keeps the model selector mounted through a stale phase and replaces only the live section', async () => {
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() });
  const entry = structuredClone(catalog.items[0]) as unknown as CatalogEntry;
  const ready = { ...entry, lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false } };
  const connectedBootstrap = { ...bootstrap, server: { ...bootstrap.server, mode: 'router_pool' as const } };
  mocks.snapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', bootstrap: connectedBootstrap as unknown as BootstrapResponse, catalog: [ready] };
  mocks.actions.getModelProps.mockResolvedValue({ nCtx: 2048, totalSlots: 1, kvCacheMode: 'fp16', geometry: null });
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  const trigger = (): Element | null => host.querySelector('[data-testid="settings-model-selector"] [role="combobox"]');
  try {
    for (const render of [() => <ModelSettings locale="en" />, () => <ServerSettings locale="en" />]) {
      mocks.snapshot = { ...mocks.snapshot, connection: 'ready' };
      await act(async () => root.render(render()));
      const before = trigger();
      expect(before).not.toBeNull();
      expect(host.textContent).not.toContain('Server controls unavailable');
      // A blip out of the live phases (a stale observation, a tab coming back into view) must not unmount the selector: an open list would close and never return.
      mocks.snapshot = { ...mocks.snapshot, connection: 'stale' };
      await act(async () => root.render(render()));
      expect(trigger()).toBe(before);
      expect(host.textContent).toContain('Server controls unavailable');
      expect(host.textContent).not.toContain('No ready model selected');
    }
    // Signed out, the panel is the banner alone.
    mocks.snapshot = { ...initialSnapshot() };
    await act(async () => root.render(<ModelSettings locale="en" />));
    expect(trigger()).toBeNull();
    expect(host.textContent).toContain('Server controls unavailable');
  } finally { act(() => root.unmount()); host.remove(); }
});
it('selects the only model ready to chat when Settings opens, as Chat does, and leaves every other case to the person', async () => {
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() });
  const entry = structuredClone(catalog.items[0]) as unknown as CatalogEntry;
  const capability = { task: 'chat', phase: 'provider_ready', available: true } as CatalogEntry['capabilities'][number];
  const model = (id: string, state: 'ready' | 'unloaded', chat = true): CatalogEntry => ({ ...entry, identity: { ...entry.identity, id }, lifecycle: { ...entry.lifecycle, state, worker_exit_observed: false }, capabilities: chat ? [{ ...entry.capabilities[0], ...capability }] : [{ ...entry.capabilities[0], ...capability, task: 'embedding' }] });
  const base: WebUiSnapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, connection: 'ready', bootstrap: { ...bootstrap, server: { ...bootstrap.server, mode: 'router_pool' } } as unknown as BootstrapResponse };
  mocks.actions.getSettings.mockResolvedValue({ schema: [], current: {}, fingerprint: 'a'.repeat(64) });
  mocks.actions.getModelProps.mockResolvedValue({ nCtx: 2048, totalSlots: 1, kvCacheMode: 'fp16', geometry: null });
  const selected = async (entries: CatalogEntry[], selectedModelId: string | null): Promise<unknown[][]> => {
    mocks.actions.selectModel.mockClear();
    mocks.snapshot = { ...base, catalog: entries, selectedModelId };
    const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
    try { await act(async () => root.render(<SettingsScreen section="server" onSectionChange={() => undefined} appearance={{ ...DEFAULT_APPEARANCE, locale: 'en' }} setAppearance={() => undefined} />)); }
    finally { act(() => root.unmount()); host.remove(); }
    return [...mocks.actions.selectModel.mock.calls];
  };
  expect(await selected([model('one', 'ready'), model('two', 'unloaded'), model('vectors', 'ready', false)], null)).toEqual([['one']]);
  expect(await selected([model('one', 'ready'), model('two', 'ready')], null)).toEqual([]);
  expect(await selected([model('two', 'unloaded')], null)).toEqual([]);
  expect(await selected([model('vectors', 'ready', false)], null)).toEqual([]);
  // A selection that exists stays, also when that model is not running.
  expect(await selected([model('one', 'ready'), model('two', 'unloaded')], 'two')).toEqual([]);
  expect(mocks.actions.loadModel).not.toHaveBeenCalled();
});
