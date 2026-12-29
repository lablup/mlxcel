// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { CatalogEntry, WebUiSnapshot } from '../../api/types';
import { WebUiHttpError } from '../../api/client';
import { useLoadProfile } from '../settings/load-profiles';
import { ModelsLibrary } from './screen';
import { model, snapshot } from './test-fixtures';
import { chooseOption } from '../../test-dom';

let state: WebUiSnapshot;
const actions = { selectModel: vi.fn(), loadModel: vi.fn(), refresh: vi.fn() };
vi.mock('../../state', () => ({ useWebUi: () => state, useWebUiActions: () => actions }));
let host: HTMLDivElement;
let root: Root;
let store: ReturnType<typeof useLoadProfile>;
let editorId: string;
const target = model();
const other = { ...target, identity: { ...target.identity, id: `mdl_${'b'.repeat(43)}`, display_name: 'other-model' } };
function Screen(): React.JSX.Element {
  store = useLoadProfile(editorId);
  return <ModelsLibrary locale="en" />;
}
function render(): void { act(() => root.render(<Screen />)); }
function node<T extends Element>(selector: string): T {
  const found = host.querySelector<T>(selector);
  if (!found) throw new Error(`Missing ${selector}`);
  return found;
}
// The detail dialog opens on Inspect; the selected model's row opens it when it is not open yet.
async function openDialog(): Promise<void> {
  if (host.querySelector('dialog[data-testid="models-inspector-drawer"][open]')) return;
  const selected = state.catalog.find((entry) => entry.identity.id === state.selectedModelId);
  const inspect = [...host.querySelectorAll<HTMLButtonElement>('[aria-label^="Inspect"]')].find((item) => selected && item.getAttribute('aria-label')?.includes(selected.identity.display_name));
  if (!inspect) throw new Error('Missing the selected row');
  await act(async () => inspect.click());
}
async function click(id: string): Promise<void> {
  if (id === 'models-load') await openDialog();
  await act(async () => node<HTMLButtonElement>(`[data-testid="${id}"]`).click());
}
// The profile note and value live in the dialog's Advanced tab, inside its Details disclosure,
// rendered only while open.
async function openDetails(): Promise<void> {
  await openDialog();
  const tab = node<HTMLElement>('[role="tab"][data-tab-value="advanced"]');
  if (tab.getAttribute('aria-selected') !== 'true') await act(async () => tab.click());
  const details = node<HTMLDetailsElement>('[data-testid="models-details"]');
  if (details.open) return;
  // The toggle event is queued as a task after the attribute flips.
  await act(async () => {
    node<HTMLElement>('[data-testid="models-details"] > button').click();
    await new Promise((resolve) => window.setTimeout(resolve, 0));
  });
}
beforeEach(() => {
  vi.resetAllMocks();
  actions.loadModel.mockResolvedValue(undefined);
  state = snapshot(); editorId = target.identity.id;
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); };
  render();
  act(() => store.importJson('{"version":1,"reusable":{},"models":{}}'));
});
afterEach(() => { act(() => root.unmount()); host.remove(); });

it('uses canonical reusable defaults only on explicit load and freezes the submitted values', async () => {
  act(() => store.save({ ctx_size: 2048, n_parallel: 2, kv_cache_mode: 'int8' }, 'reusable'));
  expect(host.textContent).not.toContain('Pending browser profile; not applied yet.');
  await openDetails();
  expect(host.textContent).toContain('Pending browser profile; not applied yet.');
  expect(node<HTMLAnchorElement>('[data-testid="models-pending-profile"] a').getAttribute('href')).toBe('#settings/model');
  expect(actions.loadModel).not.toHaveBeenCalled();
  state = { ...state, selectedModelId: null };
  render();
  await act(async () => node<HTMLButtonElement>('[aria-label^="Inspect"]').click());
  expect(actions.selectModel).toHaveBeenCalledWith(target.identity.id);
  expect(actions.loadModel).not.toHaveBeenCalled();
  state = { ...state, selectedModelId: target.identity.id };
  render();
  await click('models-load');
  const request = actions.loadModel.mock.calls[0][0];
  expect(request.load_profile).toEqual({ ctx_size: 2048, n_parallel: 2, kv_cache_mode: 'int8' });
  act(() => store.save({ ctx_size: 4096 }, 'reusable'));
  expect(request.load_profile.ctx_size).toBe(2048);
  await openDetails();
  expect(host.textContent).toContain('4096');
});

it('replaces rather than merges reusable defaults and omits an explicitly empty model profile', async () => {
  act(() => store.save({ ctx_size: 2048, n_parallel: 2, kv_cache_mode: 'int8' }, 'reusable'));
  act(() => store.save({ ctx_size: 1024 }, 'model'));
  await click('models-load');
  expect(actions.loadModel.mock.calls[0][0].load_profile).toEqual({ ctx_size: 1024 });
  act(() => store.save({}, 'model'));
  await click('models-load');
  expect(actions.loadModel.mock.calls[1][0]).not.toHaveProperty('load_profile');
  await openDetails();
  expect(host.textContent).toContain('Server defaults; see Settings for scope and overrides.');
  act(() => store.reset('model'));
  await click('models-load');
  expect(actions.loadModel.mock.calls[2][0].load_profile).toEqual({ ctx_size: 2048, n_parallel: 2, kv_cache_mode: 'int8' });
});

it('loads the confirmation target profile even after selection changes, using the latest explicit save', async () => {
  const idle: CatalogEntry = { ...other, identity: { ...other.identity, id: `mdl_${'c'.repeat(43)}` }, lifecycle: { ...other.lifecycle, state: 'ready' } };
  state = { ...state, catalog: [target, other, idle] }; render();
  act(() => store.save({ ctx_size: 2048 }, 'model'));
  actions.loadModel.mockRejectedValueOnce(new WebUiHttpError(409, { request_id: 'req_capacity', error: { code: 'conflict', message: 'capacity full', retryable: false } }));
  await click('models-load');
  state = { ...state, selectedModelId: other.identity.id }; editorId = other.identity.id; render();
  act(() => store.save({ ctx_size: 8192 }, 'model'));
  editorId = target.identity.id; render();
  act(() => store.save({ ctx_size: 4096, n_parallel: 2 }, 'model'));
  await chooseOption(node('[data-testid="models-eviction-target"]'), idle.identity.display_name);
  await click('models-confirm-submit');
  expect(actions.loadModel.mock.calls[1][0]).toMatchObject({ model_id: target.identity.id, eviction_target_id: idle.identity.id, eviction_target_expected_revision: idle.identity.revision, load_profile: { ctx_size: 4096, n_parallel: 2 } });
  expect(actions.loadModel).toHaveBeenCalledTimes(2);
});

it('loads a row entry with its own profile, not the selected model\'s', async () => {
  state = { ...state, catalog: [target, other], selectedModelId: target.identity.id }; render();
  act(() => store.save({ ctx_size: 2048 }, 'model'));
  editorId = other.identity.id; render();
  act(() => store.save({ ctx_size: 8192, n_parallel: 3 }, 'model'));
  const rows = host.querySelectorAll('[data-testid="models-table"] tbody tr');
  const otherRow = [...rows].find((row) => row.textContent?.includes(other.identity.display_name));
  await act(async () => otherRow?.querySelector<HTMLButtonElement>('[data-testid="models-row-load"]')?.click());
  expect(actions.loadModel).toHaveBeenCalledTimes(1);
  expect(actions.loadModel.mock.calls[0][0]).toMatchObject({ model_id: other.identity.id, load_profile: { ctx_size: 8192, n_parallel: 3 } });
  expect(actions.selectModel).not.toHaveBeenCalled();
});
