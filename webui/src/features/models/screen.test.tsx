// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import runtimeJson from '../../../../tests/fixtures/webui/examples/runtime.snapshot.json';
import type { WebUiSnapshot, Operation, RuntimeSnapshot } from '../../api/types';
import { validateRuntime } from '../../api/validation';
import { WebUiHttpError } from '../../api/client';
import { t } from '../../i18n/catalog';
import { requestDetail } from './detail-request';
import { isolate } from './labels';
import { resetLibraryView } from './library-view';
import { ModelsLibrary } from './screen';
import { model, snapshot } from './test-fixtures';
import { accessibleName, chooseOption, openSelect, visibleText } from '../../test-dom';
import { DISABLED, isDisabled } from '../../design-system/disabled';

let state: WebUiSnapshot;
const actions = {
  selectModel: vi.fn(),
  loadModel: vi.fn(),
  unloadModel: vi.fn(),
  removeModel: vi.fn(),
  downloadModel: vi.fn(),
  refreshCatalog: vi.fn(),
  refresh: vi.fn(),
  cancelOperation: vi.fn(),
};
vi.mock('../../state', () => ({ useWebUi: () => state, useWebUiActions: () => actions }));
let root: Root;
let host: HTMLDivElement;
beforeEach(() => {
  state = snapshot();
  vi.resetAllMocks();
  // Search, filters and sort outlive a mount for the session; each test starts from a reload.
  act(() => resetLibraryView());
  HTMLDialogElement.prototype.showModal = function () {
    this.setAttribute('open', '');
  };
  HTMLDialogElement.prototype.close = function () {
    this.removeAttribute('open');
  };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});
const render = (): void => {
  act(() => root.render(<ModelsLibrary locale="en" />));
};
const button = (id: string): HTMLButtonElement =>
  requireValue(host.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`));
async function click(id: string): Promise<void> {
  await act(async () => button(id)?.click());
}
async function input(id: string, value: string): Promise<void> {
  await act(async () => {
    const node = requireValue(host.querySelector<HTMLInputElement>(`[data-testid="${id}"]`));
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(node, value);
    node.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
const DETAIL = 'dialog[data-testid="models-inspector-drawer"]';
const detail = (): HTMLDialogElement | null => host.querySelector<HTMLDialogElement>(DETAIL);
/** Opens the detail dialog of the selected model (or the first row) through its row's Inspect button. */
async function openDetails(): Promise<void> {
  if (detail()?.open) return;
  const selected = state.catalog.find((entry) => entry.identity.id === state.selectedModelId);
  const buttons = [...host.querySelectorAll<HTMLButtonElement>('[aria-label^="Inspect"]')];
  const inspect = buttons.find((item) => selected !== undefined && item.getAttribute('aria-label') === `Inspect ${isolate(selected.identity.display_name)}`) ?? buttons[0];
  await act(async () => requireValue(inspect ?? null).click());
}
async function openTab(value: 'overview' | 'capabilities' | 'advanced'): Promise<void> {
  await act(async () => requireValue(host.querySelector<HTMLElement>(`${DETAIL} [role="tab"][data-tab-value="${value}"]`)).click());
}
/** A row's overflow menu item: the menu is anchored in the top layer, outside the row's cell. */
function rowMenuItem(row: HTMLTableRowElement, id: string): HTMLElement | null {
  const trigger = row.querySelector<HTMLElement>('[data-testid="models-row-more"]');
  const menu = trigger ? document.getElementById(trigger.getAttribute('aria-controls') ?? '') : null;
  return menu?.querySelector<HTMLElement>(`[data-testid="${id}"]`) ?? null;
}
const runtimeFixture = validateRuntime(Object.fromEntries(Object.entries(runtimeJson).filter(([key]) => key !== '$schemaName')));
const download: Operation = {
  operation_id: 'op_download',
  kind: 'download',
  state: 'running',
  created_at: '2026-09-14T00:00:00Z',
  updated_at: '2026-09-14T00:00:00Z',
  idempotency_scope: 'server_instance',
  target: { target_kind: 'download', repo_id: 'owner/repo', revision: null },
  progress: { completed_bytes: 15, total_bytes: null, indeterminate: true },
  result: null,
  error: null,
  cancellable: true,
  cancel_reason: null,
};

describe('Models workflows', () => {
  it('renders empty-store guidance and root permission recovery without POSTs', async () => {
    state = {
      ...state,
      catalog: [],
      selectedModelId: null,
      bootstrap: {
        ...requireValue(state.bootstrap),
        roots: [{ kind: 'models_dir', display_name: 'Local root', redacted: true, error: 'permission denied' }],
      },
    };
    render();
    expect(host.querySelector('[data-testid="models-empty"]')).not.toBeNull();
    // The empty state owns the primary action: Add model is there, and only there.
    expect(host.querySelectorAll('[data-testid="models-add"]')).toHaveLength(1);
    expect(host.querySelector('[data-testid="models-empty"] [data-testid="models-add"]')).not.toBeNull();
    expect(host.querySelector('.ds-page-header [data-testid="models-add"]')).toBeNull();
    // Roots are the empty state's action, not a permanent disclosure on the page.
    expect(host.textContent).not.toContain('--models-dir /path/to/models');
    await click('models-roots');
    const dialog = requireValue(host.querySelector('[data-testid="models-roots-dialog"]'));
    expect(dialog.textContent).toContain('permission denied');
    expect(dialog.textContent).toContain(t('en', 'models.source.models_dir'));
    expect(dialog.textContent).toContain('--models-dir /path/to/models');
    expect(actions.loadModel).not.toHaveBeenCalled();
  });
  it('selection never loads, and duplicate clicks do not submit twice or assume readiness from 202', async () => {
    let finish: (() => void) | undefined;
    actions.loadModel.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    );
    state = { ...state, selectedModelId: null };
    render();
    await act(async () => host.querySelector<HTMLButtonElement>('[aria-label^="Inspect"]')?.click());
    expect(actions.selectModel).toHaveBeenCalledWith(model().identity.id);
    expect(actions.loadModel).not.toHaveBeenCalled();
    state = { ...state, selectedModelId: model().identity.id };
    render();
    await click('models-load');
    await click('models-load');
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
    expect(actions.loadModel.mock.calls[0][0]).toMatchObject({
      model_id: model().identity.id,
      expected_revision: 4,
      action: 'load',
    });
    expect(isDisabled(button('models-use-chat'))).toBe(true);
    await act(async () => finish?.());
    expect(isDisabled(button('models-use-chat'))).toBe(true);
  });
  it('rejects a stale delete confirmation after another tab changes the revision', async () => {
    render();
    await openDetails();
    await click('models-delete');
    await input('models-confirm-name', model().identity.id);
    state = { ...state, catalog: [{ ...model(), identity: { ...model().identity, revision: 5 } }] };
    render();
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    await click('models-confirm-submit');
    expect(actions.removeModel).not.toHaveBeenCalled();
    expect(host.textContent).toContain('State changed');
  });
  it('tells the user to type the opaque model ID shown in the delete dialog, not the model name', async () => {
    render();
    await openDetails();
    await click('models-delete');
    const dialog = requireValue(host.querySelector('[data-testid="models-confirm"]'));
    const body = requireValue(dialog.querySelector('p'));
    expect(body.textContent).toContain('type the model ID shown below, not the model name');
    expect(body.classList.contains('models-wrap')).toBe(true);
    expect(dialog.querySelector('code')?.textContent).toBe(model().identity.id);
    const field = requireValue(dialog.querySelector<HTMLInputElement>('[data-testid="models-confirm-name"]'));
    const label = requireValue(field.getAttribute('aria-labelledby')).split(' ').map((id) => document.getElementById(id)?.textContent ?? '').join('');
    expect(label).toContain('model ID');
    expect(label).toContain('mdl_');
    expect(label).not.toMatch(/model name/i);
  });
  it('requires exact typed managed-cache identity and distinguishes unload from disk deletion', async () => {
    render();
    await openDetails();
    await click('models-delete');
    await input('models-confirm-name', 'DELETE');
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    await input('models-confirm-name', model().identity.id);
    await click('models-confirm-submit');
    expect(actions.removeModel).toHaveBeenCalledWith(
      expect.objectContaining({ model_id: model().identity.id, expected_revision: 4 }),
    );
    expect(actions.unloadModel).not.toHaveBeenCalled();
  });
  it('shows capacity recovery without repeated load attempts', async () => {
    actions.loadModel.mockRejectedValue(
      new WebUiHttpError(409, {
        request_id: 'req_conflict',
        error: { code: 'conflict', message: 'capacity full', retryable: false },
      }),
    );
    render();
    await openDetails();
    await click('models-load');
    expect(host.querySelector('[data-testid="models-confirm"]')).not.toBeNull();
    expect(host.textContent).toContain('Do not run it again and again');
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
  });
  it('shows indeterminate progress and explicit cancellation without claiming completion', async () => {
    state = { ...state, operations: new Map([[download.operation_id, download]]) };
    render();
    const progress = host.querySelector('[role="progressbar"]');
    expect(progress?.hasAttribute('aria-valuenow')).toBe(false);
    const cancel = Array.from(host.querySelectorAll('button')).find((node) => node.textContent === 'Cancel download');
    await act(async () => cancel?.click());
    await click('models-confirm-submit');
    expect(actions.cancelOperation).toHaveBeenCalledWith(download.operation_id);
    const name = requireValue(host.querySelector('[data-testid="models-operation"]'));
    expect(name.querySelector('.truncate')?.textContent).toBe('owner/repo');
    // The name cell carries the state and progress the narrowing list hides with the State and
    // Size columns; jsdom does not evaluate container queries, so which one shows is the browser's.
    expect(name.querySelector('.models-name-state')?.textContent).toBe(t('en', 'models.download.running'));
    const fallback = requireValue(name.querySelector('.models-name-progress [role="progressbar"]'));
    expect(accessibleName(fallback)).toBe(t('en', 'models.library.progress'));
    expect(fallback.hasAttribute('aria-valuenow')).toBe(false);
    expect(host.textContent).toContain(t('en', 'models.download.running'));
    expect(host.textContent).not.toContain('op_download');
  });
  it.each(['disk full', 'invalid config', 'unsupported backend', 'permission denied'])(
    'retains actionable server failure: %s',
    (message) => {
      state = {
        ...state,
        operations: new Map([
          [
            download.operation_id,
            {
              ...download,
              state: 'failed',
              cancellable: false,
              error: { code: 'unavailable', message, retryable: true },
            },
          ],
        ]),
      };
      render();
      expect(host.textContent).toContain(message);
      expect(host.textContent).toContain('Retry download');
    },
  );
  it('freezes confirmations across a server restart and disables stale mutations', async () => {
    render();
    await openDetails();
    await click('models-delete');
    await input('models-confirm-name', model().identity.id);
    state = { ...state, serverInstanceId: 'srv_new', connection: 'stale' };
    render();
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    expect(isDisabled(button('models-load'))).toBe(true);
    expect(host.textContent).toContain('Refresh server state');
  });
  it('pages a large inventory and retains selected opaque identity while filtering', async () => {
    const entries = Array.from({ length: 100 }, (_, index) => ({
      ...model(),
      identity: { ...model().identity, id: `id_${index}`, display_name: `模型-long-model-${index}` },
    }));
    state = { ...state, catalog: entries, selectedModelId: 'id_99' };
    render();
    expect(host.querySelectorAll('[data-testid="models-table"] tbody tr')).toHaveLength(25);
    await input('models-search', 'model-1');
    expect(host.querySelectorAll('[data-testid="models-table"] tbody tr')).toHaveLength(11);
    expect(state.selectedModelId).toBe('id_99');
    expect(actions.downloadModel).not.toHaveBeenCalled();
  });
});

function requireValue<T>(value: T | null): T {
  if (value === null) throw new Error('Expected fixture element');
  return value;
}

describe('reviewed asynchronous recovery paths', () => {
  it('offers explicit capacity recovery after an accepted load fails, without auto retry', async () => {
    const ready = {
      ...model(),
      identity: { ...model().identity, id: 'idle-target', display_name: 'idle-target' },
      lifecycle: { ...model().lifecycle, state: 'ready' as const },
    };
    const busy = {
      ...ready,
      identity: { ...ready.identity, id: 'busy-target', display_name: 'busy-target' },
      lifecycle: { ...ready.lifecycle, active_requests: 3, busy: true },
    };
    state = { ...state, catalog: [model(), ready, busy] };
    render();
    await openDetails();
    await click('models-load');
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
    const failed: Operation = {
      ...download,
      kind: 'model_load',
      state: 'failed',
      cancellable: false,
      target: { target_kind: 'model', model_id: model().identity.id, requested_revision: 4 },
      error: { code: 'conflict', message: 'capacity full', retryable: false },
    };
    state = { ...state, operations: new Map([[failed.operation_id, failed]]) };
    render();
    const alphaRow = requireValue([...host.querySelectorAll<HTMLTableRowElement>('[data-testid="models-table"] tbody tr')].find((item) => item.querySelector('.truncate')?.textContent === model().identity.display_name) ?? null);
    const recovery = requireValue(rowMenuItem(alphaRow, 'models-row-capacity'));
    expect(recovery.getAttribute('role')).toBe('menuitem');
    expect(recovery.textContent).toBe(t('en', 'models.library.load_evict'));
    await act(async () => recovery.click());
    const listed = Array.from(host.querySelectorAll('[data-testid="models-confirm"] li'));
    expect(listed.map((item) => item.textContent?.split(' · ')[0])).toEqual(['idle-target', 'busy-target']);
    expect(listed.every((item) => item.classList.contains('models-wrap'))).toBe(true);
    const eviction = requireValue(host.querySelector('[data-testid="models-eviction-target"]'));
    const offered = (await openSelect(eviction)).map((option) => visibleText(option).trim());
    expect(offered).toContain('idle-target');
    expect(offered).not.toContain('busy-target');
    await chooseOption(eviction, 'idle-target');
    await click('models-confirm-submit');
    expect(actions.loadModel).toHaveBeenCalledTimes(2);
    expect(actions.loadModel.mock.calls[1][0]).toMatchObject({
      eviction_target_id: 'idle-target',
      eviction_target_expected_revision: 4,
      expected_revision: 4,
    });
  });
  it('retains rejected download fields and exposes the server error inside the modal', async () => {
    actions.downloadModel.mockRejectedValue(
      new WebUiHttpError(400, {
        request_id: 'req_invalid',
        error: { code: 'invalid_request', message: 'revision not found', retryable: false },
      }),
    );
    render();
    await click('models-add');
    await input('models-repo', 'owner/repo');
    await input('models-revision', 'main');
    await act(async () => host.querySelector<HTMLInputElement>('[data-testid="models-public-repo"]')?.click());
    await click('models-download-submit');
    expect(host.querySelector('[data-testid="models-add-dialog"]')?.textContent).toContain('revision not found');
    expect(host.querySelector<HTMLInputElement>('[data-testid="models-repo"]')?.value).toBe('owner/repo');
  });
  it('keeps the library actions in the PageHeader and the stale and action errors in inline banners with the raw reason in Details', async () => {
    actions.refreshCatalog.mockRejectedValue(
      new WebUiHttpError(409, {
        request_id: 'req_busy',
        error: { code: 'conflict', message: 'catalog refresh already running', retryable: true },
      }),
    );
    render();
    const header = requireValue(host.querySelector<HTMLElement>('.ds-page-header'));
    expect(header.querySelector('h1')?.dataset.testid).toBe('models-title');
    expect(host.querySelectorAll('[data-dialog-focus-fallback]')).toHaveLength(1);
    for (const id of ['models-add', 'models-rescan'])
      expect(header.querySelector(`.uic-page-header__actions [data-testid="${id}"]`)).not.toBeNull();
    expect(Array.from(header.querySelectorAll('.uic-page-header__actions button')).map((item) => item.textContent)).toEqual([
      t('en', 'models.library.add'),
      t('en', 'models.library.rescan'),
      'Refresh server state',
    ]);
    // The list page has no subtitle: the sticky top holds the one summary line of counts.
    expect(host.querySelector('.ds-page-description')).toBeNull();
    expect(host.querySelector('.ds-banner')).toBeNull();
    await click('models-rescan');
    const actionError = requireValue(host.querySelector<HTMLElement>('[data-testid="models-action-error"]'));
    expect(actionError.matches('.models-top .ds-banner[role="alert"]')).toBe(true);
    expect(actionError.textContent).toContain(t('en', 'models.library.error'));
    // The server's own message is not user copy: it sits in the closed Details disclosure.
    const reason = requireValue(actionError.querySelector<HTMLElement>('.models-error-details'));
    expect(reason.querySelector(':scope > button')?.getAttribute('aria-expanded')).toBe('false');
    expect(reason.querySelector('p')?.textContent).toBe('catalog refresh already running');
    const retry = requireValue(actionError.querySelector<HTMLButtonElement>('.models-error-actions > button'));
    expect(retry.textContent).toBe('Refresh server state');
    await act(async () => retry.click());
    expect(actions.refresh).toHaveBeenCalledOnce();
    expect(host.querySelector('[data-testid="models-action-error"]')).toBeNull();
    state = { ...state, connection: 'stale', error: { code: 'stale', message: 'server restarted', retryable: true } };
    render();
    const stale = requireValue(host.querySelector<HTMLElement>('[data-testid="connection-error-title"]'));
    expect(stale.matches('.models-top .ds-banner[role="alert"]')).toBe(true);
    expect(stale.textContent).toContain(t('en', 'models.library.stale'));
    expect(stale.querySelector('.models-error-details p')?.textContent).toBe('server restarted');
    expect(isDisabled(button('models-rescan'))).toBe(true);
    await act(async () => requireValue(stale.querySelector<HTMLButtonElement>('.models-error-actions > button')).click());
    expect(actions.refresh).toHaveBeenCalledTimes(2);
    expect(host.querySelectorAll('.ds-banner')).toHaveLength(1);
  });
  it('sums the list in one line under it: models and their size on disk', () => {
    const running = { ...model(), identity: { ...model().identity, id: 'id_running', display_name: 'running-one' }, lifecycle: { ...model().lifecycle, state: 'ready' as const }, metadata: { ...model().metadata, disk_bytes: 2048 } };
    state = { ...state, catalog: [{ ...model(), metadata: { ...model().metadata, disk_bytes: 1024 } }, running] };
    render();
    const summary = requireValue(host.querySelector<HTMLElement>('[data-testid="models-summary"]'));
    expect(summary.getAttribute('aria-label')).toBe(t('en', 'models.summary.label'));
    expect(summary.textContent).toBe('2 models3 KiB on disk');
    expect(summary.parentElement?.classList.contains('models-foot')).toBe(true);
    // How many run is the count on the Running chip.
    const states = [...host.querySelectorAll('[data-testid="models-filter-status"] .ds-chip')].map((chip) => chip.getAttribute('aria-label'));
    expect(states).toContain('Running 1');
    // One page has no pager.
    expect(host.querySelector('.models-pagination')).toBeNull();
    state = { ...state, catalog: [model()] };
    render();
    expect(host.querySelector('[data-testid="models-summary"]')?.textContent).toContain('1 model');
  });
  it('keeps rescan and lifecycle read-only in single-model mode', async () => {
    if (!state.bootstrap) throw new Error('Missing fixture');
    state = {
      ...state,
      bootstrap: {
        ...state.bootstrap,
        server: { ...state.bootstrap.server, mode: 'single_model' },
        actions: {
          load: { state: 'read_only', reason: 'single-model' },
          unload: { state: 'read_only', reason: 'single-model' },
          cache_delete: { state: 'read_only', reason: 'single-model' },
          download: { state: 'read_only', reason: 'single-model' },
        },
      },
    };
    render();
    await openDetails();
    expect(isDisabled(button('models-rescan'))).toBe(true);
    expect(isDisabled(button('models-load'))).toBe(true);
    expect(isDisabled(button('models-add'))).toBe(true);
  });
});

describe('reviewed destructive identity fences', () => {
  it('requires the exact cache ID rather than a duplicate display name or another entry ID', async () => {
    const duplicate = { ...model(), identity: { ...model().identity, id: `mdl_${'d'.repeat(43)}` } };
    state = { ...state, catalog: [model(), duplicate] }; render();
    await openDetails();
    await click('models-delete');
    expect(host.querySelector('[data-testid="models-confirm"]')?.textContent).toContain(model().identity.id);
    await input('models-confirm-name', model().identity.display_name);
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    await input('models-confirm-name', duplicate.identity.id);
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    await input('models-confirm-name', model().identity.id);
    await click('models-confirm-submit');
    expect(actions.removeModel).toHaveBeenCalledWith(expect.objectContaining({ model_id: model().identity.id, expected_revision: 4 }));
  });

  it('rejects a selected eviction victim whose revision changes while still ready and idle', async () => {
    const idle = { ...model(), identity: { ...model().identity, id: 'idle-target' }, lifecycle: { ...model().lifecycle, state: 'ready' as const } };
    state = { ...state, catalog: [model(), idle] };
    actions.loadModel.mockRejectedValueOnce(new WebUiHttpError(409, { request_id: 'req_full', error: { code: 'conflict', message: 'capacity full', retryable: false } }));
    render(); await openDetails(); await click('models-load');
    await chooseOption(requireValue(host.querySelector('[data-testid="models-eviction-target"]')), idle.identity.display_name);
    expect(isDisabled(button('models-confirm-submit'))).toBe(false);
    state = { ...state, catalog: [model(), { ...idle, identity: { ...idle.identity, revision: idle.identity.revision + 1 } }] }; render();
    expect(isDisabled(button('models-confirm-submit'))).toBe(true);
    await click('models-confirm-submit');
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
  });
});

describe('library row activation', () => {
  const entries = ['alpha', 'bravo', 'charlie'].map((name, index) => ({
    ...model(),
    identity: { ...model().identity, id: `mdl_row_${index}`, display_name: `row-${name}` },
  }));
  const rowCell = (row: number, column: number): HTMLElement =>
    requireValue(host.querySelectorAll('[data-testid="models-table"] tbody tr')[row]?.querySelectorAll<HTMLElement>('td')[column] ?? null);

  it('opens the detail dialog from a non-name cell without loading, exactly once per click', async () => {
    state = { ...state, catalog: entries, selectedModelId: null };
    render();
    await act(async () => rowCell(1, 1).click());
    expect(actions.selectModel.mock.calls).toEqual([[entries[1].identity.id]]);
    await act(async () => rowCell(2, 2).click());
    expect(actions.selectModel.mock.calls).toEqual([[entries[1].identity.id], [entries[2].identity.id]]);
    expect(actions.loadModel).not.toHaveBeenCalled();
  });

  it('keeps the name button a single activation, including for a busy entry', async () => {
    const busy = { ...entries[0], lifecycle: { ...entries[0].lifecycle, state: 'loading' as const, busy: true } };
    state = { ...state, catalog: [busy, entries[1]], selectedModelId: null };
    render();
    const name = requireValue(host.querySelector<HTMLButtonElement>(`[aria-label="Inspect ${isolate(busy.identity.display_name)}"]`));
    expect(isDisabled(name)).toBe(false);
    await act(async () => name.click());
    expect(actions.selectModel.mock.calls).toEqual([[busy.identity.id]]);
    await act(async () => rowCell(0, 3).click());
    expect(actions.selectModel.mock.calls).toEqual([[busy.identity.id], [busy.identity.id]]);
    expect(actions.loadModel).not.toHaveBeenCalled();
  });

  it('treats re-selecting the already-selected row as a no-op, but still opens a different row', async () => {
    state = { ...state, catalog: entries, selectedModelId: entries[0].identity.id };
    render();
    await act(async () => rowCell(0, 1).click());
    expect(actions.selectModel).not.toHaveBeenCalled();
    const name = requireValue(host.querySelector<HTMLButtonElement>(`[aria-label="Inspect ${isolate(entries[0].identity.display_name)}"]`));
    await act(async () => name.click());
    expect(actions.selectModel).not.toHaveBeenCalled();
    await act(async () => rowCell(1, 1).click());
    expect(actions.selectModel.mock.calls).toEqual([[entries[1].identity.id]]);
  });
});

// #1918: the row is the unit of work.
describe('library row actions', () => {
  const ready = (entry = model()) => ({
    ...entry,
    lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false },
    capabilities: [{ task: 'chat' as const, phase: 'provider_ready' as const, available: true, reason: null }],
  });
  const row = (name: string): HTMLTableRowElement =>
    requireValue(
      [...host.querySelectorAll<HTMLTableRowElement>('[data-testid="models-table"] tbody tr')].find(
        (item) => item.querySelector('.truncate')?.textContent === name,
      ) ?? null,
    );
  const inRow = (name: string, id: string): HTMLButtonElement | null => row(name).querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

  it('loads, opens Chat and unloads from the row, without selecting or opening the detail dialog first', async () => {
    const other = { ...model(), identity: { ...model().identity, id: `mdl_${'e'.repeat(43)}`, display_name: 'bravo' } };
    state = { ...state, catalog: [model(), other], selectedModelId: null };
    render();
    expect(detail()).toBeNull();
    expect(rowMenuItem(row('bravo'), 'models-row-chat')).toBeNull();
    await act(async () => inRow('bravo', 'models-row-load')?.click());
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
    expect(actions.loadModel.mock.calls[0][0]).toMatchObject({ action: 'load', model_id: other.identity.id, expected_revision: 4 });
    expect(actions.selectModel).not.toHaveBeenCalled();
    state = { ...state, catalog: [model(), ready(other)] };
    render();
    expect(inRow('bravo', 'models-row-load')).toBeNull();
    // Use in Chat is in the row's overflow menu, which the trigger names after the model.
    expect(rowMenuItem(row('bravo'), 'models-row-chat')?.textContent).toBe(t('en', 'models.library.chat'));
    expect(inRow('bravo', 'models-row-more')?.getAttribute('aria-label')).toBe(t('en', 'models.library.more_named', { name: isolate('bravo') }));
    expect(inRow('bravo', 'models-row-unload')?.textContent).toBe(t('en', 'common.stop'));
    await act(async () => inRow('bravo', 'models-row-unload')?.click());
    expect(actions.unloadModel).not.toHaveBeenCalled();
    await click('models-confirm-submit');
    expect(actions.unloadModel).toHaveBeenCalledWith(expect.objectContaining({ action: 'unload', model_id: other.identity.id }));
    window.location.hash = '';
    await act(async () => rowMenuItem(row('bravo'), 'models-row-chat')?.click());
    expect(actions.selectModel).toHaveBeenCalledWith(other.identity.id);
    expect(window.location.hash).toBe('#chat');
    expect(detail()).toBeNull();
  });

  it('says in the Stop dialog what is left to finish, only while something is, and the name once', async () => {
    const dialog = (): string => document.querySelector('[data-testid="models-confirm"] .models-wrap')?.textContent ?? '';
    const running = (activeRequests: number): ReturnType<typeof model> => { const entry = ready(model()); return { ...entry, lifecycle: { ...entry.lifecycle, active_requests: activeRequests } }; };
    state = { ...state, catalog: [running(0)], selectedModelId: null };
    render();
    await act(async () => inRow('alpha', 'models-row-unload')?.click());
    expect(dialog()).toBe(t('en', 'models.library.unload_body'));
    const cancel = [...document.querySelectorAll<HTMLButtonElement>('[data-testid="models-confirm"] button')].find((item) => item.textContent === t('en', 'models.library.cancel'));
    await act(async () => cancel?.click());
    state = { ...state, catalog: [running(3)] };
    render();
    await act(async () => inRow('alpha', 'models-row-unload')?.click());
    expect(dialog()).toBe(`${t('en', 'models.library.unload_active', { count: '3' })} ${t('en', 'models.library.unload_body')}`);
  });

  it('keeps a loading row in place with Load disabled, and hides lifecycle controls in single-model mode', () => {
    const loading = { ...model(), lifecycle: { ...model().lifecycle, state: 'loading' as const, busy: true } };
    state = { ...state, catalog: [loading], selectedModelId: null };
    render();
    // Preparing holds the Run slot, disabled, so a starting model cannot be submitted twice.
    expect(inRow('alpha', 'models-row-load')?.matches(DISABLED)).toBe(true);
    expect(inRow('alpha', 'models-row-load')?.textContent).toContain(t('en', 'status.model.preparing'));
    expect(inRow('alpha', 'models-row-load')?.getAttribute('aria-label')).toBe(t('en', 'notice.model.preparing', { model: isolate('alpha') }));
    expect(rowMenuItem(row('alpha'), 'models-row-delete')?.getAttribute('aria-disabled')).toBe('true');
    // The State column says Preparing too, the word the pill and the status bar use for a starting model.
    expect(row('alpha').querySelector('.models-col-state')?.textContent).toBe(t('en', 'status.model.preparing'));
    if (!state.bootstrap) throw new Error('Missing fixture');
    state = { ...state, catalog: [model(), { ...ready(), identity: { ...model().identity, id: 'id_ready', display_name: 'ready-one' } }], bootstrap: { ...state.bootstrap, server: { ...state.bootstrap.server, mode: 'single_model' } } };
    render();
    for (const id of ['models-row-load', 'models-row-unload', 'models-row-delete']) expect(document.querySelector(`[data-testid="${id}"]`)).toBeNull();
    expect(rowMenuItem(row('ready-one'), 'models-row-chat')).not.toBeNull();
    // A row with nothing in its menu shows no ellipsis that would open empty.
    expect(inRow('alpha', 'models-row-more')).toBeNull();
    expect(host.querySelectorAll('[aria-label^="Inspect"]')).toHaveLength(2);
  });

  it('moves focus to the row\'s Load button once an Unload started from that row settles', async () => {
    state = { ...state, catalog: [ready()], selectedModelId: null };
    render();
    const unload = requireValue(inRow('alpha', 'models-row-unload'));
    act(() => unload.focus());
    await act(async () => unload.click());
    await click('models-confirm-submit');
    expect(actions.unloadModel).toHaveBeenCalledTimes(1);
    const inspect = requireValue(row('alpha').querySelector<HTMLButtonElement>('[aria-label^="Inspect"]'));
    expect(document.activeElement).toBe(inspect);
    state = { ...state, catalog: [{ ...ready(), lifecycle: { ...ready().lifecycle, state: 'draining' as const, busy: true } }] };
    render();
    expect(document.activeElement).toBe(inspect);
    state = { ...state, catalog: [{ ...model(), identity: { ...model().identity, revision: 6 } }] };
    render();
    expect(document.activeElement).toBe(inRow('alpha', 'models-row-load'));
  });

  it('keeps focus on a row Load that failed, and does not pull focus into that row once it is Ready later', async () => {
    state = { ...state, catalog: [model()], selectedModelId: null };
    render();
    actions.loadModel.mockRejectedValueOnce(new Error('load failed'));
    const load = requireValue(inRow('alpha', 'models-row-load'));
    act(() => load.focus());
    await act(async () => load.click());
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
    render();
    expect(document.activeElement).toBe(inRow('alpha', 'models-row-load'));
    // Ready through another path (another tab, the detail dialog): the failed intent must not fire.
    act(() => (document.activeElement as HTMLElement | null)?.blur());
    state = { ...state, catalog: [{ ...ready(), identity: { ...model().identity, revision: 6 } }] };
    render();
    expect(document.activeElement).not.toBe(inRow('alpha', 'models-row-unload'));
    expect(document.activeElement).toBe(document.body);
  });

  it('releases a Ready model without chat from its row: Unload, not a disabled Load', async () => {
    const embedding = { ...ready(), capabilities: [{ task: 'embedding' as const, phase: 'provider_ready' as const, available: true, reason: null }] };
    state = { ...state, catalog: [embedding], selectedModelId: null };
    render();
    expect(rowMenuItem(row('alpha'), 'models-row-chat')).toBeNull();
    expect(inRow('alpha', 'models-row-load')).toBeNull();
    const unload = requireValue(inRow('alpha', 'models-row-unload'));
    expect(isDisabled(unload)).toBe(false);
    expect(unload.getAttribute('aria-label')).toBe(t('en', 'models.library.unload_named', { name: isolate('alpha') }));
    await act(async () => unload.click());
    expect(host.querySelector('[data-testid="models-confirm"]')).not.toBeNull();
    expect(actions.unloadModel).not.toHaveBeenCalled();
    await click('models-confirm-submit');
    expect(actions.unloadModel).toHaveBeenCalledTimes(1);
    expect(actions.unloadModel).toHaveBeenCalledWith(expect.objectContaining({ action: 'unload', model_id: embedding.identity.id, expected_revision: 4 }));
  });

  it('moves focus to the row\'s Unload button once a Load of a model without chat started from that row is Ready', async () => {
    const embedding = { ...model(), capabilities: [{ task: 'embedding' as const, phase: 'pre_load' as const, available: true, reason: null }] };
    state = { ...state, catalog: [embedding], selectedModelId: null };
    render();
    const load = requireValue(inRow('alpha', 'models-row-load'));
    act(() => load.focus());
    await act(async () => load.click());
    expect(actions.loadModel).toHaveBeenCalledTimes(1);
    const inspect = requireValue(row('alpha').querySelector<HTMLButtonElement>('[aria-label^="Inspect"]'));
    state = { ...state, catalog: [{ ...embedding, identity: { ...embedding.identity, revision: 5 }, lifecycle: { ...embedding.lifecycle, state: 'loading' as const, busy: true } }] };
    render();
    expect(inRow('alpha', 'models-row-load')?.matches(DISABLED)).toBe(true);
    expect(document.activeElement).toBe(inspect);
    state = { ...state, catalog: [{ ...ready(embedding), identity: { ...embedding.identity, revision: 6 }, capabilities: [{ task: 'embedding' as const, phase: 'provider_ready' as const, available: true, reason: null }] }] };
    render();
    expect(rowMenuItem(row('alpha'), 'models-row-chat')).toBeNull();
    expect(document.activeElement).toBe(inRow('alpha', 'models-row-unload'));
  });

  it('sorts from the column headers inside the lifecycle pin, with unknown sizes last in both directions', async () => {
    const make = (name: string, bytes: number | null, lifecycle: 'ready' | 'unloaded' | 'loading') => ({
      ...(lifecycle === 'ready' ? ready() : model()),
      identity: { ...model().identity, id: `id_${name}`, display_name: name },
      metadata: { ...model().metadata, disk_bytes: bytes },
      ...(lifecycle === 'loading' ? { lifecycle: { ...model().lifecycle, state: 'loading' as const } } : {}),
    });
    state = {
      ...state,
      selectedModelId: null,
      catalog: [make('a-small', 10, 'unloaded'), make('b-unknown', null, 'unloaded'), make('c-big', 999, 'unloaded'), make('d-ready', 1, 'ready'), make('e-loading', 5, 'loading')],
    };
    render();
    const names = (): string[] => [...host.querySelectorAll('[data-testid="models-table"] tbody tr .truncate')].map((node) => node.textContent ?? '');
    const header = (id: string): HTMLElement => requireValue(host.querySelector<HTMLElement>(`[data-testid="models-table"] th.models-col-${id}`));
    // The header's sort control is the button inside it.
    const sortBy = (id: string): HTMLElement => requireValue(header(id).querySelector<HTMLElement>('button'));
    expect(names()).toEqual(['d-ready', 'e-loading', 'a-small', 'b-unknown', 'c-big']);
    expect(header('name').getAttribute('aria-sort')).toBe('ascending');
    await act(async () => sortBy('size').click());
    expect(header('size').getAttribute('aria-sort')).toBe('ascending');
    expect(names()).toEqual(['d-ready', 'e-loading', 'a-small', 'c-big', 'b-unknown']);
    await act(async () => sortBy('size').click());
    expect(names()).toEqual(['d-ready', 'e-loading', 'c-big', 'a-small', 'b-unknown']);
    // A third activation clears the table's sort; the library falls back to name order.
    await act(async () => sortBy('size').click());
    expect(header('name').getAttribute('aria-sort')).toBe('ascending');
    expect(names()).toEqual(['d-ready', 'e-loading', 'a-small', 'b-unknown', 'c-big']);
    // The separate Sort select is gone; the headers are the only sort control.
    expect(host.querySelectorAll('.models-toolbar .ds-common-select')).toHaveLength(0);
  });

  it('labels the source and task filters instead of printing enum values', async () => {
    const speech = { ...model(), identity: { ...model().identity, id: 'id_speech', display_name: 'speech', source: 'models_dir' as const }, capabilities: [{ task: 'audio_transcription' as const, phase: 'pre_load' as const, available: true, reason: null }] };
    state = { ...state, catalog: [model(), speech] };
    render();
    const chips = (filter: string): string[] => [...host.querySelectorAll(`[data-testid="models-filter-${filter}"] .ds-chip`)].map((chip) => chip.getAttribute('aria-label') ?? '');
    expect(chips('source')).toEqual([`${t('en', 'models.source.cache')} 1`, `${t('en', 'models.source.models_dir')} 1`]);
    expect(chips('task').join(' ')).toContain(t('en', 'models.task.audio_transcription'));
    expect(chips('task').join(' ')).not.toMatch(/audio_transcription|models_dir/);
    // Both models are stopped, so a state filter would change nothing and is not offered.
    expect(chips('status')).toEqual([]);
    // One task, but not every model has it: the chip leaves the model without one out.
    const chat = { ...model(), capabilities: model().capabilities.filter((cap) => cap.task === 'chat') };
    state = { ...state, catalog: [chat, { ...speech, capabilities: [] }] };
    render();
    expect(chips('task')).toEqual([`${t('en', 'models.task.chat')} 1`]);
    state = { ...state, catalog: [chat] };
    render();
    expect(chips('task')).toEqual([]);
  });

  it('filters by one chip at a time, counts what each would leave, and clears a chosen chip', async () => {
    const make = (name: string, state: 'ready' | 'unloaded', source: 'cache' | 'models_dir') => ({ ...model(), identity: { ...model().identity, id: `id_${name}`, display_name: name, source }, lifecycle: { ...model().lifecycle, state } });
    state = { ...state, selectedModelId: null, catalog: [make('a', 'ready', 'cache'), make('b', 'unloaded', 'cache'), make('c', 'unloaded', 'models_dir')] };
    render();
    const chip = (filter: string, value: string): HTMLButtonElement => requireValue(host.querySelector<HTMLButtonElement>(`[data-testid="models-filter-${filter}"] [data-value="${value}"]`));
    const names = (): string[] => [...host.querySelectorAll('[data-testid="models-table"] tbody tr .truncate')].map((node) => node.textContent ?? '');
    expect(chip('status', 'ready').closest('[role="group"]')?.getAttribute('aria-label')).toBe(t('en', 'models.library.status'));
    await act(async () => chip('source', 'cache').click());
    expect(names()).toEqual(['a', 'b']);
    expect(chip('source', 'cache').getAttribute('aria-pressed')).toBe('true');
    // The other groups count within the choice; the chosen group keeps counting its alternatives.
    expect(chip('status', 'unloaded').getAttribute('aria-label')).toBe(`${t('en', 'models.state.stopped')} 1`);
    expect(chip('source', 'models_dir').getAttribute('aria-label')).toBe(`${t('en', 'models.source.models_dir')} 1`);
    await act(async () => chip('source', 'models_dir').click());
    expect(names()).toEqual(['c']);
    await act(async () => chip('source', 'models_dir').click());
    expect(names()).toEqual(['a', 'b', 'c']);
  });

  it('falls back to the weight dtype in the Format column when no quantization is declared', () => {
    const dtypeOnly = { ...model(), identity: { ...model().identity, id: 'id_dtype', display_name: 'dtype-only' }, metadata: { ...model().metadata, quantization: null, dtype: 'bf16' } };
    const neither = { ...model(), identity: { ...model().identity, id: 'id_neither', display_name: 'neither' }, metadata: { ...model().metadata, quantization: null, dtype: null } };
    state = { ...state, catalog: [dtypeOnly, neither], selectedModelId: null };
    render();
    expect(row('dtype-only').querySelector('.models-col-quantization .ds-badge')?.textContent).toBe('bf16');
    expect(row('neither').querySelector('.models-col-quantization .ds-badge')?.textContent).toBe(t('en', 'models.library.unknown'));
  });

  it('shows download pseudo-rows for in-flight and failed downloads only, keyed apart from catalog rows', () => {
    const failed: Operation = { ...download, operation_id: 'op_failed', state: 'failed', cancellable: false, created_at: '2026-09-13T00:00:00Z', error: { code: 'unavailable', message: 'disk full', retryable: true } };
    const done: Operation = { ...download, operation_id: 'op_done', state: 'succeeded', cancellable: false, target: { target_kind: 'download', repo_id: 'owner/done', revision: null } };
    const loadOp: Operation = { ...download, operation_id: 'op_load', kind: 'model_load', state: 'succeeded', target: { target_kind: 'model', model_id: model().identity.id, requested_revision: 4 } };
    state = { ...state, operations: new Map([[download.operation_id, download], [failed.operation_id, failed], [done.operation_id, done], [loadOp.operation_id, loadOp]]) };
    render();
    const pseudo = [...host.querySelectorAll('[data-testid="models-operation"]')];
    expect(pseudo.map((node) => node.querySelector('.truncate')?.textContent)).toEqual(['owner/repo', 'owner/repo']);
    expect(host.querySelectorAll('[data-testid="models-table"] tbody tr')).toHaveLength(3);
    expect(host.textContent).toContain('disk full');
    expect(host.textContent).not.toContain('owner/done');
    expect(host.textContent).not.toMatch(/op_[a-z]/);
    expect(host.querySelector('.models-download-row')?.textContent).toContain(t('en', 'models.library.cancel_download'));
  });

  it('keeps the reconciliation notice above the table while a request outcome is unknown', () => {
    state = { ...state, pendingReconciliations: new Map([['idem', { kind: 'model-action' as const, idempotencyKey: 'idem', operationId: null, modelId: model().identity.id, createdAt: 1 }]]) };
    render();
    const pending = requireValue(host.querySelector('[data-testid="models-pending"]'));
    expect(pending.classList.contains('ds-notice')).toBe(true);
    expect(pending.textContent).toContain(t('en', 'models.library.pending'));
    expect(pending.compareDocumentPosition(requireValue(host.querySelector('[data-testid="models-table"]'))) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('isolates the model name inside dialog sentences so bidi controls cannot reorder them', async () => {
    const hostile = { ...model(), identity: { ...model().identity, display_name: 'evil‮ledom' } };
    state = { ...state, catalog: [hostile] };
    render();
    await act(async () => rowMenuItem(row('evil‮ledom'), 'models-row-delete')?.click());
    const body = host.querySelector('[data-testid="models-confirm"] p')?.textContent ?? '';
    expect(body).toContain('⁨evil‮ledom⁩');
    expect(body).toContain(t('en', 'models.source.cache'));
  });
});

// #1974: row labels, focus that follows a re-sorted row, view state across a remount, stable refs.
describe('library rows and view state', () => {
  const ready = (entry = model()) => ({
    ...entry,
    lifecycle: { ...entry.lifecycle, state: 'ready' as const, worker_exit_observed: false },
    capabilities: [{ task: 'chat' as const, phase: 'provider_ready' as const, available: true, reason: null }],
  });
  const named = (id: string, display_name: string) => ({ ...model(), identity: { ...model().identity, id, display_name } });
  const row = (name: string): HTMLTableRowElement =>
    requireValue([...host.querySelectorAll<HTMLTableRowElement>('[data-testid="models-table"] tbody tr')].find((item) => item.querySelector('.truncate')?.textContent === name) ?? null);
  const inRow = (name: string, id: string): HTMLButtonElement | null => row(name).querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);
  const pager = (): string => host.querySelector('.models-foot [role="status"]:not(button [role="status"])')?.textContent ?? '';

  it('isolates the model name in every row label and tooltip so bidi controls cannot reorder them', () => {
    const name = 'a‮b';
    state = { ...state, catalog: [named('mdl_bidi', name)], selectedModelId: null };
    render();
    const inspect = requireValue(row(name).querySelector<HTMLButtonElement>('[aria-label^="Inspect"]'));
    expect(inspect.getAttribute('aria-label')).toBe('Inspect ⁨a‮b⁩');
    expect(inspect.getAttribute('title')).toBe('Inspect ⁨a‮b⁩');
    expect(inRow(name, 'models-row-load')?.getAttribute('aria-label')).toBe(t('en', 'models.library.load_named', { name: '⁨a‮b⁩' }));
    expect(inRow(name, 'models-row-more')?.getAttribute('aria-label')).toBe(t('en', 'models.library.more_named', { name: '⁨a‮b⁩' }));
    expect(inRow(name, 'models-row-more')?.getAttribute('title')).toBe(t('en', 'models.library.more_named', { name: '⁨a‮b⁩' }));
  });

  it('follows a row Unload to the page the row re-sorts onto and focuses its Load there', async () => {
    const others = Array.from({ length: 29 }, (_, index) => named(`mdl_page_${index}`, `m-${String(index).padStart(2, '0')}`));
    const target = ready(named('mdl_page_ready', 'zz-ready'));
    state = { ...state, catalog: [...others, target], selectedModelId: null };
    render();
    expect(pager()).toBe(t('en', 'models.library.page', { page: '1', pages: '2', count: '30' }));
    // On screen the count is in the summary beside it, so the pager only says the page.
    expect(host.querySelector('.models-pagination > [aria-hidden="true"]')?.textContent).toBe('Page 1 of 2');
    const unload = requireValue(inRow('zz-ready', 'models-row-unload'));
    act(() => unload.focus());
    await act(async () => unload.click());
    await click('models-confirm-submit');
    expect(actions.unloadModel).toHaveBeenCalledTimes(1);
    // Unloaded, the row leaves the Ready pin at the top and sorts last by name: page 2.
    state = { ...state, catalog: [...others, { ...named('mdl_page_ready', 'zz-ready'), identity: { ...target.identity, revision: 6 } }] };
    render();
    expect(pager()).toBe(t('en', 'models.library.page', { page: '2', pages: '2', count: '30' }));
    expect(document.activeElement).toBe(inRow('zz-ready', 'models-row-load'));
  });

  it('does not turn the page back when the user pages away from a row whose action is still settling', async () => {
    const others = Array.from({ length: 29 }, (_, index) => named(`mdl_page_${index}`, `m-${String(index).padStart(2, '0')}`));
    const target = ready(named('mdl_page_ready', 'zz-ready'));
    state = { ...state, catalog: [...others, target], selectedModelId: null };
    render();
    const unload = requireValue(inRow('zz-ready', 'models-row-unload'));
    act(() => unload.focus());
    await act(async () => unload.click());
    await click('models-confirm-submit');
    // Still draining: the intent waits on the row's Inspect button.
    state = { ...state, catalog: [...others, { ...target, lifecycle: { ...target.lifecycle, state: 'draining' as const, busy: true } }] };
    render();
    // A pointer press that does not focus the button (Safari, Firefox on macOS; jsdom's click()):
    // focus falls to <body> when the row leaves the page, which alone must not bring the page back.
    const next = requireValue([...host.querySelectorAll<HTMLButtonElement>('.models-pagination button')].at(-1) ?? null);
    await act(async () => next.click());
    expect(pager()).toBe(t('en', 'models.library.page', { page: '2', pages: '2', count: '30' }));
    const previous = requireValue(host.querySelector<HTMLButtonElement>('.models-pagination button'));
    await act(async () => previous.click());
    await act(async () => next.click());
    expect(pager()).toBe(t('en', 'models.library.page', { page: '2', pages: '2', count: '30' }));
    // The user moved on: the settled row does not pull focus either.
    state = { ...state, catalog: [...others, { ...named('mdl_page_ready', 'zz-ready'), identity: { ...target.identity, revision: 6 } }] };
    render();
    expect(document.activeElement).not.toBe(inRow('zz-ready', 'models-row-load'));
  });

  it('keeps the search and sort across a remount, as a round trip through Chat does', async () => {
    state = { ...state, catalog: [named('mdl_kilo', 'kilo-x'), named('mdl_bravo', 'bravo')], selectedModelId: null };
    render();
    await input('models-search', 'kilo-');
    await act(async () => requireValue(host.querySelector<HTMLElement>('[data-testid="models-table"] th.models-col-size button')).click());
    act(() => root.unmount());
    root = createRoot(host);
    render();
    expect(host.querySelector<HTMLInputElement>('[data-testid="models-search"]')?.value).toBe('kilo-');
    expect(host.querySelector('[data-testid="models-table"] th.models-col-size')?.getAttribute('aria-sort')).toBe('ascending');
    expect([...host.querySelectorAll('[data-testid="models-table"] tbody tr .truncate')].map((node) => node.textContent)).toEqual(['kilo-x']);
  });

  it('starts from the default view on another server instance, and after a reset', async () => {
    state = { ...state, catalog: [named('mdl_kilo', 'kilo-x'), named('mdl_bravo', 'bravo')], selectedModelId: null };
    render();
    await input('models-search', 'kilo-');
    act(() => root.unmount());
    root = createRoot(host);
    // A restarted or different server: its catalog may lack a remembered source or task.
    state = { ...state, serverInstanceId: `${state.serverInstanceId ?? 'instance'}-restarted` };
    render();
    expect(host.querySelector<HTMLInputElement>('[data-testid="models-search"]')?.value).toBe('');
    expect(host.querySelectorAll('[data-testid="models-table"] tbody tr')).toHaveLength(2);
    await input('models-search', 'bravo');
    // Logout resets the view, so the next session in this tab does not inherit it.
    act(() => resetLibraryView());
    expect(host.querySelector<HTMLInputElement>('[data-testid="models-search"]')?.value).toBe('');
  });

  it('keeps every row control\'s callback ref across an unrelated re-render', () => {
    state = { ...state, catalog: [model(), ready(named('mdl_ready', 'ready-one'))], selectedModelId: null };
    render();
    // A new callback ref per render makes React detach the old one (a null call, which deletes
    // the control from the registry) and attach the new one on every render.
    const deleted = vi.spyOn(Map.prototype, 'delete');
    try {
      state = { ...state, lastUpdatedAt: 1 };
      render();
      expect(deleted.mock.calls.filter(([key]) => typeof key === 'string' && /:(inspect|load|chat|unload)$/.test(key))).toEqual([]);
    } finally {
      deleted.mockRestore();
    }
    expect(rowMenuItem(row('ready-one'), 'models-row-chat')).not.toBeNull();
  });
});

// #1918: internal identifiers and raw reasons are not user copy outside the Details disclosure.
describe('detail dialog Details disclosure', () => {
  it('names an oversized metadata file instead of calling the checkpoint incomplete or unsupported', async () => {
    const base = model();
    const tooLarge = 'metadata file is above the catalog limit';
    const refused = (over: { complete: boolean; architecture: boolean; reason?: string }): void => {
      state = snapshot({
        ...base,
        complete: over.complete,
        supported: false,
        metadata: {
          ...base.metadata,
          support: {
            ...base.metadata.support,
            complete: over.complete,
            reason: over.reason ?? tooLarge,
            architecturally_supported: over.architecture,
            architecturally_supported_reason: over.architecture ? null : tooLarge,
            metadata_too_large: true,
          },
        },
      });
    };
    const value = (label: Parameters<typeof t>[1]): string | null | undefined =>
      [...requireValue(detail()).querySelectorAll('dt')].find((node) => node.textContent === t('en', label))?.nextElementSibling?.textContent;

    // The index was refused: the files were not checked.
    refused({ complete: false, architecture: true });
    render();
    const row = requireValue(host.querySelector('tbody tr'));
    expect(row.textContent).toContain(t('en', 'models.library.flag_metadata_too_large'));
    expect(row.textContent).not.toContain(t('en', 'models.library.flag_incomplete'));
    await openDetails();
    expect(value('models.library.files')).toBe(t('en', 'models.library.metadata_too_large'));
    expect(value('models.library.support')).toBe(t('en', 'models.library.supported'));
    expect(isDisabled(button('models-load'))).toBe(true);

    // config.json was refused: the model is unknown, not unsupported.
    refused({ complete: true, architecture: false });
    render();
    expect(requireValue(host.querySelector('tbody tr')).textContent).not.toContain(t('en', 'models.library.flag_unsupported'));
    expect(value('models.library.files')).toBe(t('en', 'models.library.complete'));
    expect(value('models.library.support')).toBe(t('en', 'models.library.metadata_too_large'));
    expect(isDisabled(button('models-load'))).toBe(true);

    // The architecture depends on the refused index, as for Gemma 4: not unsupported either.
    refused({ complete: false, architecture: false });
    render();
    expect(value('models.library.support')).toBe(t('en', 'models.library.metadata_too_large'));

    // The registry lacks the architecture whatever the index says.
    refused({ complete: false, architecture: false, reason: 'architecture is not supported by the mlxcel registry' });
    render();
    expect(value('models.library.support')).toBe(t('en', 'models.library.unsupported'));
  });

  it('renders no opaque id, operation id or raw reason until Details is opened', async () => {
    const entry = model();
    const reasons = {
      support: 'support reason sentinel',
      arch: 'architecture reason sentinel',
      runnable: 'runnable reason sentinel',
      complete: 'complete reason sentinel',
      tested: 'tested reason sentinel',
      unknown: 'parameter count is not measured during metadata-only catalog scans',
      capability: 'capability reason sentinel',
      removal: 'removal reason sentinel',
      error: 'last error sentinel',
      action: 'bootstrap action reason sentinel',
    };
    const readyEntry = {
      ...entry,
      lifecycle: { ...entry.lifecycle, state: 'ready' as const, last_error: reasons.error },
      capabilities: [{ task: 'chat' as const, phase: 'provider_ready' as const, available: true, reason: reasons.capability }],
      removal: { eligible: false, reason: reasons.removal, instructions: 'removal instructions sentinel' },
      metadata: {
        ...entry.metadata,
        support: { ...entry.metadata.support, reason: reasons.support, architecturally_supported_reason: reasons.arch, runnable_on_backend_reason: reasons.runnable, complete_reason: reasons.complete, tested_checkpoint_reason: reasons.tested },
        unknown_reasons: { ...entry.metadata.unknown_reasons, parameter_count: reasons.unknown },
      },
    };
    const loadOp: Operation = { ...download, operation_id: 'op_model_load_000001', kind: 'model_load', state: 'succeeded', target: { target_kind: 'model', model_id: entry.identity.id, requested_revision: 4 } };
    const bootstrap = requireValue(state.bootstrap);
    state = {
      ...state,
      catalog: [readyEntry],
      operations: new Map([[loadOp.operation_id, loadOp]]),
      bootstrap: { ...bootstrap, actions: { ...bootstrap.actions, download: { state: 'disabled', reason: reasons.action, instructions: null } } },
    };
    render();
    const page = (): string => document.body.textContent ?? '';
    await openDetails();
    expect(detail()?.open).toBe(true);
    for (const value of [entry.identity.id, loadOp.operation_id, ...Object.values(reasons)]) expect(page()).not.toContain(value);
    // The Advanced tab holds the disclosure, still closed.
    await openTab('advanced');
    for (const value of [entry.identity.id, loadOp.operation_id, ...Object.values(reasons)]) expect(page()).not.toContain(value);
    expect(page()).not.toMatch(/mdl_|op_/);
    await act(async () => {
      requireValue(host.querySelector<HTMLElement>('[data-testid="models-details"] > button')).click();
      // The toggle event is queued as a task after the attribute flips.
      await new Promise((resolve) => window.setTimeout(resolve, 0));
    });
    expect(host.querySelector('[data-testid="models-details"] > button')?.getAttribute('aria-expanded')).toBe('true');
    for (const value of [entry.identity.id, ...Object.values(reasons)]) expect(page()).toContain(value);
    // Operation history belongs to Activity: the library never prints operation ids.
    expect(page()).not.toContain(loadOp.operation_id);
  });

  it('shows context only for the runtime revision that matches, and memory only when estimated', async () => {
    const entry = { ...model(), metadata: { ...model().metadata, memory_estimate_bytes: null } };
    const runtime = (revision: number): RuntimeSnapshot => ({ ...runtimeFixture, model_id: entry.identity.id, revision, settings: { ...runtimeFixture.settings, effective: { ctx_size: 40960 } } });
    state = { ...state, catalog: [entry], runtimes: new Map([[entry.identity.id, runtime(entry.identity.revision - 1)]]) };
    render();
    await openDetails();
    const overview = (): string => host.querySelector(`${DETAIL} .models-detail > .models-overview`)?.textContent ?? '';
    expect(overview()).not.toContain(t('en', 'models.library.context'));
    expect(overview()).not.toContain(t('en', 'models.library.memory'));
    state = { ...state, catalog: [{ ...entry, metadata: { ...entry.metadata, memory_estimate_bytes: 2048 } }], runtimes: new Map([[entry.identity.id, runtime(entry.identity.revision)]]) };
    render();
    expect(overview()).toContain(`${t('en', 'models.library.context')}40,960`);
    // After an unload the runtime keeps the revision and reports 0, which is not a context.
    const unloaded = runtime(entry.identity.revision);
    state = { ...state, runtimes: new Map([[entry.identity.id, { ...unloaded, settings: { ...unloaded.settings, effective: { ctx_size: 0 } } }]]) };
    render();
    expect(overview()).not.toContain(t('en', 'models.library.context'));
    expect(overview()).toContain(`${t('en', 'models.library.memory')}2 KiB`);
  });
});

describe('detail dialog', () => {
  it('opens from Inspect, never from a remembered selection, and closing keeps the selection', async () => {
    render();
    // A remembered selection: the row is marked, the dialog stays closed.
    expect(detail()).toBeNull();
    expect(host.querySelector('.models-selected')).not.toBeNull();
    await openDetails();
    expect(detail()?.open).toBe(true);
    expect(detail()?.getAttribute('data-size')).toBe('medium');
    expect(detail()?.querySelector('h2')?.textContent).toBe(model().identity.display_name);
    expect(actions.selectModel).not.toHaveBeenCalled();
    // No side column and nothing inert: the native modal dialog keeps the page behind it out of reach.
    expect(host.querySelector('aside, [inert]')).toBeNull();
    await act(async () => requireValue(detail()?.querySelector<HTMLButtonElement>('[data-testid="dialog-close"]') ?? null).click());
    expect(detail()).toBeNull();
    expect(actions.selectModel).not.toHaveBeenCalled();
  });
  it('opens on a request from the status bar or the command palette', async () => {
    render();
    expect(detail()).toBeNull();
    act(() => requestDetail());
    render();
    expect(detail()?.open).toBe(true);
  });
  it('groups the sections in Overview, Capabilities and Advanced tabs with the actions in the footer', async () => {
    render();
    await openDetails();
    const dialog = requireValue(detail());
    expect([...dialog.querySelectorAll('[role="tab"]')].map((tab) => tab.getAttribute('data-tab-value'))).toEqual(['overview', 'capabilities', 'advanced']);
    expect(dialog.querySelector('.models-overview')).not.toBeNull();
    await openTab('capabilities');
    expect(dialog.querySelector('.models-overview')).toBeNull();
    expect(dialog.querySelector('.models-capabilities')?.textContent).toContain(t('en', 'models.task.chat'));
    await openTab('advanced');
    expect(dialog.querySelector('[data-testid="models-details"]')).not.toBeNull();
    // The footer stays in place whichever tab is open.
    const footer = requireValue(dialog.querySelector('.ds-dialog__footer'));
    expect([...footer.querySelectorAll('button')].map((item) => item.dataset.testid)).toEqual(['models-use-chat', 'models-delete', 'models-load']);
    expect(footer.querySelector('.models-detail-actions')).not.toBeNull();
    expect(button('models-load').textContent).toBe(t('en', 'models.run'));
  });
  it('shows one Run / Preparing / Stop pill that follows the lifecycle, with the API names unchanged', async () => {
    render();
    await openDetails();
    expect(button('models-load').textContent).toBe('Run');
    await click('models-load');
    expect(actions.loadModel.mock.calls[0][0]).toMatchObject({ action: 'load', model_id: model().identity.id });
    state = { ...state, catalog: [{ ...model(), lifecycle: { ...model().lifecycle, state: 'loading' as const, busy: true } }] };
    render();
    expect(button('models-load').getAttribute('aria-label')).toBe('Preparing');
    expect(button('models-load').textContent).toContain('Preparing');
    expect(isDisabled(button('models-load'))).toBe(true);
    expect(host.querySelector('[data-testid="models-unload"]')).toBeNull();
    state = { ...state, catalog: [{ ...model(), lifecycle: { ...model().lifecycle, state: 'ready' as const } }] };
    render();
    expect(host.querySelector('[data-testid="models-load"]')).toBeNull();
    expect(button('models-unload').textContent).toBe('Stop');
    await click('models-unload');
    const confirmation = requireValue(host.querySelector('[data-testid="models-confirm"]'));
    expect(confirmation.getAttribute('data-size')).toBe('small');
    expect(confirmation.querySelector('h2')?.textContent).toBe(t('en', 'models.library.unload_named', { name: isolate(model().identity.display_name) }));
    expect(button('models-confirm-submit').textContent).toBe('Stop');
    await click('models-confirm-submit');
    expect(actions.unloadModel).toHaveBeenCalledWith(expect.objectContaining({ action: 'unload', model_id: model().identity.id }));
  });
  it('returns focus into the dialog when a confirmation opened from it closes', async () => {
    render();
    await openDetails();
    const remove = button('models-delete');
    act(() => remove.focus());
    await act(async () => remove.click());
    expect(host.querySelector('[data-testid="models-confirm"]')).not.toBeNull();
    // The confirmation goes away while focus is on <body> (jsdom does not move it), as an unmount does.
    act(() => (document.activeElement as HTMLElement | null)?.blur());
    await act(async () => requireValue([...host.querySelectorAll<HTMLButtonElement>('[data-testid="models-confirm"] .ds-dialog__footer button')][0] ?? null).click());
    await act(async () => { await new Promise((resolve) => window.setTimeout(resolve, 0)); });
    expect(host.querySelector('[data-testid="models-confirm"]')).toBeNull();
    expect(document.activeElement).toBe(button('models-delete'));
  });
});
