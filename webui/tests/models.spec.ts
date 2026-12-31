// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { expect, test, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import { expectAxeClean, expectSafeLayout } from './browser-assertions';
import { revealHeaderActions } from './browser-fixtures';
import { horizontalOverflow } from './ui-common-helpers';
import { model, runtime, bootstrap, loadValidator } from './models-fixtures';
import type { CatalogEntry, ModelActionRequest, Operation } from '../src/api/types';
import { isolate } from '../src/features/models/labels';

// Deterministic API composition tests; these do not claim real download/inference acceptance.
async function installLibrary(page: Page, initial: CatalogEntry[] = []) {
  const { validateAgainstSchema } = await loadValidator();
  let entries = initial;
  let sequence = 10;
  let operation: Operation | null = null;
  const posts: { path: string; body: Record<string, unknown> }[] = [];
  const makeOperation = (kind: Operation['kind'], target: Operation['target']): Operation => ({
    operation_id: `op_${++sequence}`,
    kind,
    target,
    state: 'running',
    created_at: '2026-09-14T00:00:00Z',
    updated_at: '2026-09-14T00:00:00Z',
    idempotency_scope: 'server_instance',
    progress: { completed_bytes: 0, total_bytes: null, indeterminate: true },
    result: null,
    error: null,
    cancellable: kind === 'download',
    cancel_reason: null,
  });
  await page.route('**/ui-api/v1/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const json = (body: unknown, status = 200) => {
      const schema =
        status >= 400
          ? 'ErrorEnvelope'
          : request.method() === 'POST'
            ? 'OperationAccepted'
            : path.endsWith('/bootstrap')
              ? 'BootstrapResponse'
              : path.endsWith('/catalog')
                ? 'CatalogListResponse'
                : path.endsWith('/operations')
                  ? 'OperationsListResponse'
                  : 'RuntimeSnapshot';
      validateAgainstSchema(schema, body);
      return route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
    };
    if (request.method() === 'POST') {
      const body = request.postDataJSON() as Record<string, unknown>;
      posts.push({ path, body });
      if (path.endsWith('/downloads'))
        operation = makeOperation('download', {
          target_kind: 'download',
          repo_id: String(body.repo_id),
          revision: null,
        });
      else if (path.endsWith('/model-actions')) {
        const action = body as unknown as ModelActionRequest;
        operation = makeOperation(action.action === 'load' ? 'model_load' : 'model_unload', {
          target_kind: 'model',
          model_id: action.model_id,
          requested_revision: action.expected_revision,
        });
        entries = entries.map((entry) =>
          entry.identity.id === action.model_id
            ? {
                ...entry,
                identity: { ...entry.identity, revision: entry.identity.revision + 1 },
                lifecycle: { ...entry.lifecycle, state: action.action === 'load' ? 'loading' : 'draining', busy: true },
              }
            : entry,
        );
      } else if (path.endsWith('/model-removals')) {
        operation = makeOperation('model_removal', {
          target_kind: 'model',
          model_id: String(body.model_id),
          requested_revision: Number(body.expected_revision),
        });
      } else if (path.endsWith('/cancel') && operation)
        operation = { ...operation, state: 'cancelling', cancellable: false };
      else if (path.endsWith('/refresh'))
        operation = makeOperation('catalog_refresh', { target_kind: 'catalog', scope: 'full' });
      if (!operation)
        return json(
          {
            error: { code: 'invalid_request', message: 'Unexpected POST', retryable: false },
            request_id: 'req_unknown',
          },
          400,
        );
      return json({ operation_id: operation.operation_id, state: operation.state, idempotent_replay: false }, 202);
    }
    if (path.endsWith('/bootstrap')) return json(bootstrap);
    if (path.endsWith('/catalog'))
      return json({
        schema_version: 'webui.ui-api.v1',
        items: entries,
        pagination: { limit: 200, next_cursor: null, total_known: entries.length },
        server_instance_id: bootstrap.server.server_instance_id,
        snapshot_sequence: sequence,
      });
    if (path.endsWith('/operations'))
      return json({
        items: operation ? [operation] : [],
        pagination: { limit: 200, next_cursor: null, total_known: operation ? 1 : 0 },
        server_instance_id: bootstrap.server.server_instance_id,
        snapshot_sequence: sequence,
      });
    if (path.endsWith('/runtime')) {
      const entry = entries.find((item) => item.identity.id === url.searchParams.get('model_id'));
      if (!entry)
        return json(
          {
            error: { code: 'not_found', message: 'Selected model no longer exists', retryable: false },
            request_id: 'req_removed',
          },
          404,
        );
      return json(runtime(entry, sequence));
    }
    // Shared SSE parser consumes this mock transport sentinel before UiEvent JSON validation.
    if (path.endsWith('/events'))
      return route.fulfill({ status: 200, contentType: 'text/event-stream', body: 'data: [DONE]\n\n' });
    return json(
      { error: { code: 'not_found', message: 'Unknown operation', retryable: false }, request_id: 'req_missing' },
      404,
    );
  });
  return {
    posts,
    finish: (kind: 'download' | 'load' | 'unload' | 'delete') => {
      if (!operation) throw new Error('No accepted operation');
      sequence += 1;
      if (kind === 'download') entries = [model()];
      else if (kind === 'delete') entries = [];
      else
        entries = entries.map((entry) => ({
          ...entry,
          identity: { ...entry.identity, revision: entry.identity.revision + 1 },
          lifecycle: {
            ...entry.lifecycle,
            state: kind === 'load' ? 'ready' : 'unloaded',
            busy: false,
            worker_exit_observed: kind === 'unload',
          },
          capabilities: [
            { task: 'chat', phase: kind === 'load' ? 'provider_ready' : 'pre_load', available: true, reason: null },
          ],
        }));
      operation = { ...operation, state: 'succeeded', cancellable: false };
    },
  };
}
async function login(page: Page): Promise<void> {
  await page.goto('/#models');
  await page.getByLabel('Session key').fill('fixture-session-key');
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
  await expect(page.getByTestId('models-table')).toBeVisible();
}
// The library's header actions sit in the shell header, or in its overflow menu when the header is too narrow for them.
async function refresh(page: Page): Promise<void> {
  await revealHeaderActions(page);
  await page.getByRole('button', { name: 'Refresh server state', exact: true }).first().click();
}
async function openAddModel(page: Page): Promise<void> {
  await revealHeaderActions(page);
  await page.getByTestId('models-add').click();
}
// The detail dialog is modal: the page behind it (the header's Refresh included) is out of reach
// until it closes.
const detail = (page: Page) => page.getByTestId('models-inspector-drawer');
async function inspect(page: Page, name: string): Promise<void> {
  await page.getByRole('button', { name: `Inspect ${isolate(name)}`, exact: true }).click();
  await expect(detail(page)).toBeVisible();
}
async function closeDetail(page: Page): Promise<void> {
  await detail(page).getByTestId('dialog-close').click();
  await expect(detail(page)).toHaveCount(0);
}
// A row's overflow menu: Use in Chat, Run with eviction and Delete live there.
async function rowMenu(page: Page, row: ReturnType<Page['locator']>, item: string): Promise<void> {
  await row.getByTestId('models-row-more').click();
  await page.getByRole('menuitem', { name: item, exact: true }).click();
}

test('library journey observes operations before load/chat/unload/cache removal', async ({ page }) => {
  const api = await installLibrary(page);
  await login(page);
  await expect(page.getByTestId('models-empty')).toBeVisible();
  // While the library is empty its empty state owns Add model.
  await expect(page.getByTestId('models-empty').getByTestId('models-add')).toBeVisible();
  await openAddModel(page);
  await page.getByTestId('models-repo').fill('mlx-community/SmolLM-135M-Instruct-4bit');
  await expect(page.getByTestId('models-download-submit')).toBeDisabled();
  await page.getByTestId('models-public-repo').check();
  await page.getByTestId('models-download-submit').click();
  await expect.poll(() => api.posts.length).toBe(1);
  await refresh(page);
  await expect(page.getByRole('progressbar')).not.toHaveAttribute('aria-valuenow');
  api.finish('download');
  await refresh(page);
  const name = model().identity.display_name;
  await inspect(page, name);
  await expect(page.getByTestId('models-load')).toBeEnabled();
  await expect(page.getByTestId('models-load')).toHaveText('Run');
  await page.getByTestId('models-load').click();
  await expect.poll(() => api.posts.length).toBe(2);
  await closeDetail(page);
  await refresh(page);
  // Starting: the row's pill reads Preparing, and the dialog's Use in Chat waits for it.
  await expect(page.getByTestId('models-row-load')).toHaveAccessibleName(/^Preparing/);
  await expect(page.getByTestId('models-row-load')).toBeDisabled();
  await inspect(page, name);
  await expect(page.getByTestId('models-load')).toHaveAccessibleName(/^Preparing/);
  await expect(page.getByTestId('models-use-chat')).toBeDisabled();
  await closeDetail(page);
  api.finish('load');
  await refresh(page);
  await inspect(page, name);
  await expect(page.getByTestId('models-use-chat')).toBeEnabled();
  await page.getByTestId('models-use-chat').click();
  await expect(page).toHaveURL(/#chat$/);
  await page.getByRole('link', { name: 'Models', exact: true }).first().click();
  await inspect(page, name);
  await expect(page.getByTestId('models-unload')).toHaveText('Stop');
  await page.getByTestId('models-unload').click();
  await expect(page.getByTestId('models-confirm')).toContainText('The files stay on disk.');
  await page.getByTestId('models-confirm-submit').click();
  await expect.poll(() => api.posts.length).toBe(3);
  api.finish('unload');
  await closeDetail(page);
  await refresh(page);
  await inspect(page, name);
  await expect(page.getByTestId('models-delete')).toBeEnabled();
  await page.getByTestId('models-delete').click();
  await page.getByTestId('models-confirm-name').fill(model().identity.id);
  await page.getByTestId('models-confirm-submit').click();
  await expect.poll(() => api.posts.length).toBe(4);
  api.finish('delete');
  await refresh(page);
  await expect(page.getByTestId('models-empty')).toBeVisible();
  await expect(page.getByTestId('models-pending')).toHaveCount(0);
  await expect(page.getByTestId('connection-error-title')).toHaveCount(0);
  expect(api.posts.map((item) => item.path)).toEqual([
    '/ui-api/v1/downloads',
    '/ui-api/v1/model-actions',
    '/ui-api/v1/model-actions',
    '/ui-api/v1/model-removals',
  ]);
});

for (const variant of [
  { width: 1440, theme: 'light' },
  { width: 390, theme: 'dark' },
]) {
  test(`Models ${variant.width} ${variant.theme}: bounded inventory, keyboard inspection, no search POST, a11y`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: variant.width, height: 900 });
    await page.addInitScript(
      (theme) =>
        localStorage.setItem(
          'mlxcel.webui.appearance',
          JSON.stringify({ theme, material: 'opaque', locale: 'en', reduceMotion: true }),
        ),
      variant.theme,
    );
    const entries = Array.from({ length: 120 }, (_, index) => ({
      ...model(),
      identity: {
        ...model().identity,
        id: `mdl_${String(index).padStart(43, '0')}`,
        display_name: `긴-체크포인트-模型-${index}-long_readable_identity_without_truncating_meaning`,
      },
    }));
    const api = await installLibrary(page, entries);
    await login(page);
    await expect(page.locator('[data-testid="models-table"] tbody tr')).toHaveCount(25);
    const inspectButton = page.getByRole('button', { name: /^Inspect / }).first();
    await inspectButton.focus();
    await page.keyboard.press('Enter');
    // At every width the details are a modal dialog titled with the model's name, closed with Escape.
    const dialog = page.getByRole('dialog', { name: /-0-long_readable/ });
    await expect(dialog).toBeVisible();
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    await expect(inspectButton).toBeFocused();
    // The row's overflow menu, open: anchored in the top layer, CSP-safe, inside the viewport.
    const firstRow = page.locator('[data-testid="models-table"] tbody tr').first();
    await firstRow.getByTestId('models-row-more').click();
    const menu = page.getByRole('menu');
    await expect(menu).toBeVisible();
    await expect(menu.getByRole('menuitem', { name: 'Delete', exact: true })).toBeVisible();
    const box = await menu.boundingBox();
    expect((box?.x ?? -1) >= 0 && (box?.x ?? 0) + (box?.width ?? 0) <= variant.width).toBe(true);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await expectSafeLayout(page);
    await expectAxeClean(page);
    await page.keyboard.press('Escape');
    await expect(menu).toBeHidden();
    await expect(firstRow.getByTestId('models-row-more')).toBeFocused();
    await page.getByTestId('models-search').fill('模型-119');
    await expect(page.locator('[data-testid="models-table"] tbody tr')).toHaveCount(1);
    expect(api.posts).toEqual([]);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  });
}

// Whole-row activation: a user who never finds the Inspect button still reaches the inspector.
test.describe('Models row activation', () => {
  const entries = (): CatalogEntry[] =>
    ['alpha', 'bravo', 'charlie'].map((name, index) => ({
      ...model(),
      identity: {
        ...model().identity,
        id: `mdl_${String(index + 1).padStart(43, '0')}`,
        display_name: `row-${name}-checkpoint`,
      },
    }));
  const bodyRows = (page: Page) => page.locator('[data-testid="models-table"] tbody tr');
  // State stays visible at every width the list reaches here, including beside the inspector pane.
  const stateCell = (page: Page, index: number) => bodyRows(page).nth(index).locator('td.models-col-state');
  const inspector = (page: Page) => detail(page);
  const inspected = (page: Page) => inspector(page).getByRole('heading', { level: 2 });
  const inspectButton = (page: Page, entry: CatalogEntry) =>
    page.getByRole('button', { name: `Inspect ${isolate(entry.identity.display_name)}`, exact: true });

  test('clicking a non-name cell opens that entry and reaches Run, Use in Chat and Stop', async ({ page }) => {
    const catalog = entries();
    const api = await installLibrary(page, catalog);
    await login(page);
    await expect(bodyRows(page)).toHaveCount(3);
    await expect(inspector(page)).toHaveCount(0);
    await stateCell(page, 1).click();
    await expect(inspector(page)).toBeVisible();
    await expect(inspected(page)).toHaveText(catalog[1].identity.display_name);
    await expect(bodyRows(page).nth(1)).toHaveClass(/models-selected/);
    await expect(bodyRows(page).nth(0)).not.toHaveClass(/models-selected/);
    expect(api.posts).toEqual([]);
    await page.keyboard.press('Escape');
    await expect(inspector(page)).toHaveCount(0);
    await bodyRows(page).nth(1).locator('td.models-col-name').click();
    await expect(inspected(page)).toHaveText(catalog[1].identity.display_name);
    expect(api.posts).toEqual([]);
    await page.getByTestId('models-load').click();
    await expect.poll(() => api.posts.length).toBe(1);
    expect(api.posts[0].body).toMatchObject({ action: 'load', model_id: catalog[1].identity.id });
    api.finish('load');
    await closeDetail(page);
    await refresh(page);
    await inspectButton(page, catalog[1]).click();
    await expect(page.getByTestId('models-use-chat')).toBeEnabled();
    await expect(page.getByTestId('models-unload')).toBeEnabled();
  });

  test('keyboard Tab walks each row\'s controls with the row outlined, and Space or Enter on Inspect opens it', async ({ page }) => {
    const catalog = entries();
    const api = await installLibrary(page, catalog);
    await login(page);
    const outline = (index: number) =>
      bodyRows(page)
        .nth(index)
        .evaluate((row) => {
          const style = window.getComputedStyle(row);
          return { style: style.outlineStyle, width: Number.parseFloat(style.outlineWidth) };
        });
    const row = (index: number) => bodyRows(page).nth(index);
    await inspectButton(page, catalog[0]).focus();
    // Row order: Run, Inspect, More actions; the next row begins with its Run.
    await page.keyboard.press('Tab');
    await expect(row(0).getByTestId('models-row-more')).toBeFocused();
    await page.keyboard.press('Tab');
    await expect(row(1).getByTestId('models-row-load')).toBeFocused();
    const focused = await outline(1);
    expect(focused.style).not.toBe('none');
    expect(focused.width).toBeGreaterThan(0);
    expect((await outline(0)).style).toBe('none');
    await page.keyboard.press('Tab');
    await expect(inspectButton(page, catalog[1])).toBeFocused();
    await page.keyboard.press('Space');
    await expect(inspected(page)).toHaveText(catalog[1].identity.display_name);
    // Escape closes the dialog and hands focus back to the Inspect button that opened it.
    await page.keyboard.press('Escape');
    await expect(inspectButton(page, catalog[1])).toBeFocused();
    await expect(inspector(page)).toHaveCount(0);
    for (let step = 0; step < 3; step += 1) await page.keyboard.press('Tab');
    await expect(inspectButton(page, catalog[2])).toBeFocused();
    expect((await outline(2)).style).not.toBe('none');
    await page.keyboard.press('Enter');
    await expect(inspected(page)).toHaveText(catalog[2].identity.display_name);
    await expect(bodyRows(page).nth(2)).toHaveClass(/models-selected/);
    expect(api.posts).toEqual([]);
  });

  test('dragging to select text inside a cell does not activate the row', async ({ page }) => {
    const catalog = entries();
    await installLibrary(page, catalog);
    await login(page);
    const name = bodyRows(page).nth(2).locator('td.models-col-name .truncate');
    await name.scrollIntoViewIfNeeded();
    const line = await name.evaluate((cell) => {
      const range = document.createRange();
      range.selectNodeContents(cell);
      const first = range.getClientRects()[0];
      return { left: first.left, right: first.right, middle: first.top + first.height / 2 };
    });
    await page.mouse.move(line.left + 1, line.middle);
    await page.mouse.down();
    await page.mouse.move(line.right - 1, line.middle, { steps: 8 });
    await page.mouse.up();
    expect((await page.evaluate(() => window.getSelection()?.toString() ?? '')).trim()).not.toBe('');
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await expect(inspector(page)).toHaveCount(0);
    await expect(bodyRows(page).nth(2)).not.toHaveClass(/models-selected/);
    // Control: with the selection gone, a click on the same point activates the row, so the drag did land inside it.
    await page.evaluate(() => window.getSelection()?.removeAllRanges());
    await page.mouse.click(line.left + 1, line.middle);
    await expect(inspected(page)).toHaveText(catalog[2].identity.display_name);
  });

  test('rows keep table semantics, each entry keeps one Inspect button, and the page stays axe clean', async ({ page }) => {
    const catalog = entries();
    await installLibrary(page, catalog);
    await login(page);
    for (let index = 0; index < catalog.length; index += 1) {
      expect(await bodyRows(page).nth(index).getAttribute('role')).toBeNull();
      expect(await bodyRows(page).nth(index).getAttribute('tabindex')).toBeNull();
    }
    await expect(page.getByTestId('models-table').getByRole('row')).toHaveCount(catalog.length + 1);
    await expect(page.getByTestId('models-table').getByRole('button', { name: /^Inspect / })).toHaveCount(catalog.length);
    for (const entry of catalog) {
      // The router-real harness locator form; it must resolve to exactly one element.
      const escaped = entry.identity.display_name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      await expect(page.getByRole('button', { name: new RegExp(`Inspect .*${escaped}`) })).toHaveCount(1);
    }
    await stateCell(page, 0).click();
    await expect(inspected(page)).toHaveText(catalog[0].identity.display_name);
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  });

  // Row activation makes a selected row routine, so its content must stay readable on the selection
  // fill in every theme, including high contrast, where the fill is 30 percent focus color.
  test('a selected row, and a hovered one, stay contrast-clean in every theme with and without high contrast', async ({ page }) => {
    const catalog = entries();
    await installLibrary(page, catalog);
    const failures: string[] = [];
    for (const themeFamily of ['mlxcel', 'glass'])
      for (const colorScheme of ['light', 'dark'])
        for (const highContrast of ['off', 'on']) {
          const appearance = { themeFamily, colorScheme, highContrast, material: 'opaque', locale: 'en', reduceMotion: true };
          // Store the appearance on the app origin, then boot a fresh document so it is read at startup.
          await page.goto('/#models');
          await page.evaluate((value) => localStorage.setItem('mlxcel.webui.appearance', value), JSON.stringify(appearance));
          await page.goto('about:blank');
          await login(page);
          await expect(page.locator('html')).toHaveAttribute('data-theme-family', themeFamily);
          await expect(page.locator('html')).toHaveAttribute('data-theme', colorScheme);
          await stateCell(page, 0).click();
          await expect(bodyRows(page).nth(0)).toHaveClass(/models-selected/);
          // The row stays selected once its detail dialog closes; the hover needs the page live again.
          await page.keyboard.press('Escape');
          await expect(inspector(page)).toHaveCount(0);
          await stateCell(page, 1).hover();
          const results = await new AxeBuilder({ page }).include('[data-testid="models-table"]').withRules(['color-contrast']).analyze();
          for (const violation of results.violations)
            for (const node of violation.nodes) failures.push(`${themeFamily}-${colorScheme} high-contrast ${highContrast}: ${node.target.join(' ')} ${node.failureSummary ?? ''}`);
        }
    expect(failures).toEqual([]);
  });
});

// #1918: the row is the unit of work. The primary path (load, chat, unload) never needs the inspector.
test.describe('Models row actions', () => {
  const catalog = (): CatalogEntry[] =>
    ['alpha', 'bravo', 'charlie'].map((name, index) => ({
      ...model(),
      identity: { ...model().identity, id: `mdl_${String(index + 1).padStart(43, '0')}`, display_name: `${name}-4bit` },
    }));
  const row = (page: Page, name: string) => page.locator('[data-testid="models-table"] tbody tr').filter({ has: page.getByTitle(name, { exact: true }) });

  test('Run, Use in Chat and Stop run from the row alone: its pill and its overflow menu', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const entries = catalog();
    const api = await installLibrary(page, entries);
    await login(page);
    const bravo = () => row(page, 'bravo-4bit');
    await bravo().getByTestId('models-row-load').click();
    await expect.poll(() => api.posts.length).toBe(1);
    expect(api.posts[0].body).toMatchObject({ action: 'load', model_id: entries[1].identity.id });
    // Nothing was selected: the detail dialog never opened on the way.
    await expect(detail(page)).toHaveCount(0);
    await refresh(page);
    await expect(bravo().getByTestId('models-row-load')).toBeDisabled();
    await expect(bravo().getByTestId('models-row-load')).toHaveAccessibleName(/^Preparing/);
    api.finish('load');
    await refresh(page);
    await expect(bravo().getByTestId('models-row-load')).toHaveCount(0);
    await expect(bravo().getByTestId('models-row-unload')).toHaveText('Stop');
    await expect(detail(page)).toHaveCount(0);
    await rowMenu(page, bravo(), 'Use in Chat');
    await expect(page).toHaveURL(/#chat$/);
    await page.getByRole('link', { name: 'Models', exact: true }).first().click();
    await bravo().getByTestId('models-row-unload').click();
    await expect(page.getByTestId('models-confirm')).toContainText('The files stay on disk.');
    await page.getByTestId('models-confirm-submit').click();
    await expect.poll(() => api.posts.length).toBe(2);
    expect(api.posts[1].body).toMatchObject({ action: 'unload', model_id: entries[1].identity.id });
    api.finish('unload');
    await refresh(page);
    await expect(bravo().getByTestId('models-row-load')).toBeEnabled();
    expect(api.posts.map((item) => item.path)).toEqual(['/ui-api/v1/model-actions', '/ui-api/v1/model-actions']);
  });

  test('at 1440x900 at least 12 two-line rows of a 120-entry library are in view without scrolling', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const entries = Array.from({ length: 120 }, (_, index) => ({
      ...model(),
      identity: {
        ...model().identity,
        id: `mdl_${String(index).padStart(43, '0')}`,
        display_name: `긴-체크포인트-模型-${index}-long_readable_identity_without_truncating_meaning`,
      },
    }));
    await installLibrary(page, entries);
    await login(page);
    await expect(page.locator('[data-testid="models-table"] tbody tr')).toHaveCount(25);
    // In view means above the status bar, which covers the window's last 32 px.
    const inView = await page.evaluate(() => {
      const floor = document.querySelector('[data-testid="status-bar"]')?.getBoundingClientRect().top ?? window.innerHeight;
      return [...document.querySelectorAll('[data-testid="models-table"] tbody tr')].filter((item) => {
        const rect = item.getBoundingClientRect();
        return rect.top >= 0 && rect.bottom <= floor;
      }).length;
    });
    expect(inView).toBeGreaterThanOrEqual(12);
    // The list page's top (search field, filter chips) stays in place while the main landmark scrolls the list.
    const top = page.locator('.models-top');
    await expect(page.getByTestId('models-summary')).toHaveText(/120 models/);
    const before = await top.boundingBox();
    await page.locator('[role="main"]').evaluate((main) => { main.scrollTop = 600; });
    await expect.poll(() => page.locator('[role="main"]').evaluate((main) => main.scrollTop)).toBeGreaterThan(0);
    const after = await top.boundingBox();
    const mainTop = await page.locator('[role="main"]').evaluate((main) => main.getBoundingClientRect().top);
    expect(after?.y ?? -1).toBeGreaterThanOrEqual(mainTop - 1);
    expect(after?.y ?? 0).toBeLessThanOrEqual((before?.y ?? 0) + 1);
    await expect(page.getByTestId('models-search')).toBeInViewport();
    // A long name stays one line: truncated, with the full name in its title and the Inspect button's name.
    const name = page.locator('[data-testid="models-table"] tbody tr').first().locator('.truncate');
    await expect(name).toHaveAttribute('title', entries[0].identity.display_name);
    expect(await name.evaluate((element) => element.scrollWidth > element.clientWidth)).toBe(true);
  });

  test('at 390 px a confirmation opened from the detail dialog returns focus into the dialog', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const entries = catalog();
    entries[1] = {
      ...entries[1],
      lifecycle: { ...entries[1].lifecycle, state: 'ready' },
      capabilities: [{ task: 'chat', phase: 'provider_ready', available: true, reason: null }],
    };
    const api = await installLibrary(page, entries);
    await login(page);
    await inspect(page, 'alpha-4bit');
    const dialog = detail(page);
    await expect(dialog.getByRole('heading', { level: 2 })).toHaveText('alpha-4bit');
    // Native modal: a control behind the dialog cannot take focus, with no inert wrapper of our own.
    await expect(page.locator('[inert]')).toHaveCount(0);
    expect(await page.getByTestId('models-search').evaluate((element) => { (element as HTMLElement).focus(); return document.activeElement === element; })).toBe(false);
    await dialog.getByTestId('models-delete').click();
    await expect(page.getByTestId('models-confirm')).toBeVisible();
    await page.getByTestId('models-confirm').getByRole('button', { name: 'Cancel', exact: true }).click();
    await expect(page.getByTestId('models-confirm')).toHaveCount(0);
    await expect(dialog.getByTestId('models-delete')).toBeFocused();
    await closeDetail(page);
    // Closed, focus is back on the Inspect button that opened the dialog.
    await expect(page.getByRole('button', { name: `Inspect ${isolate('alpha-4bit')}`, exact: true })).toBeFocused();
    // A confirmed Stop disables the control that opened it; focus stays in the dialog, not on the page behind it.
    await inspect(page, 'bravo-4bit');
    await expect(dialog.getByRole('heading', { level: 2 })).toHaveText('bravo-4bit');
    await dialog.getByTestId('models-unload').click();
    await page.getByTestId('models-confirm-submit').click();
    await expect.poll(() => api.posts.length).toBe(1);
    await expect.poll(() => page.evaluate(() => Boolean(document.activeElement?.closest('[data-testid="models-inspector-drawer"]')))).toBe(true);
    await expectSafeLayout(page);
    await expectAxeClean(page);
  });

  test('at 390 px the detail dialog switches its tabs, Escape in a confirmation closes only the confirmation, and Tab stays in the dialog', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await installLibrary(page, catalog());
    await login(page);
    await inspect(page, 'alpha-4bit');
    const dialog = detail(page);
    const tabs = dialog.getByRole('tab');
    await expect(tabs).toHaveCount(3);
    for (const [index, name] of ['Overview', 'Capabilities', 'Advanced'].entries()) await expect(tabs.nth(index)).toHaveAccessibleName(name);
    await expect(dialog.getByRole('tab', { name: 'Overview', exact: true })).toHaveAttribute('aria-selected', 'true');
    await dialog.getByRole('tab', { name: 'Capabilities', exact: true }).click();
    await expect(dialog.getByRole('tab', { name: 'Capabilities', exact: true })).toHaveAttribute('aria-selected', 'true');
    await expect(dialog.locator('.models-capabilities')).toBeVisible();
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    const remove = dialog.getByTestId('models-delete');
    await remove.click();
    await expect(page.getByTestId('models-confirm')).toBeVisible();
    // The confirmation owns this Escape: it closes itself and hands focus back to the dialog's
    // Delete, and the dialog beneath it stays open.
    await page.keyboard.press('Escape');
    await expect(page.getByTestId('models-confirm')).toHaveCount(0);
    await expect(dialog).toBeVisible();
    await expect(dialog).toHaveAttribute('open', '');
    await expect(remove).toBeFocused();
    // The Advanced tab holds the ids, reasons, roots and docs link inside the Details disclosure,
    // which nothing else on the page shows, so it and everything inside it must be in the Tab cycle.
    await dialog.getByRole('tab', { name: 'Advanced', exact: true }).click();
    await dialog.locator('.models-details > button').focus();
    await expect(dialog.locator('.models-details > button')).toHaveText('Details');
    await page.keyboard.press('Enter');
    await expect(dialog.getByTestId('models-details').locator('> button')).toHaveAttribute('aria-expanded', 'true');
    // The body mounts from the async toggle event, a task after `open` flips; wait for it.
    await expect(dialog.getByRole('link', { name: 'API task documentation', exact: true })).toBeVisible();
    const reached: string[] = [];
    for (let step = 0; step < 16 && reached.at(-1) !== 'Close'; step += 1) {
      await page.keyboard.press('Tab');
      const focus = await page.evaluate(() => {
        const active = document.activeElement;
        return { inDialog: Boolean(active?.closest('[data-testid="models-inspector-drawer"]')), name: active?.getAttribute('aria-label') ?? active?.textContent?.trim() ?? '' };
      });
      expect(focus.inDialog, `Tab ${step + 1} left the dialog`).toBe(true);
      reached.push(focus.name);
    }
    expect(reached).toContain('Copy command');
    expect(reached).toContain('API task documentation');
    // The footer's actions come last; Tab from the pill wraps to Close, and Shift+Tab comes back.
    expect(reached.slice(-2)).toEqual(['Run', 'Close']);
    await page.keyboard.press('Shift+Tab');
    await expect(dialog.getByTestId('models-load')).toBeFocused();
    await expectAxeClean(page);
  });

  // A download row has no detail dialog to recover what the narrow list hides, so its name cell carries
  // the progress and state that the Size and State columns hold at wider widths.
  test('at 390 px a download row still shows its progress, its state and Cancel', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const api = await installLibrary(page, []);
    await login(page);
    await openAddModel(page);
    await page.getByTestId('models-repo').fill('mlx-community/SmolLM-135M-Instruct-4bit');
    await page.getByTestId('models-public-repo').check();
    await page.getByTestId('models-download-submit').click();
    await expect.poll(() => api.posts.length).toBe(1);
    await refresh(page);
    const download = page.locator('[data-testid="models-table"] tbody tr.models-download-row');
    await expect(download).toHaveCount(1);
    await expect(download.locator('td.models-col-size')).toBeHidden();
    await expect(download.locator('td.models-col-state')).toBeHidden();
    await expect(download.getByRole('progressbar', { name: 'Download progress', exact: true })).toBeVisible();
    await expect(download.getByText('Downloading', { exact: true }).filter({ visible: true })).toBeVisible();
    await expect(download.getByRole('button', { name: 'Cancel download', exact: true })).toBeVisible();
    await expectSafeLayout(page);
    await expectAxeClean(page);
  });

  test('Enter in the Add model dialog submits it once consent is given, and only then', async ({ page }) => {
    const api = await installLibrary(page, []);
    await login(page);
    await openAddModel(page);
    const dialog = page.getByTestId('models-add-dialog');
    await expect(dialog).toHaveAttribute('data-size', 'medium');
    await page.getByTestId('models-repo').fill('mlx-community/SmolLM-135M-Instruct-4bit');
    await page.getByTestId('models-repo').press('Enter');
    await expect(dialog).toBeVisible();
    expect(api.posts).toEqual([]);
    await page.getByTestId('models-public-repo').check();
    await page.getByTestId('models-repo').press('Enter');
    await expect.poll(() => api.posts.length).toBe(1);
    expect(api.posts[0].path).toBe('/ui-api/v1/downloads');
    await expect(dialog).toHaveCount(0);
  });

  test('an empty library at 390 px has no unreachable scroll region and offers the configured roots', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await installLibrary(page, []);
    await login(page);
    await expect(page.getByTestId('models-empty')).toBeVisible();
    await expect(page.getByTestId('models-empty').getByTestId('models-add')).toBeVisible();
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    await page.getByTestId('models-roots').click();
    await expect(page.getByTestId('models-roots-dialog')).toContainText('--models-dir /path/to/models');
  });
});
