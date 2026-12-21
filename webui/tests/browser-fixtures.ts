import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { expect, type Page, type Route } from '@playwright/test';

export type GalleryTab = 'controls' | 'states' | 'data';
export type Variant = { name: string; width: number; height: number; appearance: Record<string, unknown>; tab: GalleryTab; openDrawer?: boolean; textScale?: '200' };
export type ProductVariant = { name: string; width: number; height: number; appearance: Record<string, unknown>; signedIn: boolean };
type MockMode = 'happy' | 'bad-key' | 'malformed-bootstrap' | 'sync-401' | 'slow-catalog';
export interface ApiCall { readonly url: string; readonly method: string; readonly auth: string; readonly body: string }

const bootstrapFixture = loadFixture<typeof import('../../tests/fixtures/webui/examples/bootstrap.model-free.json')>('../../tests/fixtures/webui/examples/bootstrap.model-free.json');
const catalogFixture = loadFixture<typeof import('../../tests/fixtures/webui/examples/catalog.page.json')>('../../tests/fixtures/webui/examples/catalog.page.json');
const operationsFixture = loadFixture<typeof import('../../tests/fixtures/webui/examples/operations.list.json')>('../../tests/fixtures/webui/examples/operations.list.json');
const runtimeFixture = loadFixture<typeof import('../../tests/fixtures/webui/examples/runtime.snapshot.json')>('../../tests/fixtures/webui/examples/runtime.snapshot.json');

function loadFixture<T>(relativePath: string): T {
  return JSON.parse(readFileSync(fileURLToPath(new URL(relativePath, import.meta.url)), 'utf8')) as T;
}

export function loadProductionCss(): string {
  return [
    readFileSync(fileURLToPath(new URL('../src/styles.css', import.meta.url)), 'utf8'),
    readFileSync(fileURLToPath(new URL('../src/design-system/components.css', import.meta.url)), 'utf8'),
  ].join('\n');
}

export const variants: Variant[] = [
  { name: '1440-light-gallery-controls', width: 1440, height: 900, tab: 'controls', appearance: { theme: 'light', material: 'glass', locale: 'en', glassIntensity: 35, highContrast: 'system' } },
  { name: '1440-light-gallery-data', width: 1440, height: 900, tab: 'data', appearance: { theme: 'light', material: 'opaque', locale: 'en', glassIntensity: 0, highContrast: 'system' } },
  { name: '1440-dark-gallery-controls', width: 1440, height: 900, tab: 'controls', appearance: { theme: 'dark', material: 'glass', locale: 'en', glassIntensity: 45, highContrast: 'system' } },
  { name: '1440-dark-gallery-data', width: 1440, height: 900, tab: 'data', appearance: { theme: 'dark', material: 'opaque', locale: 'en', glassIntensity: 0, highContrast: 'system' } },
  { name: '1024-tinted-gallery-data-ko', width: 1024, height: 768, tab: 'data', appearance: { theme: 'light', material: 'tinted', locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
  { name: '390-opaque-gallery-controls-drawer-cjk', width: 390, height: 844, tab: 'controls', openDrawer: true, appearance: { theme: 'light', material: 'opaque', locale: 'ko', glassIntensity: 0, highContrast: 'system' } },
  { name: '1440-highcontrast-gallery-states', width: 1440, height: 900, tab: 'states', appearance: { theme: 'light', material: 'opaque', highContrast: 'on', locale: 'en', glassIntensity: 0 } },
  { name: '390-dark-opaque-textscale200-gallery-controls', width: 390, height: 844, tab: 'controls', appearance: { theme: 'dark', material: 'opaque', reduceTransparency: true, reduceMotion: true, locale: 'ko', glassIntensity: 100, highContrast: 'off' }, textScale: '200' },
  // Glass family (#1903): every shipped theme id runs the same axe, layout and reflow checks.
  { name: '1440-glass-light-gallery-controls', width: 1440, height: 900, tab: 'controls', appearance: { themeFamily: 'glass', colorScheme: 'light', material: 'glass', locale: 'en', glassIntensity: 35, highContrast: 'system' } },
  { name: '1440-glass-dark-gallery-states', width: 1440, height: 900, tab: 'states', appearance: { themeFamily: 'glass', colorScheme: 'dark', material: 'glass', locale: 'en', glassIntensity: 60, highContrast: 'system' } },
  { name: '1024-glass-light-gallery-data-tinted', width: 1024, height: 768, tab: 'data', appearance: { themeFamily: 'glass', colorScheme: 'light', material: 'tinted', locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
  { name: '1024-glass-dark-gallery-data', width: 1024, height: 768, tab: 'data', appearance: { themeFamily: 'glass', colorScheme: 'dark', material: 'glass', locale: 'en', glassIntensity: 100, highContrast: 'system' } },
  { name: '1440-glass-light-highcontrast-gallery-states', width: 1440, height: 900, tab: 'states', appearance: { themeFamily: 'glass', colorScheme: 'light', material: 'glass', highContrast: 'on', locale: 'en', glassIntensity: 100 } },
  { name: '390-glass-dark-textscale200-gallery-controls-drawer', width: 390, height: 844, tab: 'controls', openDrawer: true, appearance: { themeFamily: 'glass', colorScheme: 'dark', material: 'glass', reduceMotion: true, locale: 'ko', glassIntensity: 100, highContrast: 'system' }, textScale: '200' },
];

export const productVariants: ProductVariant[] = [
  { name: '1440-light-product-login', width: 1440, height: 900, signedIn: false, appearance: { theme: 'light', material: 'glass', locale: 'en', glassIntensity: 35, highContrast: 'system' } },
  { name: '1440-light-product-signed-in', width: 1440, height: 900, signedIn: true, appearance: { theme: 'light', material: 'glass', locale: 'en', glassIntensity: 35, highContrast: 'system' } },
  { name: '390-dark-product-login', width: 390, height: 844, signedIn: false, appearance: { theme: 'dark', material: 'glass', reduceTransparency: false, reduceMotion: true, locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
  { name: '390-dark-product-signed-in', width: 390, height: 844, signedIn: true, appearance: { theme: 'dark', material: 'glass', reduceTransparency: false, reduceMotion: true, locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
  { name: '1440-glass-light-product-signed-in', width: 1440, height: 900, signedIn: true, appearance: { themeFamily: 'glass', colorScheme: 'light', material: 'glass', locale: 'en', glassIntensity: 35, highContrast: 'system' } },
  { name: '390-glass-dark-product-login', width: 390, height: 844, signedIn: false, appearance: { themeFamily: 'glass', colorScheme: 'dark', material: 'glass', reduceMotion: true, locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
  { name: '390-glass-dark-product-signed-in', width: 390, height: 844, signedIn: true, appearance: { themeFamily: 'glass', colorScheme: 'dark', material: 'glass', reduceMotion: true, locale: 'ko', glassIntensity: 45, highContrast: 'system' } },
];

/**
 * The root theme attributes a stored appearance should produce: the family's Astryx theme
 * name (data-astryx-theme) and, once a scheme is pinned, the scheme (data-theme; null for
 * `system`, which depends on the emulated host). Appearance written before #1903 carried the
 * scheme in a flat `theme` field; fixtures that still use it exercise that migration.
 */
export function expectedTheme(appearance: Record<string, unknown>): { astryxTheme: string; scheme: string | null } {
  const scheme = appearance.colorScheme ?? appearance.theme;
  return { astryxTheme: appearance.themeFamily === 'glass' ? 'mlxcel-glass' : 'mlxcel', scheme: scheme === 'light' || scheme === 'dark' ? scheme : null };
}

export async function expectThemeApplied(page: Page, appearance: Record<string, unknown>): Promise<void> {
  const expected = expectedTheme(appearance);
  await expect(page.locator('html')).toHaveAttribute('data-astryx-theme', expected.astryxTheme);
  if (expected.scheme) await expect(page.locator('html')).toHaveAttribute('data-theme', expected.scheme);
}

function withoutSchemaName<T>(value: T): T {
  const copy = structuredClone(value);
  if (typeof copy === 'object' && copy !== null && '$schemaName' in copy) delete (copy as Record<string, unknown>).$schemaName;
  return copy;
}

function makeBootstrap(): typeof bootstrapFixture {
  return withoutSchemaName(bootstrapFixture);
}

function makeCatalog(): typeof catalogFixture {
  const page = withoutSchemaName(catalogFixture);
  page.server_instance_id = bootstrapFixture.server.server_instance_id;
  return page;
}

function makeOperations(): typeof operationsFixture {
  const page = withoutSchemaName(operationsFixture);
  page.server_instance_id = bootstrapFixture.server.server_instance_id;
  return page;
}

// The runtime of the requested model, as a server with metrics and slots off reports it. With no
// selection the provider observes the first running model on its own (state/runtime.ts), so every
// signed-in route with a running model polls this; a spec that needs other figures routes it itself.
function makeRuntime(modelId: string): typeof runtimeFixture {
  const runtime = withoutSchemaName(runtimeFixture);
  const entry = catalogFixture.items.find((item) => item.identity.id === modelId);
  return { ...runtime, server_instance_id: bootstrapFixture.server.server_instance_id, model_id: modelId, revision: entry?.identity.revision ?? runtime.revision, snapshot_sequence: catalogFixture.snapshot_sequence };
}

async function fulfillJson(route: Route, body: unknown, status = 200): Promise<void> {
  await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
}

export async function installAbortRecorder(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const target = window as Window & { __webuiAbortLog?: string[] };
    target.__webuiAbortLog = [];
    const originalFetch = window.fetch.bind(window);
    window.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
      const signal = init?.signal ?? (input instanceof Request ? input.signal : undefined);
      if (url.includes('/ui-api/v1/') && signal) signal.addEventListener('abort', () => target.__webuiAbortLog?.push(url), { once: true });
      return originalFetch(input, init);
    }) as typeof window.fetch;
  });
}

export async function readAbortLog(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as Window & { __webuiAbortLog?: string[] }).__webuiAbortLog ?? []);
}

export async function browserStorageDump(page: Page): Promise<string> {
  return page.evaluate(() => JSON.stringify({
    localStorage: Object.fromEntries(Array.from({ length: localStorage.length }, (_, index) => {
      const key = localStorage.key(index) ?? '';
      return [key, localStorage.getItem(key)];
    })),
    sessionStorage: Object.fromEntries(Array.from({ length: sessionStorage.length }, (_, index) => {
      const key = sessionStorage.key(index) ?? '';
      return [key, sessionStorage.getItem(key)];
    })),
  }));
}

export type CatalogPage = typeof catalogFixture;

/** The catalog fixture's single model, loaded and chat-ready on the server. */
export function readyCatalog(page: CatalogPage): CatalogPage {
  const entry = page.items[0];
  entry.lifecycle.state = 'ready';
  entry.lifecycle.worker_exit_observed = false;
  entry.capabilities = [{ task: 'chat', phase: 'provider_ready', available: true, reason: null }];
  return page;
}

/** `catalog` rewrites the fixture catalog page per request; without it the mock serves the fixture unchanged. */
export async function installMockApi(page: Page, mode: MockMode = 'happy', options: { catalog?: (page: CatalogPage) => CatalogPage } = {}): Promise<{ calls: ApiCall[]; releaseCatalog: () => void; catalogFulfillFailures: string[] }> {
  const calls: ApiCall[] = [];
  const catalogFulfillFailures: string[] = [];
  let releaseCatalog = (): void => undefined;
  let slowCatalogReleased = false;
  const slowCatalog = new Promise<void>((resolve) => { releaseCatalog = () => { slowCatalogReleased = true; resolve(); }; });
  await page.route('**/*', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    if (!path.startsWith('/ui-api/v1/') && path !== '/v1/chat/completions' && path !== '/v1/responses') {
      await route.continue();
      return;
    }
    calls.push({ url: `${path}${url.search}`, method: request.method(), auth: request.headers().authorization ?? '', body: request.postData() ?? '' });
    if (path === '/v1/chat/completions' || path === '/v1/responses') {
      await fulfillJson(route, { error: { code: 'unexpected_inference', message: 'Inference endpoints must not be called while browsing.', retryable: false }, request_id: 'req_unexpected_inference' }, 500);
      return;
    }
    if (path === '/ui-api/v1/bootstrap') {
      if (mode === 'bad-key') await fulfillJson(route, { error: { code: 'unauthorized', message: 'bad key', retryable: false }, request_id: 'req_bad_key' }, 401);
      else if (mode === 'malformed-bootstrap') await fulfillJson(route, { schema_version: 'wrong', server: { server_instance_id: 'srv_bad' } });
      else await fulfillJson(route, makeBootstrap());
      return;
    }
    if (path === '/ui-api/v1/catalog') {
      if (mode === 'slow-catalog' && !slowCatalogReleased) await slowCatalog;
      try {
        await fulfillJson(route, options.catalog ? options.catalog(makeCatalog()) : makeCatalog());
      } catch (error) {
        catalogFulfillFailures.push(error instanceof Error ? error.message : String(error));
      }
      return;
    }
    if (path === '/ui-api/v1/operations') {
      if (mode === 'sync-401') await fulfillJson(route, { error: { code: 'unauthorized', message: 'stale session', retryable: false }, request_id: 'req_sync_401' }, 401);
      else await fulfillJson(route, makeOperations());
      return;
    }
    if (path === '/ui-api/v1/runtime') {
      await fulfillJson(route, makeRuntime(url.searchParams.get('model_id') ?? ''));
      return;
    }
    if (path === '/ui-api/v1/events') {
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body: 'data: [DONE]\n\n' });
      return;
    }
    await fulfillJson(route, { error: { code: 'not_found', message: `Unexpected ${path}`, retryable: false }, request_id: 'req_unexpected' }, 404);
  });
  return { calls, releaseCatalog, catalogFulfillFailures };
}

export async function bootGallery(page: Page, variant: Variant): Promise<void> {
  await page.setViewportSize({ width: variant.width, height: variant.height });
  await page.addInitScript((appearance) => localStorage.setItem('mlxcel.webui.appearance', JSON.stringify(appearance)), variant.appearance);
  await page.goto('/#gallery');
  await expect(page.getByTestId('status-bar')).toBeVisible();
  await expectThemeApplied(page, variant.appearance);
  if (variant.textScale) await page.evaluate((scale) => { document.documentElement.dataset.testTextScale = scale; }, variant.textScale);
  await selectGalleryTab(page, variant.tab);
  if (variant.openDrawer) await page.getByRole('button', { name: /navigation|내비게이션/i }).click();
}

export async function bootProduct(page: Page, variant: ProductVariant): Promise<void> {
  await page.setViewportSize({ width: variant.width, height: variant.height });
  await page.addInitScript((appearance) => localStorage.setItem('mlxcel.webui.appearance', JSON.stringify(appearance)), variant.appearance);
  await page.goto('/#models');
  await expect(page.getByTestId('status-bar')).toBeVisible();
  await expectThemeApplied(page, variant.appearance);
}

/**
 * A route's header actions fold into one overflow menu when the header is too narrow for them.
 * Opens that menu when it is there and closed, so the next step can reach an action; a no-op
 * while the actions sit in the header.
 */
export async function revealHeaderActions(page: Page): Promise<void> {
  const more = page.getByTestId('header-more');
  if (await more.count() > 0 && (await more.getAttribute('aria-expanded')) !== 'true') await more.click();
}

export async function submitSessionKey(page: Page, token: string): Promise<void> {
  await page.getByLabel(/Session key|세션 키/i).fill(token);
  await page.getByRole('button', { name: /Connect|연결/i }).click();
}

export async function loginWithMockApi(page: Page, token = 'good-key'): Promise<void> {
  await submitSessionKey(page, token);
  // The connection footer lives in the side navigation, or below the AppShell breakpoint in the
  // navigation sheet, whose content Astryx 0.7.26 mounts on its first open: open it to read the footer,
  // then close it so the caller starts from the closed shell either way.
  const menu = page.getByTestId('toolbar-menu');
  const compact = await menu.isVisible();
  if (compact) await menu.click();
  await expect(page.getByTestId('connection-authenticated-detail')).toContainText(/catalog 1|카탈로그 1/i);
  await expect(page.getByTestId('connection-authenticated-detail')).toContainText(/operations 1|작업 1/i);
  if (compact) {
    await page.keyboard.press('Escape');
    await expect(page.getByTestId('mobile-nav-sheet')).toBeHidden();
    // Closing hands focus back to the menu button; start the caller from the main content instead,
    // where the skip link lands, so the next Tab moves into the page as it does after a wide login.
    await page.evaluate(() => document.getElementById('astryx-app-shell-main')?.focus());
  }
}

export async function gotoGalleryWithoutReload(page: Page): Promise<void> {
  await page.evaluate(() => { window.history.replaceState(null, '', '#gallery'); window.dispatchEvent(new HashChangeEvent('hashchange')); });
  await expect(page.getByTestId('gallery-title')).toBeVisible();
}

export async function selectGalleryTab(page: Page, tab: GalleryTab): Promise<void> {
  const names: Record<GalleryTab, RegExp> = { controls: /Controls|컨트롤/i, states: /States|상태/i, data: /Data display|데이터 표시/i };
  await page.getByRole('tab', { name: names[tab] }).click();
  await expect(page.getByRole('tab', { name: names[tab] })).toHaveAttribute('aria-selected', 'true');
}

export async function settleAnimationFrame(page: Page): Promise<void> {
  await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
}
