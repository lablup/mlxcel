// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The look's measurable promises: fields in one row line up, the bundled fonts move nothing while
// they load and are not needed for the page to work, and one running model needs no selection.
import { expect, test, type Page } from '@playwright/test';
import { bootGallery, bootProduct, installMockApi, loginWithMockApi, readyCatalog } from './browser-fixtures';
import { expectAxeClean } from './browser-assertions';
import { fixtureString } from './strings-fixture';
import { runtimeForFirstCatalogEntry } from './ui-common-helpers';

const appearance = (theme: 'light' | 'dark', locale: 'en' | 'ko' = 'en'): Record<string, unknown> => ({ theme, material: 'opaque', locale, glassIntensity: 0, highContrast: 'system', reduceMotion: true });

interface FieldBox { readonly top: number; readonly height: number; readonly border: string; readonly radius: string; readonly fill: string; readonly baseline: number }

/** Every visible text field and select trigger under the root, with the text baseline measured by a probe in the same font box. */
async function fields(page: Page, root: string): Promise<FieldBox[]> {
  return page.locator(root).evaluate((element) => Array.from(element.querySelectorAll<HTMLElement>('.ds-field > input, .ds-common-select .astryx-selector'))
    .filter((node) => node.getBoundingClientRect().height > 0)
    .map((node) => {
      const rect = node.getBoundingClientRect();
      const style = window.getComputedStyle(node);
      const text = node instanceof HTMLInputElement ? node : node.querySelector<HTMLElement>('[role="combobox"]') ?? node;
      const font = window.getComputedStyle(text);
      // Both controls center one line of text, so the baseline follows from the box's middle and the font's own metrics.
      const context = document.createElement('canvas').getContext('2d');
      if (context === null) throw new Error('No 2D context.');
      context.font = `${font.fontWeight} ${font.fontSize} ${font.fontFamily}`;
      const metrics = context.measureText('x');
      const middle = text.getBoundingClientRect().top + text.getBoundingClientRect().height / 2;
      return { top: rect.top, height: rect.height, border: `${style.borderTopWidth} ${style.borderTopStyle} ${style.borderTopColor}`, radius: style.borderTopLeftRadius, fill: style.backgroundColor, baseline: middle + (metrics.fontBoundingBoxAscent - metrics.fontBoundingBoxDescent) / 2 };
    }));
}

function expectOneRow(row: readonly FieldBox[], label: string): void {
  expect(row.length, label).toBeGreaterThan(1);
  const [first] = row;
  for (const box of row) {
    expect(Math.abs(box.top - first.top), `${label} top`).toBeLessThanOrEqual(0.5);
    expect(Math.abs(box.height - first.height), `${label} height`).toBeLessThanOrEqual(0.5);
    expect(Math.abs(box.baseline - first.baseline), `${label} baseline`).toBeLessThanOrEqual(1);
    expect({ border: box.border, radius: box.radius, fill: box.fill }, label).toEqual({ border: first.border, radius: first.radius, fill: first.fill });
  }
}

for (const theme of ['light', 'dark'] as const) {
  test(`fields in one row share height, border and baseline (${theme})`, async ({ page }) => {
    await bootGallery(page, { name: 'field-row', width: 1440, height: 900, tab: 'controls', appearance: appearance(theme) });
    expectOneRow(await fields(page, '.gallery-field-row'), `gallery ${theme}`);
    // A real form: the Parameters dialog lays its number fields out in rows.
    await installMockApi(page, 'happy', { catalog: readyCatalog });
    await bootProduct(page, { name: 'field-row', width: 1440, height: 900, signedIn: false, appearance: appearance(theme) });
    await loginWithMockApi(page);
    await page.evaluate(() => { window.location.hash = 'chat'; });
    await page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true }).click();
    await expect(page.getByTestId('chat-settings-drawer')).toBeVisible();
    const all = await fields(page, '[data-testid="chat-settings-drawer"] .chat-parameter-grid');
    expectOneRow(all.filter((box) => Math.abs(box.top - all[0].top) < box.height / 2), `parameters ${theme}`);
    // Settings puts a select and a number field in different rows; they are still one kind of control.
    await page.keyboard.press('Escape');
    await page.evaluate(() => { window.location.hash = 'settings/model'; });
    await expect(page.getByTestId('settings-model-selector')).toBeVisible();
    const settings = await fields(page, '.settings-screen .settings-tabs');
    expect(new Set(settings.map((box) => `${Math.round(box.height)} ${box.border} ${box.radius}`)).size).toBe(1);
  });
}

test('one running model needs no selection: type and press Enter', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  const { body } = runtimeForFirstCatalogEntry({});
  await page.route('**/ui-api/v1/runtime*', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) }));
  const models: unknown[] = [];
  await page.route('**/v1/chat/completions?autoload=false', async (route) => {
    models.push((route.request().postDataJSON() as { model: unknown }).model);
    await route.fulfill({ status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'Hello.' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n` });
  });
  await bootProduct(page, { name: 'one-model', width: 1440, height: 900, signedIn: false, appearance: appearance('light') });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'chat'; });
  await expect(page.getByTestId('chat-greeting')).toBeVisible();
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  await expect(composer).toBeEditable();
  await composer.fill('Hi');
  await composer.press('Enter');
  await expect(page.locator('.chat-markdown')).toHaveText('Hello.');
  expect(models).toEqual(['alpha']);
});

/** Starts recording layout shifts before the page's own script runs; Chromium only. */
async function recordShifts(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const target = window as Window & { __shift?: number };
    if (!(PerformanceObserver.supportedEntryTypes ?? []).includes('layout-shift')) return;
    target.__shift = 0;
    new PerformanceObserver((list) => { for (const entry of list.getEntries() as Array<PerformanceEntry & { value: number }>) target.__shift = (target.__shift ?? 0) + entry.value; }).observe({ type: 'layout-shift', buffered: true });
  });
}
const settledFrames = (page: Page): Promise<void> => page.evaluate(() => new Promise((resolve) => { requestAnimationFrame(() => requestAnimationFrame(() => resolve())); }));

for (const locale of ['en', 'ko'] as const) {
  test(`fonts that arrive late move nothing on the sign-in screen (${locale})`, async ({ page }) => {
    await recordShifts(page);
    await installMockApi(page, 'happy');
    let release: () => void = () => undefined;
    const held = new Promise<void>((resolve) => { release = resolve; });
    let requested = 0;
    await page.route('**/*.woff2', async (route) => { requested += 1; await held; await route.continue(); });
    await page.addInitScript((value) => localStorage.setItem('mlxcel.webui.appearance', JSON.stringify(value)), appearance('light', locale));
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/#models', { waitUntil: 'commit' });
    // Readable in the fallback face while every font file is still on its way.
    await expect(page.getByTestId('login-title')).toBeVisible();
    await expect.poll(() => requested).toBeGreaterThan(0);
    await settledFrames(page);
    const boxes = (): Promise<number[][]> => page.evaluate(() => Array.from(document.querySelectorAll('.ds-login input, .ds-login button, .app-header-actions, .app-status-bar, .app-sidebar a, .desktop-sidebar a')).map((element) => { const rect = element.getBoundingClientRect(); return [rect.left, rect.top, rect.width, rect.height]; }));
    const before = await boxes();
    const shiftBefore = await page.evaluate(() => (window as Window & { __shift?: number }).__shift ?? null);
    release();
    await page.evaluate(() => document.fonts.ready.then(() => undefined));
    await expect.poll(() => page.evaluate(() => Array.from(document.fonts).some((font) => font.family.replaceAll('"', '') === 'Ubuntu Sans' && font.status === 'loaded'))).toBe(true);
    await settledFrames(page);
    const after = await boxes();
    expect(after).toHaveLength(before.length);
    after.forEach((box, index) => { for (const side of [0, 1, 3]) expect(Math.abs(box[side] - before[index][side]), `element ${index} side ${side}`).toBeLessThanOrEqual(1); });
    const shift = await page.evaluate(() => (window as Window & { __shift?: number }).__shift ?? null);
    if (shift !== null) expect(shift - (shiftBefore ?? 0)).toBeLessThanOrEqual(0.001);
  });
}

test('the page works when no font file can be loaded', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await page.route('**/*.woff2', (route) => route.abort());
  await bootProduct(page, { name: 'no-fonts', width: 390, height: 844, signedIn: false, appearance: appearance('dark', 'ko') });
  await loginWithMockApi(page);
  await expect(page.getByTestId('models-table')).toBeVisible();
  expect(await page.evaluate(() => Array.from(document.fonts).filter((font) => font.status === 'loaded' && !font.family.includes('Fallback')).length)).toBe(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
  await expectAxeClean(page);
});
