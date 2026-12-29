// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The look's measurable promises: fields in one row line up, the bundled fonts move nothing while
// they load and are not needed for the page to work, one running model needs no selection, and
// headings, row actions, tables, switches and touch targets keep one scale and one edge.
import { expect, test, type Page } from '@playwright/test';
import { bootGallery, bootProduct, installMockApi, loginWithMockApi, readyCatalog, submitSessionKey } from './browser-fixtures';
import { expectAxeClean } from './browser-assertions';
import { fixtureString } from './strings-fixture';
import { runtimeForFirstCatalogEntry } from './ui-common-helpers';

const appearance = (theme: 'light' | 'dark', locale: 'en' | 'ko' = 'en'): Record<string, unknown> => ({ theme, material: 'opaque', locale, glassIntensity: 0, highContrast: 'system', reduceMotion: true });

interface FieldBox { readonly top: number; readonly height: number; readonly border: string; readonly radius: string; readonly fill: string; readonly baseline: number }

/** Every visible text field and select trigger under the root, with the text baseline measured by a probe in the same font box. */
async function fields(page: Page, root: string): Promise<FieldBox[]> {
  return page.locator(root).evaluate((element) => Array.from(element.querySelectorAll<HTMLElement>('.ds-field .astryx-text-input, .ds-common-select .astryx-selector'))
    .filter((node) => node.getBoundingClientRect().height > 0)
    .map((node) => {
      const rect = node.getBoundingClientRect();
      const style = window.getComputedStyle(node);
      const text = node.querySelector<HTMLElement>('[role="combobox"], input') ?? node;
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

test('the shared file field, disabled field and command palette stand on the same edges and surfaces as the product ones', async ({ page }) => {
  await bootGallery(page, { name: 'edges', width: 1440, height: 900, tab: 'controls', appearance: appearance('dark') });
  // The field dims as a whole; the box inside it must not dim a second time.
  const disabled = page.locator('.ds-field[data-disabled="true"]').first();
  await expect(disabled).toHaveCSS('opacity', '0.56');
  await expect(disabled.locator('.astryx-text-input')).toHaveCSS('opacity', '1');
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await bootProduct(page, { name: 'edges', width: 1440, height: 900, signedIn: false, appearance: appearance('dark') });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'chat'; });
  const edge = (selector: string): Promise<string> => page.locator(selector).first().evaluate((element) => { const style = window.getComputedStyle(element); return [style.border, style.borderRadius, style.backgroundColor].join(' '); });
  await page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true }).click();
  const field = await edge('[data-testid="chat-settings-drawer"] .astryx-text-input');
  const dialog = await edge('[data-testid="chat-settings-drawer"]');
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: fixtureString('en', 'chat.privacy.summary'), exact: true }).click();
  expect(await edge('[data-testid="chat-privacy-dialog"] .astryx-file-input')).toBe(field);
  await page.keyboard.press('Escape');
  await expect(page.getByTestId('chat-privacy-dialog')).toBeHidden();
  await page.getByRole('button', { name: fixtureString('en', 'toolbar.command'), exact: true }).click();
  await expect(page.getByTestId('command-dialog')).toBeVisible();
  expect(await edge('[data-testid="command-dialog"]')).toBe(dialog);
});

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

test('a draft keeps every line in view when the composer gets narrower or wider under it', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  const { body } = runtimeForFirstCatalogEntry({});
  await page.route('**/ui-api/v1/runtime*', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) }));
  await bootProduct(page, { name: 'composer-width', width: 1440, height: 900, signedIn: false, appearance: appearance('light') });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'chat'; });
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  await composer.fill('A question that fits the wide composer in two lines and needs more of them in a narrow one. '.repeat(2).trim());
  const wide = Number(await composer.getAttribute('rows'));
  const hidden = (): Promise<number> => composer.evaluate((node) => node.scrollHeight - node.clientHeight);
  expect(await hidden()).toBeLessThanOrEqual(1);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(async () => Number(await composer.getAttribute('rows'))).toBeGreaterThan(wide);
  await expect.poll(hidden).toBeLessThanOrEqual(1);
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(composer).toHaveAttribute('rows', String(wide));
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

interface CatalogItem { identity: { id: string; display_name: string; inference_id: string }; lifecycle: { state: string } }
/** The ready catalog with a second model at rest, so running and stopped rows stand together. */
function mixedCatalog(page: Parameters<typeof readyCatalog>[0]): ReturnType<typeof readyCatalog> {
  const ready = readyCatalog(page);
  const rest = structuredClone(ready.items[0]) as (typeof ready.items)[number] & CatalogItem;
  rest.identity.id = `mdl_${'r'.repeat(43)}`; rest.identity.display_name = 'resting'; rest.identity.inference_id = 'resting'; rest.lifecycle.state = 'unloaded';
  ready.items.push(rest);
  return ready;
}
async function signedIn(page: Page, width: number, theme: 'light' | 'dark' = 'light'): Promise<void> {
  await installMockApi(page, 'happy', { catalog: mixedCatalog });
  const { body } = runtimeForFirstCatalogEntry({});
  await page.route('**/ui-api/v1/runtime*', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) }));
  await bootProduct(page, { name: 'look', width, height: 900, signedIn: false, appearance: appearance(theme) });
  await submitSessionKey(page, 'good-key');
  await expect(page.getByTestId('models-table').locator('tbody tr')).toHaveCount(2);
  await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('1 running');
}
const go = (page: Page, route: string): Promise<void> => page.evaluate((next) => { window.location.hash = next; }, route);

test('a heading looks the same wherever its role is the same', async ({ page }) => {
  await signedIn(page, 1440);
  const looks = (selector: string): Promise<string[]> => page.locator(selector).evaluateAll((nodes) => nodes.filter((node) => node.getBoundingClientRect().height > 0).map((node) => { const style = getComputedStyle(node); return `${style.fontSize} ${style.fontWeight}`; }));
  await go(page, 'activity');
  await expect(page.getByTestId('activity-title')).toBeVisible();
  const activity = await looks('.activity-page h2:not(.sr-only)');
  await go(page, 'settings/server');
  await expect(page.getByTestId('settings-model-selector')).toBeVisible();
  const settings = await looks('.settings-screen h2:not(.uic-error-state__title)');
  await go(page, 'chat');
  await page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true }).click();
  await expect(page.getByTestId('chat-settings-drawer')).toBeVisible();
  const title = await looks('[data-testid="chat-settings-drawer"] h2');
  const sections = await looks('[data-testid="chat-settings-drawer"] h3');
  expect(activity.length).toBeGreaterThan(0); expect(settings.length).toBeGreaterThan(0); expect(title).toHaveLength(1); expect(sections.length).toBeGreaterThan(1);
  expect(new Set([...activity, ...settings, ...title]).size, JSON.stringify({ activity, settings, title })).toBe(1);
  expect(new Set(sections).size).toBe(1);
  expect(Number.parseFloat(title[0])).toBeGreaterThan(Number.parseFloat(sections[0]) * 1.15);
});

test('Settings works with the only running model without asking for a choice', async ({ page }) => {
  await signedIn(page, 1440);
  await go(page, 'settings/server');
  await expect(page.getByTestId('settings-model-selector').getByRole('combobox')).toContainText('alpha');
});

for (const width of [1440, 390]) {
  test(`Run, Stop, Inspect and the menu stand in their own columns at ${width}`, async ({ page }) => {
    await signedIn(page, width);
    const rows = await page.locator('[data-testid="models-table"] tbody tr .models-row-actions').evaluateAll((nodes) => nodes.map((node) => Array.from(node.querySelectorAll('button')).filter((button) => button.getBoundingClientRect().width > 0).map((button) => { const rect = button.getBoundingClientRect(); return { name: button.textContent, left: rect.left, right: rect.right }; })));
    const [running, resting] = rows[0].length > rows[1].length ? rows : [rows[1], rows[0]];
    expect(running).toHaveLength(3); expect(resting).toHaveLength(2);
    for (const [index, control] of resting.entries()) {
      expect(Math.abs(control.left - running[index].left), `${control.name ?? ''} left`).toBeLessThanOrEqual(0.5);
      expect(Math.abs(control.right - running[index].right), `${control.name ?? ''} right`).toBeLessThanOrEqual(0.5);
    }
  });
}

test('Activity starts every heading and table at one edge', async ({ page }) => {
  await signedIn(page, 1440);
  await go(page, 'activity');
  const table = page.locator('.activity-operations table');
  await expect(table).toBeVisible();
  const edges = await page.evaluate(() => {
    const text = (selector: string): number => { const node = document.querySelector(selector); if (node === null) throw new Error(`Missing ${selector}`); const range = document.createRange(); range.selectNodeContents(node); return range.getBoundingClientRect().left; };
    return { title: text('h1'), heading: text('.activity-operations-section h2'), head: text('.activity-operations th'), cell: text('.activity-operations tbody td'), line: document.querySelector('.activity-operations tbody td')?.getBoundingClientRect().left ?? 0 };
  });
  for (const [name, left] of Object.entries(edges)) expect(Math.abs(left - edges.heading), `${name} ${JSON.stringify(edges)}`).toBeLessThanOrEqual(1);
});

test('a conversation is renamed in the sidebar, where a bracket is a character and not the shortcut to the next screen', async ({ page }) => {
  await signedIn(page, 1440);
  await go(page, 'chat');
  await page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true }).click();
  await page.getByRole('textbox', { name: fixtureString('en', 'chat.settings.system_prompt'), exact: true }).fill('Answer briefly.');
  await page.keyboard.press('Escape');
  const row = page.locator('.desktop-sidebar .chat-row');
  await expect(row).toHaveCount(1);
  await row.hover();
  await row.getByRole('button', { name: /^Actions for / }).click();
  await page.getByRole('menuitem', { name: fixtureString('en', 'chat.list.rename'), exact: true }).click();
  await expect(row.getByRole('textbox')).toBeFocused();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.type('notes [draft]');
  await page.keyboard.press('Enter');
  await expect(row.locator('> button')).toHaveText('notes [draft]');
  // Enter and Escape both hand the focus back to the row, with its ring.
  await expect(row.locator('> button')).toBeFocused();
  await row.getByRole('button', { name: /^Actions for / }).click();
  await page.getByRole('menuitem', { name: fixtureString('en', 'chat.list.rename'), exact: true }).click();
  await expect(row.getByRole('textbox')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(row.locator('> button')).toBeFocused();
  expect(await row.locator('> button').evaluate((element) => { const style = window.getComputedStyle(element); return element.matches(':focus-visible') && (style.outlineStyle !== 'none' || style.boxShadow !== 'none'); })).toBe(true);
  expect(new URL(page.url()).hash).toBe('#chat');
});

test('Korean text breaks between words, in the parts the package styles too', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: (served) => ({ ...served, items: [], pagination: { ...served.pagination, total_known: 0 } }) });
  await bootProduct(page, { name: 'korean', width: 390, height: 844, signedIn: false, appearance: appearance('light', 'ko') });
  await submitSessionKey(page, 'good-key');
  await expect(page.getByTestId('models-empty')).toBeVisible();
  const broken = await page.evaluate(() => [...document.querySelectorAll('body *')].filter((node) => node.checkVisibility() && [...node.childNodes].some((child) => child.nodeType === Node.TEXT_NODE && /[가-힣]{2}/.test(child.textContent ?? ''))).filter((node) => { const style = getComputedStyle(node); return style.wordBreak !== 'keep-all' && style.whiteSpace !== 'nowrap'; }).map((node) => node.textContent));
  expect(broken).toEqual([]);
});

for (const family of ['mlxcel', 'glass'] as const) for (const theme of ['light', 'dark'] as const) {
  test(`an off switch keeps 3:1 against the page, with no outline of its own, and a grey control stands off the page (${family} ${theme})`, async ({ page }) => {
    await bootProduct(page, { name: 'switch', width: 1440, height: 900, signedIn: false, appearance: { ...appearance(theme), themeFamily: family, colorScheme: theme } });
    await go(page, 'settings/appearance');
    const off = page.locator('.toggle input:not(:checked)').first();
    // The track and thumb are drawn beside the checkbox (ui-common Switch).
    await expect(off).toBeVisible();
    const colors = await off.evaluate((element) => {
      const canvas = document.createElement('canvas'); canvas.width = 1; canvas.height = 1;
      const context = canvas.getContext('2d', { willReadFrequently: true }); if (context === null) throw new Error('No 2D context.');
      const rgb = (value: string): number[] => { context.clearRect(0, 0, 1, 1); context.fillStyle = value; context.fillRect(0, 0, 1, 1); return Array.from(context.getImageData(0, 0, 1, 1).data.slice(0, 3)); };
      const probe = document.body.appendChild(document.createElement('i')); probe.style.background = 'var(--mx-material-control-bg)';
      return { control: rgb(getComputedStyle(probe).backgroundColor), track: rgb(getComputedStyle(element.nextElementSibling as Element).backgroundColor), thumb: rgb(getComputedStyle((element.nextElementSibling as Element).firstElementChild as Element).backgroundColor), page: rgb(getComputedStyle(document.body).backgroundColor), edge: getComputedStyle(element.nextElementSibling as Element).borderTopColor };
    });
    const light = (rgb: number[]): number => { const [r, g, b] = rgb.map((part) => { const value = part / 255; return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const ratio = (a: number[], b: number[]): number => { const [high, low] = [light(a), light(b)].sort((x, y) => y - x); return (high + 0.05) / (low + 0.05); };
    expect(ratio(colors.track, colors.page), JSON.stringify(colors)).toBeGreaterThanOrEqual(3);
    expect(ratio(colors.thumb, colors.track), JSON.stringify(colors)).toBeGreaterThanOrEqual(3);
    expect(colors.edge).toBe('rgba(0, 0, 0, 0)');
    // Opaque material: a button, a chip and your own message are this grey, so it may not equal the page.
    expect(ratio(colors.control, colors.page), JSON.stringify(colors)).toBeGreaterThanOrEqual(1.1);
  });
}

/** Every control in view shorter or narrower than 44 px. A link inside a sentence is exempt; a select, a switch and the composer's field are measured by the box that answers the press. */
const smallTargets = (page: Page): Promise<string[]> => page.evaluate(() => {
  const root = document.querySelector('dialog[open]') ?? document.body;
  return Array.from(root.querySelectorAll<HTMLElement>('button, input, .astryx-side-nav-item, .brand-mark, .toggle, .astryx-selector')).flatMap((element) => {
    if (element.matches('[role="combobox"], .toggle input, input[type="file"]') || element.closest('[inert], [hidden]')) return [];
    const rect = element.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return [];
    return rect.height < 43.5 || rect.width < 43.5 ? [`${element.tagName.toLowerCase()} ${element.getAttribute('aria-label') ?? element.textContent?.trim().slice(0, 30) ?? ''} ${Math.round(rect.width)}x${Math.round(rect.height)}`] : [];
  });
});
for (const width of [390, 1000]) {
  test(`every control is a 44 px target at ${width}`, async ({ page }) => {
    await signedIn(page, width);
    const small: Record<string, string[]> = { models: await smallTargets(page) };
    for (const [route, ready] of [['activity', 'activity-title'], ['settings/appearance', 'settings-title'], ['settings/requests', 'settings-requests-server'], ['settings/model', 'settings-model-selector'], ['settings/server', 'settings-model-selector'], ['chat', 'chat-greeting']] as const) {
      await go(page, route);
      await expect(page.getByTestId(ready)).toBeVisible();
      small[route] = await smallTargets(page);
    }
    await page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true }).click();
    await expect(page.getByTestId('chat-settings-drawer')).toBeVisible();
    small.parameters = await smallTargets(page);
    await page.keyboard.press('Escape');
    await page.getByTestId('toolbar-menu').click();
    await expect(page.getByTestId('mobile-nav-sheet')).toBeVisible();
    small.drawer = await smallTargets(page);
    expect(Object.entries(small).filter(([, found]) => found.length > 0)).toEqual([]);
  });
}

/** Changing the text size starts a short transition on hundreds of elements; positions count once none is left. */
const settled = (page: Page): Promise<void> => expect.poll(() => page.evaluate(() => document.getAnimations().length)).toBe(0);
/** Pairs of visible controls that cover each other. */
const overlaps = (page: Page, root: string): Promise<string[]> => page.locator(root).evaluate((element) => {
  const boxes = Array.from(element.querySelectorAll<HTMLElement>('button, h1')).filter((node) => node.checkVisibility({ visibilityProperty: true })).map((node) => ({ name: node.getAttribute('aria-label') ?? node.textContent ?? '', rect: node.getBoundingClientRect() })).filter(({ rect }) => rect.width > 2 && rect.height > 2);
  return boxes.flatMap((a, index) => boxes.slice(index + 1).filter((b) => Math.min(a.rect.right, b.rect.right) - Math.max(a.rect.left, b.rect.left) > 1 && Math.min(a.rect.bottom, b.rect.bottom) - Math.max(a.rect.top, b.rect.top) > 1).map((b) => `${a.name} / ${b.name}`));
});
for (const width of [1440, 390]) {
  test(`200% text covers and cuts no control at ${width}`, async ({ page }) => {
    await signedIn(page, width);
    await page.route('**/v1/chat/completions?autoload=false', (route) => route.fulfill({ status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'Hello.' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n` }));
    await page.evaluate(() => { document.documentElement.setAttribute('data-test-text-scale', '200'); });
    await settled(page);
    for (const row of await page.locator('.models-row-actions').all()) {
      const pill = row.locator('.ds-button').first();
      expect(await pill.evaluate((node) => node.scrollWidth <= node.clientWidth && node.getBoundingClientRect().height < 100)).toBe(true);
    }
    expect(await overlaps(page, '[data-testid="models-table"]')).toEqual([]);
    if (width >= 1024) expect(await page.locator('.desktop-sidebar').getByRole('link', { name: 'New conversation' }).evaluate((node) => Array.from(node.querySelectorAll('span')).every((span) => span.scrollWidth <= span.clientWidth + 1))).toBe(true);
    await go(page, 'chat');
    const composer = page.getByRole('textbox', { name: 'Message', exact: true });
    await composer.fill('A question whose title is longer than a phone is wide');
    await composer.press('Enter');
    await expect(page.locator('.chat-markdown')).toHaveText('Hello.');
    await expect.poll(() => overlaps(page, '.app-header')).toEqual([]);
    await go(page, 'settings/appearance');
    await expect(page.getByTestId('settings-title')).toBeVisible();
    await settled(page);
    const lines = await page.getByRole('tab').evaluateAll((nodes) => nodes.map((node) => node.getBoundingClientRect().height));
    expect(Math.max(...lines)).toBeLessThan(80);
  });
}

test('forced colors still say what is selected and where the focus is', async ({ page }) => {
  await signedIn(page, 1440);
  await page.emulateMedia({ forcedColors: 'active' });
  await go(page, 'settings/appearance');
  await expect(page.getByTestId('settings-title')).toBeVisible();
  const fill = (selector: string): Promise<string> => page.locator(selector).first().evaluate((node) => getComputedStyle(node).backgroundColor);
  expect(await fill('[role="tab"][aria-selected="true"]')).not.toBe(await fill('[role="tab"][aria-selected="false"]'));
  expect(await fill('.astryx-side-nav-item[aria-current]')).not.toBe(await fill('.astryx-side-nav-item:not([aria-current])'));
  for (let presses = 0; presses < 12; presses += 1) {
    await page.keyboard.press('Tab');
    const ring = await page.evaluate(() => { const node = document.activeElement; if (node === null || node === document.body) return 'solid'; return getComputedStyle(node).outlineStyle; });
    expect(ring).toBe('solid');
  }
});

/** Bordered containers that hold another one, how many there are, and how the screen's first line of text reads. Controls and one-line tags are not containers. */
const framing = (page: Page): Promise<{ containers: number; nested: string[]; opening: string }> => page.evaluate(() => {
  const main = document.querySelector('.app-shell [role="main"]');
  if (main === null) throw new Error('No main landmark.');
  const bordered = (node: HTMLElement): boolean => {
    if (node.matches('button, input, select, textarea, label, a, .astryx-selector')) return false;
    const rect = node.getBoundingClientRect();
    if (rect.width < 240 || rect.height < 48) return false;
    const style = getComputedStyle(node);
    return (['Top', 'Right', 'Bottom', 'Left'] as const).every((side) => Number.parseFloat(style[`border${side}Width`]) > 0 && style[`border${side}Style`] !== 'none' && !/^transparent$|^rgba\([^)]*, 0\)$|\/ 0\)$/.test(style[`border${side}Color`]));
  };
  const containers = Array.from(main.querySelectorAll<HTMLElement>('*')).filter((node) => node.checkVisibility({ visibilityProperty: true }) && bordered(node));
  const nested = containers.flatMap((outer) => containers.filter((inner) => inner !== outer && outer.contains(inner)).map((inner) => `${outer.className} > ${inner.className}`));
  const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
  let opening = '';
  while (opening === '' && walker.nextNode()) {
    const parent = walker.currentNode.parentElement;
    if (parent !== null && parent.checkVisibility({ visibilityProperty: true }) && parent.getBoundingClientRect().width > 2) opening = walker.currentNode.textContent?.trim() ?? '';
  }
  return { containers: containers.length, nested, opening };
});
for (const theme of ['light', 'dark'] as const) {
  test(`no screen nests bordered containers or opens with a sentence, and each is axe clean (${theme})`, async ({ page }) => {
    await signedIn(page, 1440, theme);
    let containers = 0;
    const check = async (screen: string): Promise<void> => {
      await settled(page);
      const found = await framing(page);
      containers += found.containers;
      expect(found.nested, screen).toEqual([]);
      expect(found.opening, screen).not.toBe('');
      expect(found.opening, screen).not.toMatch(/\.$/);
      await expectAxeClean(page);
    };
    await check('models');
    for (const [route, ready] of [['activity', 'activity-title'], ['settings/appearance', 'settings-title'], ['settings/requests', 'settings-requests-server'], ['settings/model', 'settings-model-selector'], ['settings/server', 'settings-model-selector'], ['chat', 'chat-greeting']] as const) {
      await go(page, route);
      await expect(page.getByTestId(ready)).toBeVisible();
      await check(route);
    }
    // The composer is a bordered bar, so a scan that counted nothing anywhere would be blind.
    expect(containers).toBeGreaterThan(0);
  });
}
