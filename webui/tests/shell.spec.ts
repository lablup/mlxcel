// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectAxeClean, expectCompactToolbarHitTargets, expectSafeLayout } from './browser-assertions';
import { bootGallery, bootProduct, installMockApi, loginWithMockApi, readyCatalog, revealHeaderActions, selectGalleryTab, type CatalogPage } from './browser-fixtures';
import { fixtureString, type FixtureLocale } from './strings-fixture';
import { horizontalOverflow } from './ui-common-helpers';

/** Activates a route action in the header, opening the overflow menu first when the actions are folded into it. */
async function pageAction(page: Page, name: string): Promise<void> {
  await revealHeaderActions(page);
  await page.getByRole('button', { name, exact: true }).click();
}

// The layout floor: a 390 px window at native 200 percent zoom is a 195 CSS px viewport.
// WCAG 2.2 SC 1.4.10 asks for 320; 320 stays as the regression guard.
const FLOOR_WIDTHS = [195, 320] as const;
const LOCALES: FixtureLocale[] = ['en', 'ko'];
const appearance = (locale: FixtureLocale): Record<string, unknown> => ({ theme: 'light', material: 'opaque', locale, glassIntensity: 0, highContrast: 'system', reduceMotion: true });

interface ShellGeometry { readonly overflow: number; readonly collisions: string[] }

/** The fixture's ready model repeated under each name, in the given order; ids stay distinct. */
function readyModels(names: ReadonlyArray<string>): (catalog: CatalogPage) => CatalogPage {
  return (catalog) => {
    const [base] = readyCatalog(catalog).items;
    catalog.items = names.map((name, index) => ({ ...structuredClone(base), identity: { ...base.identity, id: `mdl_${String(index).padStart(43, '0')}`, display_name: name, inference_id: name } }));
    catalog.pagination = { ...catalog.pagination, total_known: names.length };
    return catalog;
  };
}

async function shellGeometry(page: Page): Promise<ShellGeometry> {
  return page.evaluate(() => {
    // Measured on the frame the route is visible in, with no wait for a settled frame: a one-frame overflow while the header folds is a failure, not noise.
    const visible = (element: Element): boolean => {
      const rect = element.getBoundingClientRect();
      const style = window.getComputedStyle(element);
      return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
    };
    const title = document.querySelector('.uic-page-header__title, .ds-login__title');
    // The part of the title on screen: a page title scrolls with the main landmark, which clips it under the header.
    const full = title?.getBoundingClientRect();
    const clip = title?.closest('[role="main"]')?.getBoundingClientRect().top ?? 0;
    const box = full === undefined ? undefined : { left: full.left, right: full.right, top: Math.max(full.top, clip), bottom: full.bottom };
    const collisions = box === undefined ? ['missing page title'] : Array.from(document.querySelectorAll('.app-header .app-header-actions .ds-icon-button, .app-header .mobile-menu-button, .ds-header-actions .ds-icon-button'))
      .filter(visible)
      .filter((element) => {
        const other = element.getBoundingClientRect();
        return other.left < box.right - 0.5 && other.right > box.left + 0.5 && other.top < box.bottom - 0.5 && other.bottom > box.top + 0.5;
      })
      .map((element) => element.getAttribute('aria-label') ?? element.className);
    return { overflow: Math.max(document.documentElement.scrollWidth - document.documentElement.clientWidth, ...['.app-shell', '.app-shell [role="main"]'].map((selector) => ((box) => box === null ? 0 : box.scrollWidth - box.clientWidth)(document.querySelector(selector)))), collisions };
  });
}

async function expectFloor(page: Page, label: string): Promise<void> {
  const geometry = await shellGeometry(page);
  // Reported for the hand-back record; the assertions are what gate.
  console.log(`SHELL_FLOOR ${label} viewport=${page.viewportSize()?.width} overflow=${geometry.overflow}`);
  expect(geometry.overflow, label).toBeLessThanOrEqual(1);
  expect(geometry.collisions, label).toEqual([]);
}

// Mid-slide the sheet's scrollWidth still includes its offset, so measure after the transition.
async function expectDrawerFits(drawer: Locator): Promise<void> {
  await drawer.evaluate((element) => Promise.all(element.getAnimations({ subtree: true }).map((animation) => animation.finished)));
  expect(await drawer.evaluate((element) => element.scrollWidth - element.clientWidth)).toBeLessThanOrEqual(1);
}

for (const width of FLOOR_WIDTHS) {
  for (const locale of LOCALES) {
    test(`${width} gallery tabs and drawer hold without horizontal scroll (${locale})`, async ({ page }) => {
      await bootGallery(page, { name: 'floor', width, height: 422, tab: 'controls', appearance: appearance(locale) });
      await expectFloor(page, `${width}-${locale}-gallery-controls`);
      for (const tab of ['states', 'data'] as const) {
        await selectGalleryTab(page, tab);
        await expectFloor(page, `${width}-${locale}-gallery-${tab}`);
      }
      await page.getByTestId('toolbar-menu').click();
      const drawer = page.getByTestId('mobile-nav-sheet');
      await expect(drawer).toBeVisible();
      await expectFloor(page, `${width}-${locale}-gallery-drawer`);
      await expectDrawerFits(drawer);
    });

    test(`${width} product routes hold without horizontal scroll, signed out and signed in with a loaded model (${locale})`, async ({ page }) => {
      await installMockApi(page, 'happy', { catalog: readyCatalog });
      await bootProduct(page, { name: 'floor', width, height: 422, signedIn: false, appearance: appearance(locale) });
      await expect(page.getByTestId('auth-login')).toBeVisible();
      await expectFloor(page, `${width}-${locale}-login`);
      await loginWithMockApi(page);
      await expect(page.getByTestId('toolbar-loaded-chip')).toHaveCount(1);
      await expectFloor(page, `${width}-${locale}-models`);
      for (const route of ['chat', 'activity', 'settings']) {
        await page.evaluate((next) => { window.location.hash = next; }, route);
        await expect(page.getByTestId(`${route}-title`)).toBeVisible();
        await expect(page.getByTestId('toolbar-loaded-chip')).toBeVisible();
        await expectFloor(page, `${width}-${locale}-${route}`);
      }
      // The version and connection details, opened from the status bar, fit the page too.
      await page.getByTestId('status-bar-connection').click();
      const details = page.getByTestId('connection-dialog');
      await expect(details.getByTestId('connection-instance')).toBeVisible();
      await expectDrawerFits(details);
      await expectFloor(page, `${width}-${locale}-connection-details`);
    });
  }
}

test('the status bar names the running model and its item opens the inspector without any model action', async ({ page }) => {
  const mock = await installMockApi(page, 'happy', { catalog: readyCatalog });
  await bootProduct(page, { name: 'chip', width: 1440, height: 900, signedIn: false, appearance: appearance('en') });
  // Signed out, the shell has not read the server, so it claims nothing about it.
  await expect(page.getByTestId('toolbar-loaded')).toHaveText('Running models unknown');
  // Signed out is an async state of the bar: it says so and offers the way to the session-key form.
  const bar = page.getByTestId('status-bar');
  await expect(bar).toHaveAttribute('data-state', 'unauthorized');
  await expect(bar.getByTestId('status-bar-reachability')).toContainText('No session key');
  await expect(bar.getByTestId('status-bar-recover')).toHaveText('Enter key');
  await loginWithMockApi(page);
  const region = page.getByRole('group', { name: 'Running models' });
  await expect(region.getByTestId('toolbar-loaded-count')).toHaveText('1 running');
  await expect(bar.getByTestId('status-bar-reachability')).toContainText('Server reachable');
  await expect(bar.getByTestId('status-bar-recover')).toHaveCount(0);
  // Nothing is selected, so the bar observes the running model on its own (state/runtime.ts). This
  // mock server runs with the slots endpoint off, so the rate is partial and the bar says why on hover and focus.
  await expect(bar).toHaveAttribute('data-state', 'partial');
  const reason = bar.getByTestId('status-bar-throughput-reason');
  await reason.hover();
  await expect(page.getByRole('tooltip')).toContainText(fixtureString('en', 'activity.slots_reason.disabled'));
  await expect(reason).toHaveAccessibleDescription(fixtureString('en', 'activity.slots_reason.disabled'));
  await page.keyboard.press('Escape');
  const chip = region.getByRole('button', { name: 'alpha Ready', exact: true });
  await expect(chip).toBeVisible();
  expect((await chip.boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(24);
  // The bar is the contract's 32 px along the bottom edge, the header 64 px and the sidebar 240 px.
  const frame = await page.evaluate(() => { const box = (selector: string): DOMRect | undefined => document.querySelector(selector)?.getBoundingClientRect(); const status = box('.app-status-bar'); return { status: status?.height, statusBottom: status?.bottom, viewport: window.innerHeight, header: box('.astryx-app-shell-header')?.height, sidebar: box('.astryx-app-shell-sidenav')?.width }; });
  expect(frame).toEqual({ status: 32, statusBottom: 900, viewport: 900, header: 64, sidebar: 240 });
  await expectAxeClean(page);
  await expectSafeLayout(page);
  await page.getByRole('link', { name: 'Settings' }).first().click();
  await chip.click();
  await expect(page).toHaveURL(/#models$/);
  // The chip opens the model's detail dialog, titled with its name; it is modal, so close it before using the sidebar.
  const details = page.getByRole('dialog', { name: 'alpha', exact: true });
  await expect(details).toContainText('alpha');
  await page.keyboard.press('Escape');
  await expect(details).toBeHidden();
  // The server's identity and the internal counters open from the bar's reachability item; the sidebar repeats none of it.
  await expect(page.locator('.desktop-sidebar')).not.toContainText(/v0\.7\.0|Server reachable/);
  await bar.getByTestId('status-bar-connection').click();
  const connection = page.getByTestId('connection-dialog');
  await expect(connection.getByTestId('connection-mode')).toHaveText('Multi-model, no models');
  await expect(connection.getByTestId('connection-version')).toContainText('0.7.0');
  await expect(connection.getByTestId('connection-instance')).toHaveText('srv_20260912_a');
  await expectAxeClean(page);
  expect(mock.calls.filter((call) => call.method !== 'GET')).toEqual([]);
});

test('more than three running models collapse into a +n item that opens the palette on the running list', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyModels(['delta', 'alpha', 'charlie', 'bravo']) });
  await bootProduct(page, { name: 'more', width: 1440, height: 900, signedIn: false, appearance: appearance('en') });
  await page.getByLabel('Session key').fill('good-key');
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
  await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('4 running');
  await expect(page.getByTestId('toolbar-loaded-chip')).toHaveText(['alpha Ready', 'bravo Ready', 'charlie Ready']);
  const more = page.getByRole('button', { name: '+1, show all running models', exact: true });
  await expect(more).toHaveText('+1');
  await more.click();
  const dialog = page.getByTestId('command-dialog');
  await expect(dialog).toBeVisible();
  await expect(dialog.getByTestId('command-search')).toHaveValue('');
  await expect(dialog.getByTestId('command-model')).toHaveText(['alpha · Ready', 'bravo · Ready', 'charlie · Ready', 'delta · Ready']);
  await expectAxeClean(page);
});

test('a tight desktop status bar keeps naming every running model on one line with its whole status', async ({ page }) => {
  // 1024 px is a reference viewport; three long names plus "+1" share the bar with the rate and the reachability.
  const names = ['Meta-Llama-3.1-8B-Instruct-4bit', 'Mixtral-8x7B-Instruct-v0.1-4bit', 'Qwen2.5-7B-Instruct-4bit', 'gemma-3-4b-it-4bit'];
  await installMockApi(page, 'happy', { catalog: readyModels(names) });
  await bootProduct(page, { name: 'tight', width: 1024, height: 768, signedIn: false, appearance: appearance('en') });
  await page.getByLabel('Session key').fill('good-key');
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
  await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('4 running');
  await expect(page.getByTestId('toolbar-loaded-chip')).toHaveCount(3);
  const geometry = await page.evaluate(() => {
    const width = (element: Element | null | undefined): number => element?.getBoundingClientRect().width ?? 0;
    const chips = Array.from(document.querySelectorAll<HTMLElement>('.app-status-bar [data-testid="toolbar-loaded-chip"]')).map((chip) => {
      const label = chip.querySelector<HTMLElement>('.ds-status__label');
      const content = chip.querySelector<HTMLElement>('.status-model-content');
      return { name: width(chip.querySelector('.truncate')), badge: width(chip.querySelector('.ds-status-wrap')), labelClipped: label === null || label.scrollWidth > label.clientWidth + 1, oneLine: (content?.getBoundingClientRect().height ?? Infinity) <= 24, fits: chip.scrollWidth <= chip.clientWidth + 1 };
    });
    const region = document.querySelector('.app-status-bar .status-models')?.getBoundingClientRect();
    const next = document.querySelector('.app-status-bar .status-throughput')?.getBoundingClientRect();
    const bar = document.querySelector('.app-status-bar')?.getBoundingClientRect();
    return { chips, regionRight: region?.right ?? Infinity, actionsLeft: next?.left ?? 0, barHeight: bar?.height ?? 0 };
  });
  for (const chip of geometry.chips) {
    // The name truncates (its floor is 2rem); the status never shrinks, wraps or clips.
    expect(chip.name, JSON.stringify(geometry)).toBeGreaterThanOrEqual(32);
    expect(chip.badge, JSON.stringify(geometry)).toBeGreaterThanOrEqual(40);
    expect(chip.labelClipped, JSON.stringify(geometry)).toBe(false);
    expect(chip.oneLine, JSON.stringify(geometry)).toBe(true);
    expect(chip.fits, JSON.stringify(geometry)).toBe(true);
  }
  expect(geometry.regionRight).toBeLessThanOrEqual(geometry.actionsLeft);
  expect(geometry.barHeight).toBe(32);
  // The accessible name is the visible text: the full name and the state.
  await expect(page.getByRole('button', { name: `${names[0]} Ready`, exact: true })).toBeVisible();
});

// Below 1024 px (the AppShell breakpoint) the status bar collapses to its one most important item:
// the running models while the server is live. They scroll sideways inside the bar rather than
// wrapping, so the bar keeps one 44 px row (the compact hit-target floor) however many run.
// Playwright's headless Chromium hides scrollbars.
const LONG_NAMES = ['DeepSeek-R1-Distill-Qwen-32B-4bit', 'Meta-Llama-3.1-8B-Instruct-4bit', 'Mixtral-8x7B-Instruct-v0.1-4bit', 'Qwen2.5-7B-Instruct-4bit'];
for (const [width, height] of [[400, 844], [700, 900]] as const) {
  test(`at ${width} px the status bar shows only the running models, long names scroll in one row and it stays one row high`, async ({ page }) => {
    let names: ReadonlyArray<string> = LONG_NAMES.slice(0, 1);
    await installMockApi(page, 'happy', { catalog: (catalog) => readyModels(names)(catalog) });
    await bootProduct(page, { name: 'compact-status', width, height, signedIn: false, appearance: appearance('en') });
    const bar = page.getByTestId('status-bar');
    // Signed out: the one item is the reachability, with its recovery action as a 44 px target.
    await expect(bar).toHaveAttribute('data-primary', 'reachability');
    await expect(page.getByTestId('toolbar-loaded')).toBeHidden();
    expect((await bar.getByTestId('status-bar-recover').boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(44);
    await loginWithMockApi(page);
    await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('1 running');
    await expect(bar).toHaveAttribute('data-primary', 'models');
    // The reachability stands at the end of the row in words, whole, and opens the connection details;
    // under 360 px only its dot is left there, and the words stay its name.
    const reach = bar.getByTestId('status-bar-connection');
    await expect(reach).toHaveAccessibleName(/Server reachable/);
    const words = await reach.locator('.status-text').evaluate((element) => ({ width: element.getBoundingClientRect().width, right: element.getBoundingClientRect().right, button: element.closest('button')?.getBoundingClientRect().right ?? 0, cut: element.scrollWidth - element.clientWidth }));
    if (width >= 360) {
      expect(words.width).toBeGreaterThan(40);
      expect(words.right).toBeLessThanOrEqual(words.button);
      expect(words.cut).toBeLessThanOrEqual(1);
    } else expect(words.width).toBeLessThanOrEqual(1);
    await expect(bar.getByTestId('status-bar-throughput')).toBeHidden();
    const oneChip = (await bar.boundingBox())?.height ?? Infinity;
    names = LONG_NAMES;
    await pageAction(page, 'Refresh server state');
    await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('4 running');
    // Close the header's overflow menu again: left open, its panel covers the top of the Models list.
    if (await page.getByTestId('header-more').count() > 0) {
      await page.keyboard.press('Escape');
      await expect(page.getByTestId('header-more')).toHaveAttribute('aria-expanded', 'false');
    }
    const chips = page.getByTestId('toolbar-loaded-chip');
    await expect(chips).toHaveCount(3);
    const fourChips = (await bar.boundingBox())?.height ?? Infinity;
    console.log(`SHELL_COMPACT_STATUS viewport=${width} one_model_bar=${oneChip} four_model_bar=${fourChips}`);
    expect(fourChips).toBeLessThanOrEqual(oneChip + 1);
    expect((await chips.first().boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(44);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await expectAxeClean(page);
    // The third item ends past the row's visible edge; tabbing onto it scrolls it into view.
    const region = page.getByTestId('toolbar-loaded');
    const rowRight = async (): Promise<number> => region.evaluate((element) => element.getBoundingClientRect().right);
    const before = await chips.nth(2).boundingBox();
    expect((before?.x ?? 0) + (before?.width ?? 0)).toBeGreaterThan((await rowRight()) + 1);
    await chips.nth(1).focus();
    await page.keyboard.press('Tab');
    await expect(chips.nth(2)).toBeFocused();
    const third = await chips.nth(2).boundingBox();
    if (third === null) throw new Error('The third item has no box.');
    expect(third.x).toBeGreaterThanOrEqual(0);
    expect(third.x + third.width).toBeLessThanOrEqual(Math.min(width, await rowRight()) + 1);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
  });
}

// The shell geometry of docs/webui/design-system.md#shell at the three reference viewports.
for (const [width, height] of [[390, 844], [1024, 768], [1440, 900]] as const) {
  test(`shell geometry at ${width} px: header, sidebar or mobile navigation, and status bar`, async ({ page }) => {
    await installMockApi(page, 'happy', { catalog: readyCatalog });
    await bootProduct(page, { name: 'geometry', width, height, signedIn: false, appearance: appearance('en') });
    await loginWithMockApi(page);
    const frame = await page.evaluate(() => {
      const box = (selector: string): DOMRect | null => document.querySelector(selector)?.getBoundingClientRect() ?? null;
      const status = box('.app-status-bar');
      const header = box('.astryx-app-shell-header');
      return { header: header?.height ?? 0, headerTop: header?.top ?? -1, sidebar: box('.astryx-app-shell-sidenav')?.width ?? 0, status: status?.height ?? 0, statusBottom: status?.bottom ?? 0, statusWidth: status?.width ?? 0, viewport: window.innerHeight };
    });
    console.log(`SHELL_GEOMETRY viewport=${width} ${JSON.stringify(frame)}`);
    expect(frame.header).toBe(64);
    expect(frame.headerTop).toBe(0);
    expect(frame.statusBottom).toBe(frame.viewport);
    // The sidebar runs the full height, so the bar starts beside it.
    expect(frame.statusWidth).toBe(width - frame.sidebar);
    if (width >= 1024) {
      expect(frame.sidebar).toBe(240);
      expect(frame.status).toBe(32);
      await expect(page.getByTestId('toolbar-menu')).toHaveCount(0);
      // The rail: 64 px, icons only, each route still named; the choice survives a reload.
      await page.getByRole('button', { name: 'Collapse sidebar', exact: true }).click();
      const sidebar = page.getByRole('navigation', { name: 'Primary navigation', exact: true });
      await expect(sidebar).toHaveAttribute('data-collapsed', 'true');
      await expect.poll(async () => page.evaluate(() => document.querySelector('.astryx-app-shell-sidenav')?.getBoundingClientRect().width)).toBe(64);
      await expect(sidebar.getByRole('link', { name: 'Settings', exact: true })).toBeVisible();
      // SideNav plays its rail motion over an inert copy of the content area, placed through CSSOM; the copy is gone once the motion ends.
      await expect(page.locator('div[aria-hidden="true"][inert]')).toHaveCount(0);
      await expectAxeClean(page);
      await expectSafeLayout(page);
      // The choice is stored with the appearance preferences.
      expect(await page.evaluate(() => JSON.parse(localStorage.getItem('mlxcel.webui.appearance') ?? '{}').sidebarCollapsed)).toBe(true);
      await page.getByRole('button', { name: 'Expand sidebar', exact: true }).click();
      await expect.poll(async () => page.evaluate(() => document.querySelector('.astryx-app-shell-sidenav')?.getBoundingClientRect().width)).toBe(240);
    } else {
      // Compact: the sidebar is the mobile navigation, and the bar's one item is a 44 px target.
      expect(frame.sidebar).toBe(0);
      expect(frame.status).toBe(44);
      await expect(page.getByTestId('toolbar-menu')).toBeVisible();
      await expectAxeClean(page);
      await expectSafeLayout(page);
    }
  });
}

test('a stored collapsed sidebar renders as the 64 px rail on the first render', async ({ page }) => {
  await bootProduct(page, { name: 'rail', width: 1440, height: 900, signedIn: false, appearance: { ...appearance('en'), sidebarCollapsed: true } });
  const sidebar = page.getByRole('navigation', { name: 'Primary navigation', exact: true });
  await expect(sidebar).toHaveAttribute('data-collapsed', 'true');
  expect(await page.evaluate(() => document.querySelector('.astryx-app-shell-sidenav')?.getBoundingClientRect().width)).toBe(64);
  // The rail keeps the link home by name.
  await expect(sidebar.getByRole('link', { name: 'mlxcel WebUI', exact: true })).toBeVisible();
  await expectAxeClean(page);
  await expectSafeLayout(page);
});

test('page actions that do not fit fold into one overflow menu and keep working from it', async ({ page }) => {
  const mock = await installMockApi(page, 'happy', { catalog: readyCatalog });
  await bootProduct(page, { name: 'fold', width: 1440, height: 900, signedIn: false, appearance: appearance('en') });
  await loginWithMockApi(page);
  const refresh = page.getByRole('button', { name: 'Refresh server state', exact: true });
  // Wide: the actions sit beside the page's title, apart from the app's own actions, and there is no overflow menu.
  await expect(refresh).toBeVisible();
  await expect(page.getByTestId('header-more')).toHaveCount(0);
  expect(await refresh.evaluate((element) => element.closest('.app-header') === null && Boolean(element.closest('.ds-page-header')))).toBe(true);
  await page.setViewportSize({ width: 390, height: 844 });
  const more = page.getByRole('button', { name: 'More actions', exact: true });
  await expect(more).toBeVisible();
  await expect(more).toHaveAttribute('aria-expanded', 'false');
  await expect(refresh).toBeHidden();
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
  await more.click();
  await expect(more).toHaveAttribute('aria-expanded', 'true');
  await expect(page.getByRole('group', { name: 'More actions' })).toBeVisible();
  // The actions in the open menu are header controls, so they are 44 px targets in the compact layout.
  await expectCompactToolbarHitTargets(page);
  await expectAxeClean(page);
  await expectSafeLayout(page);
  const before = mock.calls.length;
  await refresh.click();
  await expect.poll(() => mock.calls.length).toBeGreaterThan(before);
  // Escape closes the menu and returns focus to its trigger.
  await more.focus();
  if ((await more.getAttribute('aria-expanded')) !== 'true') await more.click();
  await page.keyboard.press('Escape');
  await expect(more).toHaveAttribute('aria-expanded', 'false');
  await expect(more).toBeFocused();
  // Wide again: the same actions return to the bar.
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(page.getByTestId('header-more')).toHaveCount(0);
  await expect(refresh).toBeVisible();
});

test('a server that stops answering turns the status bar stale with Retry, and a model that starts is one notification entry', async ({ page }) => {
  let state: 'loading' | 'ready' = 'loading';
  let fail = false;
  await installMockApi(page, 'happy', { catalog: (catalog) => { const next = readyCatalog(catalog); next.items[0].lifecycle.state = state; return next; } });
  let refused = 0;
  await page.route('**/ui-api/v1/operations*', async (route) => { if (fail) { refused += 1; await route.abort('connectionrefused'); } else await route.fallback(); });
  await bootProduct(page, { name: 'status', width: 1440, height: 900, signedIn: false, appearance: appearance('en') });
  await loginWithMockApi(page);
  const bar = page.getByTestId('status-bar');
  // Starting: one status-bar item that reads Preparing, plus one notification entry.
  await expect(bar.getByRole('button', { name: 'alpha Preparing', exact: true })).toBeVisible();
  const toasts = page.getByTestId('toast-stack');
  await expect(toasts.getByTestId('notification-title')).toHaveText(['Preparing alpha']);
  await expectAxeClean(page);
  await expectSafeLayout(page);
  state = 'ready';
  await pageAction(page, 'Refresh server state');
  await expect(bar.getByRole('button', { name: 'alpha Ready', exact: true })).toBeVisible();
  // The same entry is updated in place, not joined by a second one.
  await expect(toasts.getByTestId('notification-title')).toHaveText(['alpha is running']);
  fail = true;
  await pageAction(page, 'Refresh server state');
  await expect(bar).not.toHaveAttribute('data-state', /^(?:ready|partial)$/);
  const recover = bar.getByTestId('status-bar-recover');
  await expect(recover).toHaveText('Retry');
  // Retry asks the server again; while it still refuses, the bar stays in its recovery state.
  const before = refused;
  await recover.click();
  await expect.poll(() => refused).toBeGreaterThan(before);
  await expect(recover).toHaveText('Retry');
  fail = false;
  // The provider also retries on its own, so the action may already be gone when the server answers.
  await expect(async () => {
    if (await recover.count() > 0) await recover.click({ timeout: 1000 }).catch(() => undefined);
    await expect(bar.getByTestId('status-bar-reachability')).toContainText('Server reachable', { timeout: 1000 });
  }).toPass();
  await expect(recover).toHaveCount(0);
});

test('toasts stack bottom right above the status bar, 360 px wide and three at most, with 44 px controls in the compact layout', async ({ page }) => {
  for (const width of [1440, 390]) {
    await bootGallery(page, { name: `toasts-${width}`, width, height: 844, appearance: appearance('en'), tab: 'controls' });
    // dispatchEvent: on a narrow page the growing stack may sit over the gallery button.
    for (let index = 0; index < 5; index += 1) await page.getByTestId('gallery-toast-progress').dispatchEvent('click');
    const stack = page.getByTestId('toast-stack');
    await expect(stack.getByTestId('notification-title')).toHaveCount(3);
    const frame = await stack.evaluate((element) => {
      const rect = element.getBoundingClientRect();
      const bar = document.querySelector('[data-testid="status-bar"]')?.getBoundingClientRect();
      const buttons = Array.from(element.querySelectorAll<HTMLElement>('button')).map((button) => button.getBoundingClientRect()).filter((box) => box.width > 0);
      return { width: rect.width, right: window.innerWidth - rect.right, bottom: rect.bottom, barTop: bar?.top ?? 0, smallest: Math.min(...buttons.map((box) => Math.min(box.width, box.height))) };
    });
    expect(frame.width).toBeLessThanOrEqual(360);
    expect(frame.right).toBeLessThanOrEqual(1);
    expect(frame.bottom).toBeLessThanOrEqual(frame.barTop + 1);
    expect(frame.smallest).toBeGreaterThanOrEqual(width < 1024 ? 44 : 24);
    await expectSafeLayout(page);
  }
});

test('the command palette finds a model by name substring and opens its detail dialog without a model action', async ({ page }) => {
  const mock = await installMockApi(page, 'happy');
  await bootProduct(page, { name: 'palette', width: 1024, height: 768, signedIn: false, appearance: appearance('en') });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'activity'; });
  await expect(page.getByTestId('activity-title')).toBeVisible();
  await page.keyboard.press('Control+K');
  const dialog = page.getByTestId('command-dialog');
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'Gallery' })).toHaveCount(0);
  await expect(dialog.getByTestId('command-new-chat')).toBeVisible();
  await dialog.getByTestId('command-search').fill('LPH');
  await expect(dialog.getByTestId('command-model')).toHaveText(['alpha · Unloaded']);
  await expectAxeClean(page);
  await dialog.getByTestId('command-model').click();
  await expect(dialog).toBeHidden();
  await expect(page).toHaveURL(/#models$/);
  // The model's detail dialog opens on the palette's request (#1918), titled with its name.
  await expect(page.getByRole('dialog', { name: 'alpha', exact: true })).toContainText('alpha');
  await expect(page.getByRole('complementary', { name: 'Model details' })).toHaveCount(0);
  expect(mock.calls.map((call) => call.url).join('\n')).not.toContain('/ui-api/v1/model-actions');
  expect(mock.calls.filter((call) => call.method !== 'GET')).toEqual([]);
});
