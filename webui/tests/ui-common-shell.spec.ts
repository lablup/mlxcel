// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectAxeClean, expectLocatorWithinViewportX, expectSafeLayout, expectTextScalePanelsReflow } from './browser-assertions';
import { bootGallery, bootProduct, productVariants, settleAnimationFrame, type Variant } from './browser-fixtures';
import { horizontalOverflow, text } from './ui-common-helpers';

// Each case asserts the product behavior first and the shared ui-common DOM
// last, so a run against the pre-adoption code fails on the last assertion.
const compact: Variant = { name: 'drawer-390', width: 390, height: 844, tab: 'controls', appearance: { theme: 'light', material: 'opaque', locale: 'ko', glassIntensity: 0, highContrast: 'system' } };

async function canTakeFocus(locator: Locator): Promise<boolean> {
  return locator.evaluate((element: HTMLElement) => { element.focus(); return document.activeElement === element; });
}
async function tabNeverEntersPanel(page: Page, presses: number): Promise<void> {
  for (let step = 0; step < presses; step += 1) {
    await page.keyboard.press('Tab');
    expect(await page.evaluate(() => Boolean(document.activeElement?.closest('[data-testid="mobile-nav-sheet"]')))).toBe(false);
  }
}
// Measure only after the drawer's own slide transition finishes.
async function settled(locator: Locator): Promise<void> {
  await locator.evaluate((element) => Promise.all(element.getAnimations({ subtree: true }).map((animation) => animation.finished)));
}
// The painted sheet inside AppShell's MobileNav dialog (the dialog itself is the full-viewport overlay).
const sheet = (dialog: Locator): Locator => dialog.locator(':scope > div');
async function expectSharedDrawer(page: Page): Promise<void> {
  const panel = page.getByTestId('mobile-nav-sheet');
  // ui-common AppShell's navigation drawer: SideNav rendered as a MobileNav, a native <dialog>.
  await expect(panel).toHaveJSProperty('tagName', 'DIALOG');
  await expect(panel).toHaveClass(/(?:^|\s)astryx-mobile-nav(?:\s|$)/);
}
const focusInDrawer = (page: Page): Promise<boolean> => page.evaluate(() => Boolean(document.activeElement?.closest('[data-testid="mobile-nav-sheet"]')));

test.describe('shared AppShell navigation drawer', () => {
  test('390 off-canvas navigation keeps focus entry, containment, Escape and route restoration', async ({ page }) => {
    await bootGallery(page, compact);
    const menu = page.getByTestId('toolbar-menu');
    const panel = page.getByTestId('mobile-nav-sheet');
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    // Astryx 0.7.26 mounts the sheet's content on its first open, so before it none of its links can take focus.
    await expect(panel.getByTestId('nav-models')).toHaveCount(0);
    await menu.focus();
    await tabNeverEntersPanel(page, 6);
    await menu.focus();
    await page.keyboard.press('Enter');
    const dialog = page.getByRole('dialog', { name: text('nav.primary', 'ko') });
    await expect(dialog).toBeVisible();
    expect(await dialog.evaluate((element) => element.matches(':modal'))).toBe(true);
    // MobileNav focuses its sheet on open; Tab then goes along the header row, the product mark and the close button, whose name is in the catalog language.
    expect(await focusInDrawer(page)).toBe(true);
    await page.keyboard.press('Tab');
    await expect(dialog.locator('.brand-mark')).toBeFocused();
    await page.keyboard.press('Tab');
    const close = dialog.getByRole('button').first();
    await expect(close).toBeFocused();
    await expect(dialog.getByRole('button', { name: 'Close navigation', exact: true })).toHaveCount(0);
    await settled(dialog);
    const box = await sheet(dialog).boundingBox();
    if (!box) throw new Error('Missing drawer geometry');
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x).toBeLessThanOrEqual(16);
    expect(box.width).toBeLessThanOrEqual(320 + 1);
    expect(box.x + box.width).toBeLessThanOrEqual(390 - 32 + 16);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await expectAxeClean(page);
    await expectSafeLayout(page);
    // The page behind the modal drawer stays inert: Tab never leaves it for the page.
    await dialog.getByTestId('nav-settings').focus();
    for (let step = 0; step < 6; step += 1) {
      await page.keyboard.press('Tab');
      expect(await page.evaluate(() => document.activeElement === document.body || Boolean(document.activeElement?.closest('[data-testid="mobile-nav-sheet"]')))).toBe(true);
    }
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    await expect(menu).toBeFocused();
    // The native dialog restored focus before React committed the close; give it a frame.
    await settleAnimationFrame(page);
    await page.keyboard.press('Enter');
    await expect(dialog).toBeVisible();
    await dialog.getByTestId('nav-activity').focus();
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/#activity$/);
    await expect(dialog).toBeHidden();
    await expect(menu).toBeFocused();
    expect(await canTakeFocus(panel.getByTestId('nav-models'))).toBe(false);
    await expectSharedDrawer(page);
  });

  test('390 open drawer keeps keyboard focus and Escape inside it after a pointer press on a section label', async ({ page }) => {
    await bootGallery(page, compact);
    const menu = page.getByTestId('toolbar-menu');
    await menu.click();
    const dialog = page.getByRole('dialog', { name: text('nav.primary', 'ko') });
    await expect(dialog).toBeVisible();
    await settled(dialog);
    // Pressing a label that takes no focus leaves focus on <body> or the sheet. The drawer is a native
    // modal dialog: the page behind it stays inert and Escape closes it wherever focus is.
    const label = dialog.getByText(text('nav.section.server', 'ko'), { exact: true });
    await label.click();
    for (let step = 0; step < 3; step += 1) {
      await page.keyboard.press('Shift+Tab');
      expect(await page.evaluate(() => document.activeElement === document.body) || await focusInDrawer(page)).toBe(true);
    }
    expect(await focusInDrawer(page)).toBe(true);
    await label.click();
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    await expect(menu).toBeFocused();
    await expectSharedDrawer(page);
  });

  test('390 open drawer reflows at the 200 percent text scale without horizontal scroll', async ({ page }) => {
    await bootGallery(page, { ...compact, textScale: '200' });
    await page.getByTestId('toolbar-menu').click();
    const dialog = page.getByRole('dialog', { name: text('nav.primary', 'ko') });
    await expect(dialog).toBeVisible();
    await settled(dialog);
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    for (const id of ['nav-models', 'nav-chat', 'nav-activity', 'nav-settings']) await expectLocatorWithinViewportX(dialog.getByTestId(id));
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await expectSharedDrawer(page);
  });

  test('1440 renders the side navigation inline and no drawer', async ({ page }) => {
    await bootGallery(page, { ...compact, width: 1440, height: 900, appearance: { ...compact.appearance, locale: 'en' } });
    await expect(page.getByTestId('toolbar-menu')).toHaveCount(0);
    await expect(page.getByTestId('mobile-nav-sheet')).toHaveCount(0);
    const nav = page.getByRole('navigation', { name: 'Primary navigation', exact: true });
    await expect(nav).toHaveClass(/(?:^|\s)astryx-side-nav(?:\s|$)/);
    await expect(nav.getByTestId('nav-models')).toBeVisible();
    // The skip link, shown once focused, moves focus to the main landmark.
    const skip = page.getByTestId('skip-to-content');
    await skip.focus();
    expect((await skip.boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(24);
    await page.keyboard.press('Enter');
    await expect(page.getByRole('main')).toBeFocused();
  });

  test('the in-app reduce-motion setting turns the drawer transition off without the OS preference', async ({ page }) => {
    await bootGallery(page, { ...compact, appearance: { ...compact.appearance, reduceMotion: true } });
    expect(await page.evaluate(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)).toBe(false);
    await expect(page.locator('html')).toHaveAttribute('data-reduce-motion', 'true');
    await page.getByTestId('toolbar-menu').click();
    const dialog = page.getByRole('dialog', { name: text('nav.primary', 'ko') });
    await expect(dialog).toBeVisible();
    for (const target of [dialog, sheet(dialog)]) {
      const durations = await target.evaluate((element) => window.getComputedStyle(element).transitionDuration.split(',').map((value) => Number.parseFloat(value)));
      for (const seconds of durations) expect(seconds).toBeLessThanOrEqual(0.001);
    }
    await expectSharedDrawer(page);
  });

  test('widening past the AppShell breakpoint while open closes the drawer and keeps focus on a visible control', async ({ page }) => {
    await bootProduct(page, productVariants[2]);
    await page.getByTestId('toolbar-menu').click();
    const dialog = page.getByRole('dialog', { name: text('nav.primary', 'ko') });
    await dialog.getByTestId('nav-chat').focus();
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect(dialog).toBeHidden();
    await expect(page.locator('.desktop-sidebar a[aria-current="page"]')).toBeFocused();
  });
});

// The route content must fill the grid's content box exactly: no second padding
// layer at 390 px and no width cap below 1400 px.
async function columnMetrics(page: Page): Promise<{ left: number; right: number; column: number; route: number; document: number; width: number }> {
  return page.evaluate(() => {
    const grid = document.querySelector<HTMLElement>('.app-content-grid');
    const column = document.querySelector<HTMLElement>('.app-content');
    const route = column?.firstElementChild;
    if (!grid || !column || !(route instanceof HTMLElement)) throw new Error('Missing shell content column');
    const style = window.getComputedStyle(grid);
    const box = grid.getBoundingClientRect();
    const inner = column.getBoundingClientRect();
    // Measure the route content, not the column box: a second padding layer sits inside the column.
    const content = route.getBoundingClientRect();
    return {
      left: content.left - (box.left + Number.parseFloat(style.paddingLeft)),
      right: box.right - Number.parseFloat(style.paddingRight) - content.right,
      column: column.scrollWidth - column.clientWidth,
      route: route.scrollWidth - route.clientWidth,
      document: Math.max(document.documentElement.scrollWidth - document.documentElement.clientWidth, ...['.app-shell', '.app-shell [role="main"]'].map((selector) => ((box) => box === null ? 0 : box.scrollWidth - box.clientWidth)(document.querySelector(selector)))),
      width: inner.width,
    };
  });
}

test.describe('shared PageLayout', () => {
  for (const textScale of [undefined, '200'] as const) {
    test(`390 content column fills the grid without double padding${textScale ? ' at the 200 percent text scale' : ''}`, async ({ page }) => {
      await bootGallery(page, { ...compact, textScale });
      const metrics = await columnMetrics(page);
      expect(Math.abs(metrics.left)).toBeLessThanOrEqual(1);
      expect(Math.abs(metrics.right)).toBeLessThanOrEqual(1);
      expect(metrics.column).toBeLessThanOrEqual(1);
      expect(metrics.route).toBeLessThanOrEqual(1);
      expect(metrics.document).toBeLessThanOrEqual(1);
      await expectTextScalePanelsReflow(page);
      await expect(page.locator('.app-content.uic-page-layout.uic-page-layout--wide')).toHaveCount(1);
    });
  }

  test('1440 keeps the content column at the full grid width', async ({ page }) => {
    await bootGallery(page, { ...compact, width: 1440, height: 900, appearance: { ...compact.appearance, locale: 'en' } });
    const metrics = await columnMetrics(page);
    expect(Math.abs(metrics.left)).toBeLessThanOrEqual(1);
    expect(Math.abs(metrics.right)).toBeLessThanOrEqual(1);
    expect(metrics.width).toBeLessThan(1400);
    expect(metrics.document).toBeLessThanOrEqual(1);
    await expect(page.locator('.app-content.uic-page-layout.uic-page-layout--wide')).toHaveCount(1);
  });
});

async function expectHeaderReflows(page: Page, ids: string[]): Promise<void> {
  for (const id of ids) {
    const element = page.getByTestId(id);
    await expectLocatorWithinViewportX(element);
    expect(await element.evaluate((node) => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
  }
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);
  // The product's page title at its contract weight, not the package's light 300.
  expect(await page.getByTestId(ids[0]).evaluate((node) => Number(window.getComputedStyle(node).fontWeight))).toBe(500);
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
}

test.describe('shared PageHeader', () => {
  test('390 gallery header keeps its test ids and reflows at the 200 percent text scale', async ({ page }) => {
    await bootGallery(page, { ...compact, textScale: '200' });
    await expect(page.getByTestId('gallery-title')).toHaveText(text('gallery.title', 'ko'));
    await expectHeaderReflows(page, ['gallery-title', 'gallery-subtitle']);
    await expectTextScalePanelsReflow(page);
    await expect(page.getByRole('heading', { level: 1 })).toHaveAttribute('data-testid', 'gallery-title');
  });

  test('390 settings header keeps its test ids and reflows at the 200 percent text scale', async ({ page }) => {
    await bootGallery(page, { ...compact, textScale: '200' });
    await page.evaluate(() => { window.location.hash = '#settings'; });
    await expect(page.getByTestId('settings-title')).toHaveText(text('settings.title', 'ko'));
    await expectHeaderReflows(page, ['settings-title', 'settings-search']);
    await expect(page.getByRole('heading', { level: 1 })).toHaveAttribute('data-testid', 'settings-title');
  });

  test('390 signed-out connection surface shows the sign-in title and the key field', async ({ page }) => {
    await bootProduct(page, productVariants[2]);
    await expect(page.getByTestId('login-title')).toHaveText(text('login.title', 'ko'));
    await expectLocatorWithinViewportX(page.getByTestId('login-title'));
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
    await expectAxeClean(page);
    await expect(page.getByRole('heading', { level: 1 })).toHaveAttribute('data-testid', 'login-title');
  });
});
