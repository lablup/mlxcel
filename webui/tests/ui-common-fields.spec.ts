// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { expect, test, type Locator, type Page } from '@playwright/test';
import { bootProduct, installMockApi, loginWithMockApi, productVariants } from './browser-fixtures';
import { fixtureString } from './strings-fixture';

const t = (key: string, values?: Record<string, string>): string => fixtureString('ko', key, values);

async function open(page: Page, hash: string): Promise<void> {
  await installMockApi(page);
  const variant = productVariants[0];
  await bootProduct(page, { ...variant, appearance: { ...variant.appearance, locale: 'ko' } });
  await loginWithMockApi(page);
  await page.evaluate((target) => { window.location.hash = target; }, hash);
}

// Types "한글" through the browser's IME path, so a field that rewrites its value mid-composition
// (and breaks the syllable) shows it. The Enter a composing IME owns arrives between the two syllables.
async function composeKorean(page: Page, field: Locator): Promise<void> {
  const cdp = await page.context().newCDPSession(page);
  await field.focus();
  for (const text of ['ㅎ', '하', '한']) await cdp.send('Input.imeSetComposition', { text, selectionStart: text.length, selectionEnd: text.length });
  await field.dispatchEvent('keydown', { key: 'Enter', isComposing: true });
  await cdp.send('Input.insertText', { text: '한' });
  for (const text of ['ㄱ', '그', '글']) await cdp.send('Input.imeSetComposition', { text, selectionStart: text.length, selectionEnd: text.length });
  await cdp.send('Input.insertText', { text: '글' });
  await cdp.detach();
}

test.describe('Korean composition in the shared text fields', () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'Composition is driven through the Chrome DevTools Protocol.');

  test('settings search', async ({ page }) => {
    await open(page, 'settings');
    const field = page.getByTestId('settings-search');
    await composeKorean(page, field);
    await expect(field).toHaveValue('한글');
    await expect(field).toBeFocused();
  });

  test('model search', async ({ page }) => {
    await open(page, 'models');
    const field = page.locator('.models-toolbar .ds-search input');
    await composeKorean(page, field);
    await expect(field).toHaveValue('한글');
    await expect(field).toBeFocused();
  });

  test('session key, which stays masked and does not submit', async ({ page }) => {
    await installMockApi(page);
    const variant = productVariants[0];
    await bootProduct(page, { ...variant, appearance: { ...variant.appearance, locale: 'ko' } });
    const field = page.getByLabel(t('login.token.label'), { exact: true });
    await composeKorean(page, field);
    await expect(field).toHaveValue('한글');
    await expect(field).toBeFocused();
    await expect(field).toHaveAttribute('type', 'password');
  });

  test('a number field keeps the text and refuses it', async ({ page }) => {
    await open(page, 'settings/requests');
    const field = page.getByTestId('settings-request-temperature');
    await composeKorean(page, field);
    await expect(field).toHaveValue('한글');
    await expect(field).toBeFocused();
    await expect(field).toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('.ds-field').filter({ has: field })).toContainText(t('settings.requests.not_saved'));
  });

  test('command palette input keeps the palette open', async ({ page }) => {
    await open(page, 'models');
    await page.keyboard.press('Control+k');
    const palette = page.getByTestId('command-dialog');
    const field = palette.getByRole('combobox');
    await composeKorean(page, field);
    await expect(field).toHaveValue('한글');
    await expect(palette).toBeVisible();
    expect(await page.evaluate(() => window.location.hash)).toBe('#models');
  });
});

test('the command palette closes on Escape and returns focus to its opener', async ({ page }) => {
  await open(page, 'models');
  const opener = page.getByRole('button', { name: t('toolbar.command'), exact: true });
  const palette = page.getByTestId('command-dialog');
  for (let pass = 0; pass < 2; pass++) {
    await opener.click();
    await expect(palette.getByRole('combobox')).toBeFocused();
    await expect(palette.getByRole('combobox')).toHaveValue('');
    await palette.getByRole('combobox').fill('설정');
    await page.keyboard.press('Escape');
    await expect(palette).toBeHidden();
    await expect(opener).toBeFocused();
  }
});
