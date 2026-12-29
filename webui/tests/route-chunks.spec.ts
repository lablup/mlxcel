import { test, expect } from '@playwright/test';
import { bootProduct, installMockApi, loginWithMockApi, productVariants } from './browser-fixtures';
import { fixtureString } from './strings-fixture';

const settingsChunk = /\/assets\/settings-screen-[^/]+\.js$/;

test('a route chunk that fails to load keeps the shell and recovers on reload', async ({ page }) => {
  await installMockApi(page, 'happy');
  await page.route(settingsChunk, (route) => route.abort());
  await bootProduct(page, productVariants[1]);
  await loginWithMockApi(page);

  await page.evaluate(() => { window.location.hash = '#settings'; });
  await expect(page.getByTestId('route-load-failed-title')).toBeVisible();
  await expect(page.getByTestId('route-load-failed-title')).toContainText(fixtureString('en', 'route.load_failed.title'));
  await expect(page.getByTestId('status-bar')).toBeVisible();
  await expect(page.getByRole('navigation', { name: /Primary navigation/i })).toBeVisible();

  // A reload fetches the chunk again; the browser keeps the failed import until then.
  await page.unroute(settingsChunk);
  await page.getByTestId('route-load-failed-title').getByRole('button', { name: fixtureString('en', 'common.reload') }).click();
  await expect(page.getByTestId('route-load-failed-title')).toHaveCount(0);
  await expect(page.getByRole('tab', { name: 'Appearance', exact: true })).toBeVisible();
});

// These chunks load outside the route's own error boundary, where a failure would take the whole page, and the conversations with it.
for (const chunk of ['command-palette', 'common-metadata', 'common-toasts']) {
  test(`the page stays when the ${chunk} chunk fails to load`, async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await installMockApi(page, 'happy');
    await page.route(new RegExp(`/assets/${chunk}-[^/]+\\.js$`), (route) => route.abort());
    const refused = page.waitForEvent('requestfailed', (request) => request.url().includes(`/assets/${chunk}-`));
    await bootProduct(page, productVariants[1]);
    // Reads the connection details, which are plain when their chunk is missing.
    await loginWithMockApi(page);
    await page.keyboard.press('Control+k');
    const palette = page.getByTestId('command-dialog');
    await expect(palette).toBeVisible();
    if (chunk === 'command-palette') await expect(palette.getByTestId('route-load-failed-title')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(palette).toBeHidden();
    // The screens need the metadata chunk themselves, so without it there is no gallery to raise a notice from.
    if (chunk !== 'common-metadata') {
      await page.evaluate(() => { window.location.hash = '#gallery'; });
      await page.getByTestId('gallery-toast').click();
      await expect(page.getByTestId('toast-stack')).toHaveCount(chunk === 'common-toasts' ? 0 : 1);
    }
    await refused;
    // The page would go only once the failure reaches React, after the request.
    await page.waitForTimeout(500);
    await expect(page.getByTestId('status-bar')).toBeVisible();
    expect(errors).toEqual([]);
  });
}
