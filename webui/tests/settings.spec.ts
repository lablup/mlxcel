import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { bootProduct, installMockApi, loginWithMockApi, productVariants } from './browser-fixtures';
import { expectAxeClean, expectSafeLayout } from './browser-assertions';
import { fixtureString, localizedPair } from './strings-fixture';

function fixture(name: string): Record<string, unknown> { const data = JSON.parse(readFileSync(new URL(`../../tests/fixtures/webui/examples/${name}`, import.meta.url), 'utf8')) as Record<string, unknown>; delete data.$schemaName; return data; }
const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

// A ready model whose /settings carries one of each schema kind, with the f32 widening the server really sends.
async function installReadyModel(page: Page): Promise<{ calls: { path: string; method: string; autoload: string | null }[]; entry: { identity: { id: string; display_name: string } } }> {
  const calls: { path: string; method: string; autoload: string | null }[] = [];
  page.on('request', (request) => { const url = new URL(request.url()); calls.push({ path: url.pathname, method: request.method(), autoload: url.searchParams.get('autoload') }); });
  await installMockApi(page, 'happy');
  const bootstrap = fixture('bootstrap.model-free.json');
  bootstrap.features = [...new Set([...bootstrap.features as string[], 'settings'])];
  (bootstrap.server as Record<string, unknown>).mode = 'router_pool';
  const catalog = fixture('catalog.page.json');
  const entry = (catalog.items as { identity: { id: string; display_name: string; revision: number }; capabilities: Record<string, unknown>[]; lifecycle: Record<string, unknown> }[])[0];
  entry.lifecycle = { ...entry.lifecycle, state: 'ready', worker_exit_observed: false };
  catalog.server_instance_id = (bootstrap.server as {server_instance_id: string}).server_instance_id;
  const runtime = fixture('runtime.snapshot.json'); runtime.model_id = entry.identity.id; runtime.server_instance_id = catalog.server_instance_id; runtime.revision = entry.identity.revision; runtime.snapshot_sequence = catalog.snapshot_sequence;
  // The production shared client validates each complete canonical response before UI rendering.
  await page.route('**/ui-api/v1/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = path.endsWith('/bootstrap') ? bootstrap : path.endsWith('/catalog') ? catalog : path.endsWith('/runtime') ? runtime : null;
    if (body === null) await route.fallback(); else await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
  });
  await page.route('**/props?*', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ default_generation_settings: { n_ctx: 2048 }, total_slots: 1, kv_cache_mode: 'fp16', geometry: { kv_unified: false } }) }));
  const schema = [
    { name: 'default_temperature', type: 'float', default: 0.800000011920929, mutable: true, allowed: null, help: 'Temperature for future requests' },
    { name: 'default_seed', type: 'int_or_null', default: null, mutable: true, allowed: null, help: 'Random seed used when a request omits one; null is random.' },
    { name: 'diffusion_sampler', type: 'str', default: 'entropy-bound', mutable: true, allowed: ['entropy-bound', 'confidence-threshold'], help: 'Default sampler' },
    { name: 'default_dry_sequence_breakers', type: 'array', default: ['\n'], mutable: true, allowed: null, help: 'Breakers' },
    { name: 'lang_bias_config', type: 'object_or_null', default: null, mutable: true, allowed: null, help: 'Language bias' },
    { name: 'n_parallel', type: 'int', default: 1, mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'scheduler or channel geometry is fixed at startup; restart required' },
    { name: 'kv_unified', type: 'bool', default: false, mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'scheduler or channel geometry is fixed at startup; restart required' },
    { name: 'model_alias', type: 'str_or_null', default: null, mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'fixed for the loaded model provider; restart required' },
    // Enum spellings, a boolean and plain lists, shaped as src/server/runtime_settings_values.rs sends them (#2419).
    { name: 'model_aliases', type: 'array', default: [], mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'fixed for the loaded model provider; restart required' },
    { name: 'model_tags', type: 'array', default: [], mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'fixed for the loaded model provider; restart required' },
    { name: 'serving_mode', type: 'str', default: 'hybrid', mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'distributed topology is fixed at startup; restart required' },
    { name: 'tensor_parallel', type: 'object', default: { tp_size: 1, moe_mode: 'expert_parallel', embedding_mode: 'replicated', lm_head_mode: 'replicated' }, mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'distributed topology is fixed at startup; restart required' },
    { name: 'cors_policy', type: 'object', default: { origin_policy: 'allow_list', origins: ['http://localhost:5173'], methods: 'GET, POST', headers: 'Authorization, Content-Type', credentials: false }, mutable: false, allowed: null, help: 'Startup server configuration.', reason: 'HTTP middleware is fixed at startup; restart required' },
  ];
  const current = { default_temperature: 0.800000011920929, default_seed: null, diffusion_sampler: 'entropy-bound', default_dry_sequence_breakers: ['\n'], lang_bias_config: null, n_parallel: 1, kv_unified: false, model_alias: null, model_aliases: ['qwen3-0.6b-4bit'], model_tags: [] };
  await page.route('**/settings?*', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ schema, current, fingerprint: 'a'.repeat(64) }) }));
  return { calls, entry };
}

for (const width of [390, 1440]) {
  test(`scoped Settings selects a ready model without autoload at ${width}`, async ({ page }) => {
    const { calls, entry } = await installReadyModel(page);
    await bootProduct(page, { ...productVariants[0], width, height: 900 });
    await loginWithMockApi(page);
    await page.evaluate(() => { window.location.hash = '#settings'; });
    await expect(tab(page, 'Appearance')).toHaveAttribute('aria-selected', 'true');
    await expect(page.getByTestId('settings-appearance')).toHaveText(fixtureString('en', 'settings.browser_only'));
    await expectAxeClean(page); await expectSafeLayout(page);
    await tab(page, 'Model').click();
    await expect(page).toHaveURL(/#settings\/model$/);
    expect(calls.some((call) => call.path === '/props' || call.path === '/settings')).toBe(false);
    await page.getByTestId('settings-model-selector').getByRole('combobox').click();
    await page.getByRole('option', { name: `${entry.identity.display_name} · ${fixtureString('en', 'models.status.ready')}`, exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Loaded model · live server values' })).toBeVisible();
    // Typed controls: an f32 float reads as typed, an enum is a Select, a null value is an unset toggle, never the text null.
    await expect(page.getByLabel('Temperature', { exact: true })).toHaveValue('0.8');
    // Groups other than Sampling sit one drill-down level in; Apply stays above the level.
    await expect(page.getByTestId('setting-diffusion_sampler')).toBeHidden();
    await page.getByTestId('settings-drill-model-live-diffusion').click();
    await expect(page.getByRole('heading', { name: fixtureString('en', 'settings.live.group.diffusion'), exact: true })).toBeFocused();
    await expect(page.getByTestId('setting-diffusion_sampler').getByRole('combobox')).toBeVisible();
    await expect(page.getByRole('button', { name: fixtureString('en', 'settings.live.apply'), exact: true })).toBeVisible();
    await expectAxeClean(page); await expectSafeLayout(page);
    await page.getByTestId('settings-level-back').click();
    await expect(page.getByTestId('settings-drill-model-live-diffusion').getByRole('button')).toBeFocused();
    await expect(page.getByTestId('setting-default_seed-unset')).toBeChecked();
    await expect(page.getByTestId('setting-default_seed')).toHaveValue('');
    await expect(page.getByTestId('setting-default_seed')).toBeDisabled();
    expect(await page.getByRole('main').evaluate((element) => /\bnull\b/.test((element as HTMLElement).innerText) || [...element.querySelectorAll('input, textarea')].some((field) => /\bnull\b/.test((field as HTMLInputElement).value)))).toBe(false);
    await expectAxeClean(page); await expectSafeLayout(page);
    await tab(page, 'Server').click();
    await expect(page.getByTestId('settings-context-n-ctx')).toHaveText('2,048');
    // Startup values carry catalog labels; the raw field name is not a visible label (#2334).
    await expect(page.getByTestId('settings-startup-values')).toContainText(fixtureString('en', 'settings.startup.n_parallel'));
    await expect(page.getByTestId('settings-startup-values')).not.toContainText('n_parallel');
    await expectAxeClean(page); await expectSafeLayout(page);
    await tab(page, 'Requests').click();
    await expect(page.getByTestId('settings-requests-server')).toHaveText(fixtureString('en', 'settings.requests.server_from', { model: entry.identity.display_name }));
    await expect(page.locator('.ds-field').filter({ has: page.getByTestId('settings-request-temperature') })).toContainText('Next request: 0.8 (server default)');
    // Choosing is saving: there is no Save button for browser-local values.
    await page.getByLabel('Temperature', { exact: true }).fill('0.5');
    await expect(page.locator('.ds-field').filter({ has: page.getByTestId('settings-request-temperature') })).toContainText('Next request: 0.5 (session default)');
    await expect(page.getByRole('button', { name: /save/i })).toHaveCount(0);
    const observation = calls.filter((call) => call.path === '/props' || call.path === '/settings' || call.path === '/ui-api/v1/runtime');
    expect(observation.length).toBeGreaterThanOrEqual(2); expect(observation.every((call) => call.autoload === 'false' && call.method === 'GET')).toBe(true);
    expect(calls.some((call) => call.path === '/ui-api/v1/model-actions' || call.path.startsWith('/v1/'))).toBe(false);
    await page.getByRole('button', { name: 'Reset request defaults…', exact: true }).click();
    await expect(page.getByRole('dialog')).toBeVisible(); await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toBeHidden();
    await expect(page.getByRole('button', { name: 'Reset request defaults…', exact: true })).toBeFocused();
    await expectAxeClean(page); await expectSafeLayout(page);
    await page.getByTestId('toolbar-logout').click();
    await expect(page.getByRole('heading', { name: 'Generation · next request' })).toBeVisible();
    await tab(page, 'Model').click();
    await expect(page.getByRole('heading', { name: 'Next run · browser profile' })).toHaveCount(0);
    await expect(page.getByText(fixtureString('en', 'settings.server.unavailable.title'), { exact: true })).toBeVisible();
  });
}

test('#settings/server opens the Server tab directly and Back leaves Settings', async ({ page }) => {
  await installReadyModel(page);
  await bootProduct(page, productVariants[1]);
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = '#settings/server'; });
  await expect(tab(page, 'Server')).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByTestId('settings-title')).toBeVisible();
  for (const name of ['Model', 'Requests', 'Appearance']) {
    await tab(page, name).click();
    await expect(tab(page, name)).toHaveAttribute('aria-selected', 'true');
  }
  await expect(page).toHaveURL(/#settings\/appearance$/);
  await page.goBack();
  await expect(page).toHaveURL(/#models$/);
  await expect(page.getByTestId('settings-title')).toHaveCount(0);
});

// Read-only values are user copy too (#2419): an enum reads as its label, a boolean as yes or no,
// a plain list as one line; the wire spelling appears only inside a disclosure.
for (const [variant, locale] of [[productVariants[1], 'en'], [productVariants[3], 'ko']] as const) {
  test(`Settings > Server shows display text, not wire spellings (${locale}, ${variant.width})`, async ({ page }) => {
    const { entry } = await installReadyModel(page);
    await bootProduct(page, variant);
    await loginWithMockApi(page);
    await page.evaluate(() => { window.location.hash = '#settings/server'; });
    await page.getByTestId('settings-model-selector').getByRole('combobox').click();
    await page.getByRole('option', { name: `${entry.identity.display_name} · ${fixtureString(locale, 'models.status.ready')}`, exact: true }).click();
    const values = page.getByTestId('settings-startup-values');
    const cell = (field: string, sub?: string) => sub === undefined ? values.locator(`> dl > [data-setting="${field}"] > dd`) : values.locator(`> dl > [data-setting="${field}"] .settings-subvalues > dl > [data-setting="${sub}"] > dd`);
    await expect(cell('serving_mode')).toHaveText(fixtureString(locale, 'settings.startup.serving_mode.values.hybrid'));
    await expect(cell('tensor_parallel', 'moe_mode')).toHaveText(fixtureString(locale, 'settings.startup.tensor_parallel.moe_mode.values.expert_parallel'));
    await expect(cell('cors_policy', 'origin_policy')).toHaveText(fixtureString(locale, 'settings.startup.cors_policy.origin_policy.values.allow_list'));
    await expect(cell('cors_policy', 'credentials')).toHaveText(fixtureString(locale, 'settings.value.no'));
    await expect(cell('kv_unified')).toHaveText(fixtureString(locale, 'settings.value.no'));
    await expect(cell('model_aliases')).toHaveText('qwen3-0.6b-4bit');
    await expect(cell('model_tags')).toHaveText(fixtureString(locale, 'settings.value.unset'));
    await expect(page.getByTestId('settings-context-values')).toContainText(fixtureString(locale, 'settings.startup.kv_cache_mode.values.fp16'));
    // innerText skips closed disclosures, so this is what a reader sees.
    const shown = await page.getByRole('main').evaluate((element) => (element as HTMLElement).innerText);
    for (const spelling of ['hybrid', 'expert_parallel', 'allow_list', 'replicated']) expect(shown).not.toContain(spelling);
    expect(shown).not.toMatch(/\b(true|false)\b|\[\]|\["/);
    await expectAxeClean(page); await expectSafeLayout(page);
  });
}

test('Settings tabs follow the arrow keys', async ({ page }) => {
  await installMockApi(page, 'happy');
  await bootProduct(page, productVariants[1]);
  await page.evaluate(() => { window.location.hash = '#settings'; });
  await tab(page, 'Appearance').focus();
  await page.keyboard.press('ArrowRight');
  await expect(tab(page, 'Requests')).toBeFocused();
  await expect(tab(page, 'Requests')).toHaveAttribute('aria-selected', 'true');
  await expect(page).toHaveURL(/#settings\/requests$/);
  await page.keyboard.press('End');
  await expect(tab(page, 'Server')).toBeFocused();
  await expect(page).toHaveURL(/#settings\/server$/);
});

test('Settings renders catalog copy in Korean', async ({ page }) => {
  await installMockApi(page, 'happy');
  await bootProduct(page, productVariants[3]);
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = '#settings/requests'; });
  await expect(page.getByRole('heading', { name: localizedPair('ko', 'settings.generation.title').shown, exact: true })).toBeVisible();
  for (const key of ['settings.generation.title', 'settings.level.requests_advanced.description', 'settings.section.requests.description', 'settings.section.appearance', 'settings.section.server']) {
    const { shown, hidden } = localizedPair('ko', key);
    await expect(page.getByText(shown, { exact: true }).first()).toBeVisible();
    await expect(page.getByText(hidden, { exact: true })).toHaveCount(0);
  }
  await page.getByRole('button', { name: fixtureString('ko', 'settings.generation.reset_open'), exact: true }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect(page.getByRole('dialog').getByTestId('dialog-close')).toHaveAccessibleName(fixtureString('ko', 'common.close'));
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toBeHidden();
  await tab(page, fixtureString('ko', 'settings.section.model')).click();
  const profile = localizedPair('ko', 'settings.profile.title');
  await expect(page.getByRole('heading', { name: profile.shown, exact: true })).toBeVisible();
  await expect(page.getByText(profile.hidden, { exact: true })).toHaveCount(0);
  await expectAxeClean(page); await expectSafeLayout(page);
});

// One setting per row: the control sits on the inline end of a wide panel and below its label in a panel narrower than 38 rem.
for (const [width, stacked] of [[390, true], [1024, false], [1440, false]] as const) {
  test(`Settings rows ${stacked ? 'stack' : 'keep the control on the inline end'} at ${width}`, async ({ page }) => {
    await installMockApi(page, 'happy');
    await bootProduct(page, { ...productVariants[0], width, height: 900 });
    await page.evaluate(() => { window.location.hash = '#settings/appearance'; });
    const row = page.locator('[data-setting-row="appearance.theme"]');
    await expect(row).toBeVisible();
    const geometry = await row.evaluate((element) => {
      const label = element.querySelector('.ds-common-select-label')?.getBoundingClientRect();
      const control = element.querySelector('[role="combobox"]')?.getBoundingClientRect();
      const panel = element.closest('.settings-screen')?.getBoundingClientRect();
      const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
      return label && control && panel ? { below: control.top >= label.bottom - 1, after: control.left >= label.right - 1, panelRem: panel.width / rem } : null;
    });
    expect(geometry).not.toBeNull();
    // The container query, not the viewport, decides: the panel width says which side of 38 rem it is on.
    expect(geometry?.panelRem ?? 0).toBeLessThan(stacked ? 38 : Number.POSITIVE_INFINITY);
    if (!stacked) expect(geometry?.panelRem ?? 0).toBeGreaterThanOrEqual(38);
    expect(geometry?.below).toBe(stacked);
    expect(geometry?.after).toBe(!stacked);
    await expectAxeClean(page); await expectSafeLayout(page);
  });
}

test('Settings search reaches a row by keyboard in English and Korean, and an appearance choice survives a reload', async ({ page }) => {
  await installMockApi(page, 'happy');
  await bootProduct(page, productVariants[1]);
  await page.evaluate(() => { window.location.hash = '#settings/requests'; });
  const search = page.getByTestId('settings-search');
  await search.focus();
  await page.keyboard.type(fixtureString('ko', 'settings.color_scheme'));
  await expect(page.getByTestId('settings-search-results')).toContainText(fixtureString('en', 'settings.color_scheme'));
  await expect(page.getByRole('tablist')).toBeHidden();
  await expectAxeClean(page); await expectSafeLayout(page);
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/#settings\/appearance$/);
  const scheme = page.getByTestId('settings-color-scheme').getByRole('combobox');
  await expect(scheme).toBeFocused();
  // Choosing is saving: pick Dark from the keyboard, then reload.
  await page.keyboard.press('Enter');
  await page.getByRole('option', { name: fixtureString('en', 'settings.color_scheme.dark'), exact: true }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  // bootProduct seeds the stored appearance on every load of its page, so reload in a second page of the same browser context.
  const reloaded = await page.context().newPage();
  await reloaded.goto('/#settings/appearance');
  await expect(reloaded.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(reloaded.getByTestId('settings-color-scheme')).toContainText(fixtureString('en', 'settings.color_scheme.dark'));
  await reloaded.close();
  // Nothing matches: the empty state carries its recovery action.
  await search.fill('zzzz no such setting');
  await expect(page.getByTestId('settings-search-empty')).toBeVisible();
  // The field no longer points at a results list that is gone.
  await expect(search).not.toHaveAttribute('aria-controls', /.+/);
  await expectAxeClean(page);
  await page.getByTestId('settings-search-empty').getByRole('button', { name: fixtureString('en', 'settings.search.clear'), exact: true }).click();
  await expect(search).toBeFocused();
  await expect(page.getByRole('tablist')).toBeVisible();
});

