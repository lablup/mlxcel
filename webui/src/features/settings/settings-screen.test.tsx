// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { beforeAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App, routeFromHash, preloadRoutes } from '../../app';
import { WebUiProvider } from '../../state';
import { t } from '../../i18n/catalog';
import { visibleText } from '../../test-dom';
import { STATIC_INDEX } from './settings-index';

// Split routes (Chat, Activity, Settings, the gallery) render without suspending once loaded.
beforeAll(async () => { await preloadRoutes(); });

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() });
  localStorage.clear();
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
});
afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals(); Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView'); window.history.replaceState(null, '', '/webui/#models'); });

async function renderAt(hash: string): Promise<void> {
  window.history.replaceState(null, '', `/webui/${hash}`);
  await act(async () => root.render(<WebUiProvider fetchImpl={(() => { throw new Error('Unexpected API request'); }) as typeof fetch}><App /></WebUiProvider>));
}
const activeTab = (): string => visibleText(host.querySelector('[role="tab"][aria-selected="true"]'));
const description = (): string | null | undefined => host.querySelector('.ds-page-description')?.textContent;

describe('Settings route sections', () => {
  it('parses #settings/<section> into the settings route with that section', async () => {
    expect(routeFromHash('#settings/model')).toEqual({ route: 'settings', section: 'model' });
    expect(routeFromHash('#settings/server')).toEqual({ route: 'settings', section: 'server' });
    expect(routeFromHash('#/settings/requests')).toEqual({ route: 'settings', section: 'requests' });
  });

  it('opens Appearance for a bare #settings or a section this build does not know', async () => {
    expect(routeFromHash('#settings')).toEqual({ route: 'settings', section: 'appearance' });
    expect(routeFromHash('#settings/')).toEqual({ route: 'settings', section: 'appearance' });
    expect(routeFromHash('#settings/bogus')).toEqual({ route: 'settings', section: 'appearance' });
    expect(routeFromHash('#settings/model/extra')).toEqual({ route: 'settings', section: 'appearance' });
  });

  it('leaves every other route as before', async () => {
    expect(routeFromHash('#chat')).toEqual({ route: 'chat', section: 'appearance' });
    expect(routeFromHash('#chat/model')).toEqual({ route: 'models', section: 'appearance' });
    expect(routeFromHash('')).toEqual({ route: 'models', section: 'appearance' });
  });

  it('renders the four tabs, opens #settings/server directly under the one page title', async () => {
    await renderAt('#settings/server');
    expect([...host.querySelectorAll('[role="tab"]')].map((tab) => visibleText(tab))).toEqual(['Appearance', 'Requests', 'Model', 'Server']);
    expect(activeTab()).toBe('Server');
    expect(host.querySelectorAll('h1')).toHaveLength(1);
    expect(description()).toBeUndefined();
    expect(host.querySelector('.settings-storage-note')).toBeNull();
    // Signed out: the server tab explains itself instead of reading anything.
    expect(host.textContent).toContain(t('en', 'settings.server.unavailable.title'));
  });

  it('switches tabs by replacing the hash, so Back leaves Settings instead of stepping through tabs', async () => {
    await renderAt('#settings');
    expect(activeTab()).toBe('Appearance');
    expect(description()).toBeUndefined();
    // Where the choices are kept is said under them.
    expect(host.querySelector('.settings-storage-note')?.textContent).toBe(t('en', 'settings.browser_only'));
    const depth = window.history.length;
    const push = vi.spyOn(window.history, 'pushState');
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Model')?.click());
    expect(window.location.hash).toBe('#settings/model');
    expect(activeTab()).toBe('Model');
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Requests')?.click());
    expect(window.location.hash).toBe('#settings/requests');
    expect(host.querySelector('.settings-storage-note')?.textContent).toBe(t('en', 'settings.section.requests.description'));
    expect(window.history.length).toBe(depth);
    expect(push).not.toHaveBeenCalled();
  });

  it('follows a hash change to another section, as a link to #settings/model does', async () => {
    await renderAt('#settings');
    await act(async () => { window.history.replaceState(null, '', '#settings/model'); window.dispatchEvent(new HashChangeEvent('hashchange')); });
    expect(activeTab()).toBe('Model');
  });

  it('keeps the appearance controls on the Appearance tab', async () => {
    await renderAt('#settings/appearance');
    for (const id of ['settings-theme', 'settings-color-scheme', 'settings-material', 'settings-locale', 'settings-high-contrast', 'settings-glass-intensity', 'settings-reduce-motion', 'settings-reduce-transparency']) expect(host.querySelector(`[data-testid="${id}"]`), id).not.toBeNull();
    await act(async () => host.querySelector<HTMLInputElement>('[data-testid="settings-reduce-motion"]')?.click());
    expect(document.documentElement.dataset.reduceMotion).toBe('true');
  });
});

const search = (): HTMLInputElement => host.querySelector<HTMLInputElement>('[data-testid="settings-search"]') as HTMLInputElement;
async function typeInto(input: HTMLInputElement, value: string): Promise<void> {
  await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, value); input.dispatchEvent(new Event('input', { bubbles: true })); });
}
const key = async (target: Element, name: string): Promise<void> => { await act(async () => { target.dispatchEvent(new KeyboardEvent('keydown', { key: name, bubbles: true, cancelable: true })); }); };
// Search moves focus on the next animation frames, once the row it names is rendered.
const frames = async (): Promise<void> => { await act(async () => { await new Promise((resolve) => setTimeout(resolve, 80)); }); };
const row = (anchor: string): HTMLElement | null => host.querySelector(`[data-setting-row="${anchor}"]`);
const visible = (element: Element | null): boolean => element !== null && element.closest('[hidden]') === null;
const resultLabels = (): string[] => [...host.querySelectorAll('.settings-result .settings-result-label')].map((item) => item.textContent ?? '');

describe('Settings search', () => {
  it('filters rows across sections in English and Korean, then opens the row and focuses its control', async () => {
    await renderAt('#settings/requests');
    await typeInto(search(), 'contrast');
    expect(host.querySelector('[data-testid="settings-search-results"]')).not.toBeNull();
    expect(visible(host.querySelector('[role="tablist"]'))).toBe(false);
    expect(resultLabels()).toEqual([t('en', 'settings.high_contrast')]);
    await typeInto(search(), t('ko', 'settings.reduce_motion'));
    expect(resultLabels()).toEqual([t('en', 'settings.reduce_motion')]);
    await act(async () => host.querySelector<HTMLButtonElement>('.settings-result')?.click());
    await frames();
    expect(window.location.hash).toBe('#settings/appearance');
    expect(activeTab()).toBe('Appearance');
    expect(search().value).toBe('');
    expect(document.activeElement).toBe(host.querySelector('[data-testid="settings-reduce-motion"]'));
  });

  it('opens a row one drill-down level in, and Enter in the field picks the first result', async () => {
    await renderAt('#settings/appearance');
    await typeInto(search(), t('en', 'settings.glass_intensity'));
    await key(search(), 'Enter');
    await frames();
    expect(visible(row('appearance.glass_intensity'))).toBe(true);
    expect(visible(row('appearance.theme'))).toBe(false);
    expect(document.activeElement).toBe(host.querySelector('[data-testid="settings-glass-intensity"]'));
  });

  it('moves through results with the arrow keys, clears on Escape and offers a recovery when nothing matches', async () => {
    await renderAt('#settings');
    await typeInto(search(), 'reduce');
    await key(search(), 'ArrowDown');
    const results = [...host.querySelectorAll<HTMLButtonElement>('.settings-result > button')];
    expect(results.length).toBeGreaterThanOrEqual(2);
    expect(document.activeElement).toBe(results[0]);
    await key(results[0], 'ArrowDown');
    expect(document.activeElement).toBe(results[1]);
    await key(results[1], 'ArrowUp'); await key(results[0], 'ArrowUp');
    expect(document.activeElement).toBe(search());
    await key(search(), 'Escape');
    expect(search().value).toBe('');
    expect(visible(host.querySelector('[role="tablist"]'))).toBe(true);
    await typeInto(search(), 'no such setting anywhere');
    expect(host.querySelector('[data-testid="settings-search-empty"]')).not.toBeNull();
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[data-testid="settings-search-empty"] button')].find((button) => visibleText(button) === t('en', 'settings.search.clear'))?.click());
    expect(search().value).toBe('');
    expect(document.activeElement).toBe(search());
  });

  it('falls back to the tab at once when the chosen row needs a Ready model and none is Ready', async () => {
    await renderAt('#settings/appearance');
    await typeInto(search(), 'n_ctx');
    await key(search(), 'Enter');
    // Under a loaded test runner the animation frames arrive late; wait for the fallback, bounded.
    for (let attempt = 0; attempt < 20 && document.activeElement !== host.querySelector('[role="tab"][aria-selected="true"]'); attempt += 1) await frames();
    expect(window.location.hash).toBe('#settings/server');
    expect(document.activeElement).toBe(host.querySelector('[role="tab"][aria-selected="true"]'));
  });

  it('stops waiting for a row once the person moves on, so focus is not taken back later', async () => {
    await renderAt('#settings/appearance');
    await typeInto(search(), 'n_ctx');
    await act(async () => host.querySelector<HTMLButtonElement>('.settings-result')?.click());
    // Before the fallback fires, the person clicks into the search field again.
    await act(async () => { search().dispatchEvent(new Event('pointerdown', { bubbles: true })); search().focus(); });
    await frames();
    expect(document.activeElement).toBe(search());
  });

  it('points the field at the results list only while there is one', async () => {
    await renderAt('#settings');
    await typeInto(search(), 'contrast');
    expect(document.getElementById(search().getAttribute('aria-controls') ?? '')).not.toBeNull();
    await typeInto(search(), 'no such setting anywhere');
    expect(search().hasAttribute('aria-controls')).toBe(false);
  });

  it('indexes every row the browser-local tabs render, at both levels', async () => {
    await renderAt('#settings/appearance');
    for (const section of ['appearance', 'requests'] as const) {
      await act(async () => { window.history.replaceState(null, '', `#settings/${section}`); window.dispatchEvent(new HashChangeEvent('hashchange')); });
      const rendered = [...host.querySelectorAll('[data-setting-row]')].map((element) => element.getAttribute('data-setting-row'));
      const indexed = STATIC_INDEX.filter((entry) => entry.section === section).map((entry) => entry.anchor);
      expect(new Set(rendered)).toEqual(new Set(indexed));
    }
  });
});

describe('Settings drill-down levels', () => {
  it('opens a level in place of the top level, focuses its heading, and Back returns focus to the drill row', async () => {
    await renderAt('#settings/appearance');
    const drill = host.querySelector<HTMLButtonElement>('[data-testid="settings-drill-appearance-glass"] > button');
    await act(async () => drill?.click());
    expect(visible(row('appearance.material'))).toBe(true);
    expect(visible(row('appearance.locale'))).toBe(false);
    expect(document.activeElement?.textContent).toBe(t('en', 'settings.level.glass'));
    await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="settings-level-back"]')?.click());
    await frames();
    expect(visible(row('appearance.locale'))).toBe(true);
    expect(document.activeElement).toBe(host.querySelector('[data-testid="settings-drill-appearance-glass"] > button'));
  });

  it('leaves the level when the hash moves to another tab and back', async () => {
    await renderAt('#settings/requests');
    await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="settings-drill-requests-advanced"]')?.click());
    expect(visible(row('requests.seed'))).toBe(true);
    for (const next of ['#settings/appearance', '#settings/requests']) await act(async () => { window.history.replaceState(null, '', next); window.dispatchEvent(new HashChangeEvent('hashchange')); });
    expect(visible(row('requests.seed'))).toBe(false);
    expect(visible(row('requests.temperature'))).toBe(true);
  });

  it('leaves the level when the tab changes', async () => {
    await renderAt('#settings/requests');
    await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="settings-drill-requests-advanced"]')?.click());
    expect(visible(row('requests.seed'))).toBe(true);
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Appearance')?.click());
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Requests')?.click());
    expect(visible(row('requests.seed'))).toBe(false);
    expect(visible(row('requests.temperature'))).toBe(true);
  });
});

describe('Settings saves browser-local values on choice', () => {
  const field = (name: string): HTMLInputElement => host.querySelector<HTMLInputElement>(`[data-testid="settings-request-${name}"]`) as HTMLInputElement;
  const hint = (name: string): string => field(name).closest('.ds-field')?.querySelector('small[data-tone="hint"]')?.textContent ?? '';
  const error = (name: string): string | undefined => field(name).closest('.ds-field')?.querySelector('small[data-tone="error"]')?.textContent ?? undefined;

  it('saves a valid request default as it is typed, keeps an invalid one unsaved, and has no Save button', async () => {
    await renderAt('#settings/requests');
    expect([...host.querySelectorAll('button')].some((button) => /save/i.test(visibleText(button)))).toBe(false);
    await typeInto(field('temperature'), '0.5');
    expect(hint('temperature')).toContain('Next request: 0.5 (session default)');
    expect(error('temperature')).toBeUndefined();
    await typeInto(field('top_p'), '2');
    expect(error('top_p')).toBe(t('en', 'settings.requests.not_saved'));
    // Nothing can be read here: the line above the fields says so once, and a field repeats only its name.
    expect(host.querySelector('[data-testid="settings-requests-server"]')?.textContent).toBe(t('en', 'settings.requests.server_offline'));
    expect(hint('top_p')).toBe('top_p');
    expect(field('top_p').value).toBe('2');
    await typeInto(field('top_p'), '');
    expect(error('top_p')).toBeUndefined();
    // A text that is no number stays as typed and saves nothing; a native number input reports it as '', which cleared the saved default.
    await typeInto(field('temperature'), '0.5e');
    expect(field('temperature').value).toBe('0.5e');
    expect(error('temperature')).toBe(t('en', 'settings.requests.not_saved'));
    expect(hint('temperature')).toContain('Next request: 0.5 (session default)');
    await typeInto(field('temperature'), '0.5');
    // The session default survives leaving the tab: it lives in the session store, not the form.
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Appearance')?.click());
    await act(async () => [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((tab) => visibleText(tab) === 'Requests')?.click());
    expect(field('temperature').value).toBe('0.5');
  });
});

