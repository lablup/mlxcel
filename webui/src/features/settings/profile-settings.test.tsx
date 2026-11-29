import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { t } from '../../i18n/catalog';
import { ProfileSettings } from './profile-settings';

let host: HTMLDivElement; let root: Root;
beforeEach(() => {
  localStorage.clear();
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); };
});
afterEach(() => { act(() => root.unmount()); host.remove(); Reflect.deleteProperty(navigator, 'clipboard'); });
async function render(): Promise<void> { await act(async () => { root.render(<ProfileSettings model={null} locale="en" single={false} />); }); }
const button = (label: string): HTMLButtonElement | undefined => [...host.querySelectorAll('button')].find((item) => item.textContent === label);
const status = (): string | undefined => host.querySelector('[role="status"]:not(button [role="status"])')?.textContent ?? undefined;

// "Show as CLI flags" opens a Dialog; its body stays in the DOM while closed, so the copy button can be
// queried and clicked here without opening it first.
describe('profile "Show as CLI flags" copy button', () => {
  it('reports success once the Clipboard API resolves', async () => {
    const writeText = (): Promise<void> => Promise.resolve();
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    await render();
    expect(status()).toBe('');
    await act(async () => { button('Copy flags')?.click(); });
    expect(status()).toBe('CLI flags copied.');
  });
  it('reports failure when the Clipboard API is unavailable', async () => {
    Reflect.deleteProperty(navigator, 'clipboard');
    await render();
    await act(async () => { button('Copy flags')?.click(); });
    expect(status()).toBe('Copy failed. Select the flags and copy them instead.');
  });
  it('reports failure when the Clipboard API rejects', async () => {
    const writeText = (): Promise<void> => Promise.reject(new Error('denied'));
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    await render();
    await act(async () => { button('Copy flags')?.click(); });
    expect(status()).toBe('Copy failed. Select the flags and copy them instead.');
  });
});
describe('profile saves on choice', () => {
  const field = (label: string): HTMLInputElement => { const element = [...host.querySelectorAll('label')].find((item) => item.textContent === label); return host.querySelector<HTMLInputElement>(`[id="${element?.htmlFor ?? ''}"]`) as HTMLInputElement; };
  const type = async (input: HTMLInputElement, value: string): Promise<void> => { await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, value); input.dispatchEvent(new Event('input', { bubbles: true })); }); };
  const stored = (): unknown => JSON.parse(localStorage.getItem('mlxcel.webui.load-profiles.v1') ?? 'null');
  it('stores a valid value as it is typed, keeps an out-of-range one unsaved, and opens the CLI flags in a dialog', async () => {
    await render();
    expect(button('Save pending profile')).toBeUndefined();
    await type(field('Context size (1–262144)'), '4096');
    expect(stored()).toMatchObject({ reusable: { ctx_size: 4096 } });
    await type(field('Parallel slots (1–32)'), '64');
    expect(stored()).toMatchObject({ reusable: { ctx_size: 4096 } });
    expect((stored() as { reusable: Record<string, unknown> }).reusable.n_parallel).toBeUndefined();
    expect(host.textContent).toContain('Not saved: enter a whole number');
    expect(field('Parallel slots (1–32)').value).toBe('64');
    const dialog = host.querySelector<HTMLDialogElement>('[data-testid="settings-profile-cli-dialog"]');
    expect(dialog?.open).toBe(false);
    await act(async () => { button('Show as CLI flags')?.click(); });
    expect(host.querySelector<HTMLDialogElement>('[data-testid="settings-profile-cli-dialog"]')?.open).toBe(true);
    expect(host.querySelector('[data-testid="settings-profile-cli"]')?.textContent).toContain('--ctx-size 4096');
  });
});


describe('profile fields save on choice', () => {
  const typeInto = async (input: HTMLInputElement, value: string): Promise<void> => { await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, value); input.dispatchEvent(new Event('input', { bubbles: true })); }); };
  it('keeps an unsaved out-of-range value and its notice when another field saves', async () => {
    await render();
    const [ctx, parallel] = [...host.querySelectorAll<HTMLInputElement>('input[type="number"]')];
    await typeInto(ctx, '999999999');
    expect(host.textContent).toContain(t('en', 'settings.profile.not_saved'));
    await typeInto(parallel, '4');
    expect(parallel.value).toBe('4');
    expect(ctx.value).toBe('999999999');
    expect(host.textContent).toContain(t('en', 'settings.profile.not_saved'));
  });
});
