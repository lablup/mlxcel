import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LiveSettings } from './live-settings';
import type { SettingsResponse } from '../../api/settings';
import { t } from '../../i18n/catalog';
import { SettingsLevelProvider, SettingsSection, type SettingsLevel } from './settings-layout';
import { DISABLED } from '../../design-system/disabled';
const actions = vi.hoisted(() => ({ getSettings: vi.fn(), patchSettings: vi.fn() }));
vi.mock('../../state', () => ({ useWebUiActions: () => actions }));
let host: HTMLDivElement; let root: Root;
const make = (fingerprint = 'a', temperature = 1): SettingsResponse => ({ schema: [{ name: 'default_temperature', type: 'float', default: 0.8, mutable: true, allowed: null, help: 'Temperature' }, { name: 'default_top_p', type: 'float', default: 0.9, mutable: true, allowed: null, help: 'Top P' }, { name: 'n_parallel', type: 'int', default: 1, mutable: false, allowed: null, reason: 'worker-owned; restart', help: 'Slots' }], current: { default_temperature: temperature, default_top_p: 1, n_parallel: 1 }, fingerprint: fingerprint.repeat(64) });
beforeEach(() => { vi.clearAllMocks(); host = document.createElement('div'); document.body.append(host); root = createRoot(host); HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); }; HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); }; });
afterEach(() => { act(() => root.unmount()); host.remove(); });
async function render(model = 'model-a'): Promise<void> { await act(async () => { root.render(<LiveSettings modelId={model} locale="en" />); }); }
async function button(label: string): Promise<void> { const element = [...host.querySelectorAll('button')].find((item) => item.textContent === label); expect(element).toBeDefined(); await act(async () => element?.click()); }
// Controls are labelled from the catalog; the raw schema key is secondary text.
const input = (label: string): HTMLInputElement | null => { const element = [...host.querySelectorAll('label')].find((item) => item.textContent === label); return element ? host.querySelector<HTMLInputElement>(`[id="${element.htmlFor}"]`) : null; };
async function edit(name: string, value: string): Promise<void> { const field = input(name); expect(field).toBeTruthy(); await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(field, value); field?.dispatchEvent(new Event('input', { bubbles: true })); }); }
describe('live settings partial/stale/reset behavior', () => {
  it('reports disabled endpoint and never submits a mutation', async () => { actions.getSettings.mockRejectedValue(new Error('404')); await render(); expect(host.textContent).toContain('may have disabled --settings'); expect(actions.patchSettings).not.toHaveBeenCalled(); });
  it('preserves rejected input, removes applied input and refetches effective values', async () => { actions.getSettings.mockResolvedValueOnce(make()).mockResolvedValueOnce(make()).mockResolvedValueOnce(make('b', 0.5)); actions.patchSettings.mockResolvedValue({ applied: { default_temperature: 0.5 }, rejected: [{ name: 'default_top_p', reason: 'must be between zero and one' }], current: {}, fingerprint: 'b'.repeat(64) }); await render(); await edit('Temperature', '0.5'); await edit('Top P', '2'); await button('Apply live draft'); expect(host.textContent).toContain('1 applied; 1 rejected'); expect(host.textContent).toContain('must be between zero and one'); expect(actions.getSettings).toHaveBeenCalledTimes(3); expect(actions.patchSettings.mock.calls[0][1]).toEqual({ default_temperature: 0.5, default_top_p: 2 }); });
  it('requires reconfirmation after another client edit and stages reset without PATCH', async () => { actions.getSettings.mockResolvedValueOnce(make()).mockResolvedValue(make('b', 0.2)); await render(); await edit('Temperature', '0.5'); await button('Apply live draft'); expect(actions.patchSettings).not.toHaveBeenCalled(); expect(host.textContent).toContain('Another client changed'); await button('Reset live draft…'); await button('Reset draft'); expect(actions.patchSettings).not.toHaveBeenCalled(); expect(input('Temperature')?.value).toBe('0.8'); expect(input('Top P')?.value).toBe('0.9'); });
  it('ignores a stale fetch after model binding changes', async () => { let resolve: ((value: SettingsResponse) => void) | undefined; actions.getSettings.mockImplementationOnce(() => new Promise<SettingsResponse>((done) => { resolve = done; })).mockResolvedValueOnce(make('b', 0.7)); await render(); await render('model-b'); await act(async () => resolve?.(make('a', 99))); expect(input('Temperature')?.value).toBe('0.7'); });
});
describe('live values one level in', () => {
  it('says why Apply sent nothing when the invalid value sits on a level that is not shown, and names it on the drill row', async () => {
    const response: SettingsResponse = { schema: [{ name: 'default_temperature', type: 'float', default: 0.8, mutable: true, allowed: null, help: 'Temperature' }, { name: 'default_dry_base', type: 'float', default: 1.75, mutable: true, allowed: null, help: 'DRY base' }], current: { default_temperature: 0.8, default_dry_base: 1.75 }, fingerprint: 'a'.repeat(64) };
    actions.getSettings.mockResolvedValue(response);
    await render();
    // Cleared at the DRY level, then Apply pressed from the top level, where the DRY row is hidden.
    await edit('DRY base', '');
    expect(input('DRY base')?.closest('[hidden]')).not.toBeNull();
    await button('Apply live draft');
    expect(actions.patchSettings).not.toHaveBeenCalled();
    expect(host.querySelector('[data-testid="settings-live-result"]')?.textContent).toContain(t('en', 'settings.live.invalid_draft', { count: '1' }));
    expect(host.querySelector('[data-testid="settings-drill-model-live-dry"]')?.textContent).toContain(t('en', 'settings.live.group.invalid', { count: '1' }));
  });
});
describe('live draft across Settings tab switches', () => {
  it('keeps an unapplied draft when the tab unmounts and returns, per worker only', async () => {
    actions.getSettings.mockResolvedValue(make());
    const scope = { instance: 'instance-a', modelId: 'model-a', revision: 3 };
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    await edit('Temperature', '0.5');
    act(() => root.unmount()); root = createRoot(host);
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    expect(input('Temperature')?.value).toBe('0.5');
    expect(host.textContent).not.toContain('Another client changed');
    expect([...host.querySelectorAll('button')].find((item) => item.textContent === 'Apply live draft')?.matches(DISABLED)).toBe(false);
    act(() => root.unmount()); root = createRoot(host);
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={{ ...scope, revision: 4 }} locale="en" />); });
    expect(input('Temperature')?.value).toBe('1');
  });
  it('asks for reconfirmation when another client changed the settings while the draft was away', async () => {
    actions.getSettings.mockResolvedValue(make());
    const scope = { instance: 'instance-b', modelId: 'model-a', revision: 1 };
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    await edit('Temperature', '0.5');
    act(() => root.unmount()); root = createRoot(host);
    actions.getSettings.mockResolvedValue(make('b', 0.2));
    actions.patchSettings.mockResolvedValue({ applied: { default_temperature: 0.5 }, rejected: [], current: {}, fingerprint: 'c'.repeat(64) });
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    expect(host.textContent).toContain('Another client changed');
    expect(input('Temperature')?.value).toBe('0.5');
    expect(actions.patchSettings).not.toHaveBeenCalled();
    await button('Apply live draft');
    expect(actions.patchSettings.mock.calls[0][1]).toEqual({ default_temperature: 0.5 });
  });
  it('asks for reconfirmation on the first successful Refresh when the read after a restore failed', async () => {
    actions.getSettings.mockResolvedValue(make());
    const scope = { instance: 'instance-d', modelId: 'model-a', revision: 1 };
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    await edit('Temperature', '0.5');
    act(() => root.unmount()); root = createRoot(host);
    actions.getSettings.mockRejectedValueOnce(new Error('offline')).mockResolvedValue(make('b', 0.2));
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scope} locale="en" />); });
    expect(host.textContent).not.toContain('Another client changed');
    await button('Refresh current values');
    expect(host.textContent).toContain('Another client changed');
    expect(actions.patchSettings).not.toHaveBeenCalled();
  });
  it('retains drafts for at most 32 workers, dropping the oldest', async () => {
    actions.getSettings.mockResolvedValue(make());
    const scopeAt = (revision: number): { instance: string; modelId: string; revision: number } => ({ instance: 'instance-c', modelId: 'model-a', revision });
    for (let revision = 1; revision <= 33; revision += 1) {
      await act(async () => { root.render(<LiveSettings key={revision} modelId="model-a" scope={scopeAt(revision)} locale="en" />); });
      await edit('Temperature', String(revision / 100));
    }
    act(() => root.unmount()); root = createRoot(host);
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scopeAt(1)} locale="en" />); });
    expect(input('Temperature')?.value).toBe('1');
    act(() => root.unmount()); root = createRoot(host);
    await act(async () => { root.render(<LiveSettings modelId="model-a" scope={scopeAt(33)} locale="en" />); });
    expect(input('Temperature')?.value).toBe('0.33');
  });
});
describe('schema names that collide with Object.prototype', () => {
  it('renders a mutable setting named "constructor" without resolving errors or the current value through the prototype chain', async () => {
    // `errors` and `current.current` are plain object literals, so an unguarded `errors[spec.name]`
    // or `current.current[spec.name]` resolves to the inherited `Object.prototype.constructor`
    // function for this name instead of `undefined`, which then crashes React when it is handed to
    // `<small>{error}</small>` as a non-string, non-null child.
    const response: SettingsResponse = { schema: [{ name: 'constructor', type: 'int', default: 0, mutable: true, allowed: null, help: 'Trap field' }], current: {}, fingerprint: 'a'.repeat(64) };
    actions.getSettings.mockResolvedValue(response);
    await render();
    const field = input('constructor');
    expect(field).toBeTruthy();
    expect(field?.value).toBe('');
    expect(host.querySelector('[data-tone="error"]')).toBeNull();
  });
});
describe('live settings across drill-down levels', () => {
  const withDry = (): SettingsResponse => { const base = make(); return { ...base, schema: [...base.schema, { name: 'default_dry_base', type: 'float', default: 1.75, mutable: true, allowed: null, help: 'DRY base' }], current: { ...base.current, default_dry_base: 1.75 } }; };
  const at = async (level: SettingsLevel | null): Promise<void> => { await act(async () => { root.render(<SettingsLevelProvider value={{ level, open: () => undefined, back: () => undefined }}><LiveSettings modelId="model-a" locale="en" /></SettingsLevelProvider>); }); };
  const shown = (name: string): boolean => { const field = input(name); return field !== null && field.closest('[hidden]') === null; };
  it('keeps Sampling on the top level, DRY one level in, and Apply, the pending count and the result above both', async () => {
    actions.getSettings.mockResolvedValue(withDry());
    actions.patchSettings.mockResolvedValue({ applied: { default_dry_base: 2, default_temperature: 0.5 }, rejected: [], current: {}, fingerprint: 'b'.repeat(64) });
    await at(null);
    expect(shown('Temperature')).toBe(true);
    expect(shown('DRY base')).toBe(false);
    const drill = host.querySelector('[data-testid="settings-drill-model-live-dry"]');
    expect(drill?.textContent).toContain('1 settings');
    await edit('Temperature', '0.5');
    await at('model.live.dry');
    expect(shown('Temperature')).toBe(false);
    expect(shown('DRY base')).toBe(true);
    await edit('DRY base', '2');
    expect(host.querySelector('[data-testid="settings-live-pending"]')?.textContent).toBe('2 unapplied changes');
    await at(null);
    expect(host.querySelector('[data-testid="settings-drill-model-live-dry"]')?.textContent).toContain('1 unapplied');
    // Apply sends the drafts of every group, including one the person is not looking at.
    await button('Apply live draft');
    expect(actions.patchSettings.mock.calls[0][1]).toEqual({ default_temperature: 0.5, default_dry_base: 2 });
    expect(host.querySelector('[data-testid="settings-live-pending"]')).toBeNull();
  });
});
describe('section header', () => {
  it('puts a section on/off switch in the header row, beside the heading', async () => {
    const onChange = vi.fn();
    await act(async () => { root.render(<SettingsSection title="Section" toggle={{ label: 'Enabled', checked: false, onChange, testId: 'section-switch' }} />); });
    const toggle = host.querySelector<HTMLInputElement>('[data-testid="section-switch"]');
    expect(toggle?.closest('.settings-section-header')?.querySelector('h2')?.textContent).toBe('Section');
    await act(async () => toggle?.click());
    expect(onChange).toHaveBeenCalledWith(true);
  });
});

