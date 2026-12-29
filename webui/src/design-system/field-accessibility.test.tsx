import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { createRequire } from 'node:module';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { isDisabled } from './disabled';
import { Field, FileField, IconButton, ListRow, TextAreaField, Toggle } from './primitives';

interface AxeNameEngine {
  readonly utils: { getFlattenedTree(element: Element): unknown };
  readonly commons: { readonly text: { accessibleText(element: Element): string } };
}

beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); });
afterEach(() => { vi.unstubAllGlobals(); });

it('keeps hints and validation errors out of the computed field name', () => {
  // Reuse the browser suite's installed axe engine, without adding a shipped dependency.
  const requireHere = createRequire(import.meta.url);
  const requireBrowserAxe = createRequire(requireHere.resolve('@axe-core/playwright'));
  const installed: unknown = requireBrowserAxe('axe-core');
  if (typeof installed !== 'object' || installed === null || !('source' in installed) || typeof installed.source !== 'string') throw new Error('Missing browser axe engine');
  window.eval(installed.source);
  const engine = (window as unknown as { axe: AxeNameEngine }).axe;
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  try {
    for (const error of [undefined, 'Outside the supported range']) {
      act(() => root.render(<Field label="Context" value="2048" hint="Server-validated context tokens" error={error} />));
      const input = host.querySelector('input');
      if (input === null) throw new Error('Missing field input');
      engine.utils.getFlattenedTree(document.documentElement);
      expect(engine.commons.text.accessibleText(input)).toBe('Context');
      const descriptions = input.getAttribute('aria-describedby')?.split(' ').map((id) => document.getElementById(id)?.textContent) ?? [];
      // ui-common's error state adds its own short notice after the product's message.
      expect(descriptions).toEqual(error === undefined ? ['Server-validated context tokens'] : ['Server-validated context tokens', error, 'Invalid value']);
      expect(input.labels?.[0].htmlFor).toBe(input.id);
    }
  } finally { act(() => root.unmount()); host.remove(); Reflect.deleteProperty(window, 'axe'); }
});

// ui-common marks a disabled control `aria-disabled`, which the browser does not enforce: the control itself must not act.
it('does nothing when a disabled control is pressed or typed into', () => {
  const host = document.createElement('div'); document.body.append(host); const root = createRoot(host);
  const onAct = vi.fn();
  try {
    act(() => root.render(<>
      <Toggle label="Save" checked={false} disabled onChange={onAct} />
      <ListRow label="Conversation" disabled onClick={onAct} />
      <IconButton label="Find" icon="search" disabled onClick={onAct} />
      <Field label="Name" value="a" disabled onChange={onAct} />
      <TextAreaField label="Prompt" value="a" disabled onChange={onAct} />
      <FileField label="Import" accept=".json" disabled onSelect={onAct} />
    </>));
    const controls = [...host.querySelectorAll<HTMLElement>('button, input:not([type="file"]), textarea')];
    expect(controls).toHaveLength(6);
    for (const control of controls) {
      expect(isDisabled(control), control.outerHTML.slice(0, 80)).toBe(true);
      act(() => control.click());
      for (const key of ['Enter', ' ']) act(() => { control.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); });
    }
    // The hidden file input takes no focus and is not disabled itself; a file that reaches it is dropped.
    const file = host.querySelector<HTMLInputElement>('input[type="file"]');
    if (file === null) throw new Error('Missing file input');
    Object.defineProperty(file, 'files', { configurable: true, value: [new File(['{}'], 'chats.json', { type: 'application/json' })] });
    act(() => { file.dispatchEvent(new Event('change', { bubbles: true })); });
    expect(onAct).not.toHaveBeenCalled();
    expect(host.querySelector<HTMLInputElement>('input[role="switch"]')?.checked).toBe(false);
    for (const field of host.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input[type="text"], textarea')) expect(field.readOnly || field.disabled).toBe(true);
  } finally { act(() => root.unmount()); host.remove(); }
});
