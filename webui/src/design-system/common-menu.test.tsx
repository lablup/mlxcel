// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { OverflowMenu } from './common-menu';

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.unstubAllGlobals();
});

describe('OverflowMenu', () => {
  it('renders nothing without items, so a row never shows an ellipsis that opens empty', () => {
    act(() => root.render(<OverflowMenu label="More actions for alpha" items={[]} testId="row-more" />));
    expect(host.querySelector('[data-testid="row-more"]')).toBeNull();
    expect(host.textContent).toBe('');
  });

  it('names its trigger, gives each row its test id, and runs only enabled rows', async () => {
    const chat = vi.fn();
    const remove = vi.fn();
    act(() => root.render(
      <OverflowMenu
        label="More actions for alpha"
        testId="row-more"
        items={[
          { id: 'chat', label: 'Use in Chat', onSelect: chat, testId: 'row-chat' },
          { id: 'delete', label: 'Delete', onSelect: remove, destructive: true, disabled: true, testId: 'row-delete' },
        ]}
      />,
    ));
    const trigger = host.querySelector<HTMLButtonElement>('[data-testid="row-more"]');
    expect(trigger?.getAttribute('aria-label')).toBe('More actions for alpha');
    expect(trigger?.getAttribute('title')).toBe('More actions for alpha');
    expect(trigger?.getAttribute('aria-haspopup')).toBe('menu');
    await act(async () => trigger?.click());
    expect(trigger?.getAttribute('aria-expanded')).toBe('true');
    const menu = document.getElementById(trigger?.getAttribute('aria-controls') ?? '');
    const chatRow = menu?.querySelector<HTMLElement>('[data-testid="row-chat"]');
    const deleteRow = menu?.querySelector<HTMLElement>('[data-testid="row-delete"]');
    expect(chatRow?.getAttribute('role')).toBe('menuitem');
    expect(chatRow?.textContent).toBe('Use in Chat');
    expect(deleteRow?.getAttribute('aria-disabled')).toBe('true');
    expect(deleteRow?.getAttribute('data-variant')).toBe('destructive');
    await act(async () => deleteRow?.click());
    expect(remove).not.toHaveBeenCalled();
    await act(async () => chatRow?.click());
    expect(chat).toHaveBeenCalledOnce();
  });
});
