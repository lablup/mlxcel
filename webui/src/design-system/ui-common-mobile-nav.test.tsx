// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { beforeAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App, preloadRoutes } from '../app';
import { WebUiProvider } from '../state';
import { AppShell } from './shell';
import { matchesWidth } from '../test-setup';

// Split routes (Chat, Activity, Settings, the gallery) render without suspending once loaded.
beforeAll(async () => { await preloadRoutes(); });

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  HTMLDialogElement.prototype.showModal = vi.fn(function showModal(this: HTMLDialogElement) { this.setAttribute('open', ''); });
  HTMLDialogElement.prototype.close = vi.fn(function close(this: HTMLDialogElement) { this.removeAttribute('open'); this.dispatchEvent(new Event('close')); });
  localStorage.clear();
  window.history.replaceState(null, '', '/webui/#models');
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
});
afterEach(() => { act(() => root.unmount()); host.remove(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const frames = async (): Promise<void> => { await act(async () => { await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => window.setTimeout(resolve, 0)))); }); };
const panel = (): HTMLElement => {
  const element = document.querySelector<HTMLElement>('[data-testid="mobile-nav-sheet"]');
  if (!element) throw new Error('Missing navigation sheet');
  return element;
};
const navLink = (id: string): HTMLAnchorElement => {
  const link = panel().querySelector<HTMLAnchorElement>(`[data-testid="${id}"]`);
  if (!link) throw new Error(`Missing navigation link ${id}`);
  return link;
};
async function openNav(): Promise<void> {
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="toolbar-menu"]')?.click());
  await frames();
}
// The navigation sheet is ui-common AppShell's MobileNav: a native modal <dialog> (showModal), named by the label; its header row shows the product mark.
const expectSharedSheet = (): void => { expect(panel().matches('dialog.astryx-mobile-nav[aria-label="Primary navigation"]')).toBe(true); };
// AppShell renders the sheet only below its breakpoint: answer media queries as a 390 px phone.
const stubCompactViewport = (): void => {
  vi.stubGlobal('matchMedia', (query: string) => ({ matches: matchesWidth(query, 390), media: query, onchange: null, addEventListener: () => undefined, removeEventListener: () => undefined, addListener: () => undefined, removeListener: () => undefined, dispatchEvent: () => false }));
};
const isPanelOpen = (): boolean => panel().hasAttribute('open');

function Shell({ connectionLabel }: { connectionLabel: string }): React.JSX.Element {
  return <AppShell locale="en" route="models" onRouteChange={() => undefined} onCommand={() => undefined} onHelp={() => undefined} onNewChat={() => undefined} onOpenModel={() => undefined} loadedModels={[]} throughput={{ state: 'hidden' }} reachability={{ kind: 'live', phase: 'streaming', text: 'Server reachable' }} sidebarCollapsed={false} onSidebarCollapsedChange={() => undefined} conversationOpen={false} conversationLocked={false} connection={[{ id: 'sequence', label: 'Event sequence', value: connectionLabel }]}><p>Route content</p></AppShell>;
}

describe('navigation sheet adoption', () => {
  beforeEach(stubCompactViewport);
  it('keeps focus on a nav link when the shell re-renders while the sheet is open', async () => {
    act(() => root.render(<Shell connectionLabel="snapshot 1" />));
    await openNav();
    const link = navLink('nav-chat');
    act(() => link.focus());
    expect(document.activeElement).toBe(link);
    // The SSE snapshot re-renders AppShell continuously while the sheet is open.
    act(() => root.render(<Shell connectionLabel="snapshot 2" />));
    await frames();
    act(() => root.render(<Shell connectionLabel="snapshot 3" />));
    await frames();
    expect(document.activeElement).toBe(link);
    expectSharedSheet();
    // The name is for assistive technology: on screen the header row is the product mark beside Close.
    expect(panel().textContent).not.toContain('Primary navigation');
    expect(panel().querySelectorAll('.brand-mark')).toHaveLength(1);
    expect(panel().querySelector('.brand-mark')?.closest('nav')).toBeNull();
  });

  it('suppresses Cmd/Ctrl+K and ? while focus is inside the open sheet', async () => {
    act(() => root.render(<WebUiProvider fetchImpl={(() => { throw new Error('Unexpected API request'); }) as typeof fetch}><App /></WebUiProvider>));
    await openNav();
    const link = navLink('nav-activity');
    act(() => link.focus());
    act(() => { link.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', metaKey: true, bubbles: true, cancelable: true })); });
    act(() => { link.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, bubbles: true, cancelable: true })); });
    act(() => { link.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, cancelable: true })); });
    await frames();
    expect(document.querySelector('[data-testid="command-dialog"]')?.hasAttribute('open') ?? false).toBe(false);
    expect(document.querySelector('[data-testid="help-dialog"]')?.hasAttribute('open') ?? false).toBe(false);
    expectSharedSheet();
  });

  it('leaves the sheet open when an Escape reaching it was already handled elsewhere', async () => {
    act(() => root.render(<Shell connectionLabel="snapshot 1" />));
    await openNav();
    expect(isPanelOpen()).toBe(true);
    // Stands in for a popup outside the panel that already handles Escape for itself:
    // Astryx's layer stack backs off once defaultPrevented is set, rather than also
    // closing the sheet underneath the popup.
    const popup = document.createElement('div');
    popup.tabIndex = -1;
    popup.addEventListener('keydown', (event) => { if (event.key === 'Escape') event.preventDefault(); });
    document.body.append(popup);
    act(() => popup.focus());
    act(() => { popup.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })); });
    await frames();
    expect(isPanelOpen()).toBe(true);
    expectSharedSheet();
    popup.remove();
  });
});
