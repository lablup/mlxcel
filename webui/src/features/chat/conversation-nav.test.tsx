// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { act, Profiler } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ConversationNav } from './conversation-nav';
import { importConversations, type ChatConversation } from './history';
import { replaceConversations, setCurrentConversation, updateConversation, useConversations } from './session';

let host: HTMLDivElement;
let root: Root;
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); host = document.createElement('div'); document.body.append(host); root = createRoot(host); });
afterEach(() => { act(() => root.unmount()); host.remove(); replaceConversations([]); vi.unstubAllGlobals(); });

describe('ConversationNav', () => {
  it('lists an imported conversation whose update time a Date cannot hold instead of failing to render', () => {
    // History accepts any safe integer here, which reaches past the largest Date (8.64e15 ms).
    replaceConversations(importConversations(JSON.stringify({ version: 2, conversations: [{ id: 'far', title: 'Far future', systemPrompt: '', turns: [], updatedAt: Number.MAX_SAFE_INTEGER }] })));
    act(() => root.render(<ConversationNav locale="en" active onRequest={vi.fn()} />));
    expect(host.querySelector('.chat-row > button')?.textContent).toBe('Far future');
  });

  it('marks the open conversation only while Chat is the route, and asks for one from any route', () => {
    replaceConversations(importConversations(JSON.stringify({ version: 2, conversations: [{ id: 'one', title: 'One', systemPrompt: '', turns: [], updatedAt: 1 }] })));
    setCurrentConversation('one');
    const onRequest = vi.fn();
    act(() => root.render(<ConversationNav locale="en" active={false} onRequest={onRequest} />));
    expect(host.querySelector('[aria-current]')).toBeNull();
    act(() => host.querySelector<HTMLButtonElement>('.chat-row > button')?.click());
    expect(onRequest).toHaveBeenCalledExactlyOnceWith({ kind: 'select', id: 'one' });
    act(() => root.render(<ConversationNav locale="en" active onRequest={onRequest} />));
    expect(host.querySelector('.chat-row > button')?.getAttribute('aria-current')).toBe('page');
  });

  const stored = (id: string, updatedAt: number): ChatConversation => ({ id, title: id, systemPrompt: '', turns: [], updatedAt });

  it('does not render again while an answer streams into a conversation, and still moves one that becomes the newest', () => {
    replaceConversations([stored('old', 1), stored('streaming', 2)]);
    const commits = vi.fn();
    act(() => root.render(<Profiler id="nav" onRender={commits}><ConversationNav locale="en" active onRequest={vi.fn()} /></Profiler>));
    const titles = (): (string | null)[] => Array.from(host.querySelectorAll('.chat-row > button'), (row) => row.textContent);
    expect(titles()).toEqual(['streaming', 'old']);
    const before = commits.mock.calls.length;
    for (let flush = 3; flush < 23; flush++) act(() => { updateConversation(stored('streaming', flush)); });
    expect(commits.mock.calls.length - before).toBe(0);
    act(() => { updateConversation(stored('old', 30)); });
    expect(titles()).toEqual(['old', 'streaming']);
  });

  it('renames only the title of the stored conversation, and nothing when it is gone', async () => {
    let conversations: ChatConversation[] = [];
    function Probe(): null { conversations = useConversations(); return null; }
    replaceConversations([stored('one', 1)]);
    act(() => root.render(<><Probe /><ConversationNav locale="en" active onRequest={vi.fn()} /></>));
    const rename = async (value: string, meanwhile: () => void): Promise<void> => {
      await act(async () => host.querySelector<HTMLButtonElement>('button[aria-label^="Actions for"]')?.click());
      await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((item) => item.textContent?.includes('Rename'))?.click());
      const field = host.querySelector<HTMLInputElement>('.chat-row-rename input');
      if (field === null) throw new Error('Missing rename field.');
      act(() => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(field, value); field.dispatchEvent(new Event('input', { bubbles: true })); });
      // One act: the store changes and the edit ends before the list renders again.
      act(() => { meanwhile(); field.dispatchEvent(new FocusEvent('focusout', { bubbles: true })); });
    };
    await rename('Trip', () => { updateConversation({ ...stored('one', 9), systemPrompt: 'Newer' }); });
    expect(conversations).toEqual([{ ...stored('one', 9), title: 'Trip', systemPrompt: 'Newer' }]);
    await rename('Ghost', () => replaceConversations([]));
    expect(conversations).toEqual([]);
  });
});
