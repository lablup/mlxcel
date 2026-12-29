// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ConversationNav } from './conversation-nav';
import { importConversations } from './history';
import { replaceConversations, setCurrentConversation } from './session';

let host: HTMLDivElement;
let root: Root;
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); host = document.createElement('div'); document.body.append(host); root = createRoot(host); });
afterEach(() => { act(() => root.unmount()); host.remove(); replaceConversations([]); vi.unstubAllGlobals(); });

describe('ConversationNav', () => {
  it('lists an imported conversation whose update time a Date cannot hold instead of failing to render', () => {
    // History accepts any safe integer here, which reaches past the largest Date (8.64e15 ms).
    replaceConversations(importConversations(JSON.stringify({ version: 2, conversations: [{ id: 'far', title: 'Far future', systemPrompt: '', turns: [], updatedAt: Number.MAX_SAFE_INTEGER }] })));
    act(() => root.render(<ConversationNav locale="en" active onRequest={vi.fn()} />));
    expect(host.querySelector('.chat-row-select')?.textContent).toBe('Far future');
  });

  it('marks the open conversation only while Chat is the route, and asks for one from any route', () => {
    replaceConversations(importConversations(JSON.stringify({ version: 2, conversations: [{ id: 'one', title: 'One', systemPrompt: '', turns: [], updatedAt: 1 }] })));
    setCurrentConversation('one');
    const onRequest = vi.fn();
    act(() => root.render(<ConversationNav locale="en" active={false} onRequest={onRequest} />));
    expect(host.querySelector('[aria-current]')).toBeNull();
    act(() => host.querySelector<HTMLButtonElement>('.chat-row-select')?.click());
    expect(onRequest).toHaveBeenCalledExactlyOnceWith({ kind: 'select', id: 'one' });
    act(() => root.render(<ConversationNav locale="en" active onRequest={onRequest} />));
    expect(host.querySelector('.chat-row-select')?.getAttribute('aria-current')).toBe('page');
  });
});
