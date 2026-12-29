// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { consumeChatRequest, newConversation, replaceConversations, requestChat, sessionGeneration, setCurrentConversation, updateConversation, useChatRequest, useCurrentConversation, useHasConversations } from './session';
import type { ChatTurn } from './history';
beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); replaceConversations([]); });
afterEach(() => { replaceConversations([]); vi.unstubAllGlobals(); });
describe('bounded memory-only chat session', () => {
  it('admits fifty conversations but refuses a fifty-first without invalidating active generation', () => {
    const generation = sessionGeneration();
    for (let index = 0; index < 50; index++) expect(updateConversation(newConversation('Test conversation'))).toBe(true);
    expect(updateConversation(newConversation('Test conversation'))).toBe(false);
    expect(sessionGeneration()).toBe(generation);
  });
  it('increments replacement generation for imports, clear and logout but not normal turn updates', () => {
    const initial = sessionGeneration(); const conversation = newConversation('Test conversation');
    expect(updateConversation(conversation)).toBe(true); expect(sessionGeneration()).toBe(initial);
    replaceConversations([conversation]); expect(sessionGeneration()).toBe(initial + 1);
    updateConversation({ ...conversation, title: 'Updated' }); expect(sessionGeneration()).toBe(initial + 1);
    replaceConversations([]); expect(sessionGeneration()).toBe(initial + 2);
  });
  it('tells the shell whether there is a conversation without rendering it again for every update of one', () => {
    const seen: boolean[] = [];
    const root = createRoot(document.createElement('div'));
    act(() => root.render(createElement(() => { seen.push(useHasConversations()); return null; })));
    const conversation = newConversation('Test conversation');
    act(() => { updateConversation(conversation); });
    for (const title of ['one', 'two', 'three']) act(() => { updateConversation({ ...conversation, title }); });
    act(() => replaceConversations([]));
    expect(seen).toEqual([false, true, false]);
    act(() => root.unmount());
  });
  it('refuses oversized replacements atomically without changing the active generation', () => {
    const initial = sessionGeneration();
    expect(() => replaceConversations(Array.from({ length: 51 }, () => newConversation('Test conversation')))).toThrow('memory limit');
    expect(sessionGeneration()).toBe(initial);
    const conversation = newConversation('Test conversation'); conversation.systemPrompt = 'a'.repeat(16 * 1024 * 1024);
    expect(updateConversation(conversation)).toBe(false); expect(sessionGeneration()).toBe(initial);
  });
  it('bounds aggregate turns independently from the number of conversations', () => {
    const turn: ChatTurn = { id: 'turn', modelId: 'model', modelRevision: 1, inferenceId: 'model', modelName: 'Model', prompt: '', content: '', reasoning: '', tools: [], status: 'complete', finishReason: 'stop', usage: null, ttftMs: null, elapsedMs: null, error: null, parameters: {}, images: [], startedAt: 1 };
    const conversations = Array.from({ length: 10 }, () => ({ ...newConversation('Test conversation'), turns: Array.from({ length: 100 }, (_, index) => ({ ...turn, id: String(index) })) }));
    replaceConversations(conversations);
    expect(updateConversation({ ...newConversation('Test conversation'), turns: [turn] })).toBe(false);
  });
});
describe('requests from the sidebar and the shortcuts', () => {
  it('holds only the newest request, until it is consumed once', () => {
    expect(consumeChatRequest()).toBeNull();
    requestChat({ kind: 'new' });
    requestChat({ kind: 'select', id: 'a' });
    expect(consumeChatRequest()).toEqual({ kind: 'select', id: 'a' });
    expect(consumeChatRequest()).toBeNull();
  });
  it('is cleared by replacing the conversations, including logout', () => {
    requestChat({ kind: 'new' });
    replaceConversations([]);
    expect(consumeChatRequest()).toBeNull();
    requestChat({ kind: 'delete', id: 'a' });
    replaceConversations([newConversation('Imported')]);
    expect(consumeChatRequest()).toBeNull();
  });
  it('notifies subscribers of every request, also an identical one', () => {
    const seen: unknown[] = [];
    function Probe(): null { seen.push(useChatRequest()); return null; }
    const host = document.createElement('div');
    const root = createRoot(host);
    act(() => root.render(createElement(Probe)));
    const idle = seen.at(-1);
    act(() => requestChat({ kind: 'new' }));
    const first = seen.at(-1);
    expect(first).not.toBe(idle);
    act(() => requestChat({ kind: 'new' }));
    expect(seen.at(-1)).not.toBe(first);
    act(() => replaceConversations([]));
    expect(seen.at(-1)).toBe(idle);
    act(() => root.unmount());
  });
  it('keeps the open conversation through a replacement that still holds it, and drops it otherwise', () => {
    let current: string | null = null;
    function Probe(): null { current = useCurrentConversation(); return null; }
    const root = createRoot(document.createElement('div'));
    act(() => root.render(createElement(Probe)));
    const kept = newConversation('Kept');
    act(() => { replaceConversations([kept]); setCurrentConversation(kept.id); });
    expect(current).toBe(kept.id);
    act(() => replaceConversations([kept]));
    expect(current).toBe(kept.id);
    act(() => replaceConversations([]));
    expect(current).toBeNull();
    act(() => root.unmount());
  });
});
