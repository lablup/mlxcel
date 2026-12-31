// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { useSyncExternalStore } from 'react';
import type { ChatConversation, ChatTurn } from './history';
import { HISTORY_LIMITS } from './history';
let conversations: ChatConversation[] = [];
let generation = 0;
/** What the sidebar, the global shortcut or the palette asks Chat to do. Chat keeps every guard (a running request, an unsent draft), so the shell asks instead of acting. */
export type ChatRequest = { readonly kind: 'new' } | { readonly kind: 'select' | 'delete'; readonly id: string };
// Chat consumes a request on mount or on change. It is published through the same listener set
// as the conversations, so a mounted Chat sees it without a second store.
let pendingRequest: ChatRequest | null = null;
// The conversation Chat shows, null for a new one that nothing was sent in yet; and whether a
// request, a history operation or an image load blocks switching. Memory only, like the rest.
let currentId: string | null = null;
let locked = false;
// Show denoising (chat.tsx): a memory-only preference for the browser session, on by default.
let showDenoising = true;
const listeners = new Set<() => void>();
function subscribe(listener: () => void): () => void { listeners.add(listener); return () => { listeners.delete(listener); }; }
export function sessionGeneration(): number { return generation; }
/** The title is always supplied by the caller, localized; there is no English default. */
export function newConversation(title: string): ChatConversation {
  return { id: crypto.randomUUID(), title, systemPrompt: '', turns: [], updatedAt: Date.now() };
}
const turnBytes = new WeakMap<ChatTurn, number>();
function byteSize(turn: ChatTurn): number {
  const cached = turnBytes.get(turn);
  if (cached !== undefined) return cached;
  const size = new TextEncoder().encode(JSON.stringify(turn)).byteLength;
  turnBytes.set(turn, size); return size;
}
function bounded(next: ChatConversation[]): boolean {
  if (next.length > HISTORY_LIMITS.conversations || next.reduce((count, item) => count + item.turns.length, 0) > HISTORY_LIMITS.totalTurns) return false;
  // Exact JSON byte accounting, reusing immutable historical turn sizes rather than
  // serializing an entire origin's 16 MiB history on each 50 ms stream flush.
  const size = 2 + Math.max(0, next.length - 1) + next.reduce((sum, conversation) => sum + new TextEncoder().encode(JSON.stringify({ ...conversation, turns: [] })).byteLength + conversation.turns.reduce((count, turn) => count + byteSize(turn), 0) + Math.max(0, conversation.turns.length - 1), 0);
  return size <= HISTORY_LIMITS.jsonBytes;
}
function notify(): void { for (const listener of listeners) listener(); }
function publish(next: ChatConversation[]): void { conversations = next; notify(); }
/** Imports, Clear All and logout (an empty list) also drop a pending request, and the current conversation when it is gone. */
export function replaceConversations(next: ChatConversation[]): void {
  if (!bounded(next)) throw new Error('Conversation memory limit exceeded.');
  generation++;
  pendingRequest = null;
  if (!next.some((entry) => entry.id === currentId)) currentId = null;
  publish(next);
}
/** Asks the mounted, or the next mounted, Chat to act once; a later request replaces one not yet consumed. */
export function requestChat(request: ChatRequest): void { pendingRequest = request; notify(); }
/** The pending request, null when none. Every request is a new object, so asking twice is seen twice. */
export function useChatRequest(): ChatRequest | null {
  return useSyncExternalStore(subscribe, () => pendingRequest);
}
/** Clears and returns the pending request. Consume, then act: a second call finds nothing. */
export function consumeChatRequest(): ChatRequest | null {
  const request = pendingRequest;
  pendingRequest = null;
  return request;
}
export function setCurrentConversation(id: string | null): void { currentId = id; notify(); }
export function useCurrentConversation(): string | null {
  return useSyncExternalStore(subscribe, () => currentId);
}
export function setChatLocked(value: boolean): void { if (locked !== value) { locked = value; notify(); } }
export function useChatLocked(): boolean {
  return useSyncExternalStore(subscribe, () => locked);
}
export function updateConversation(value: ChatConversation): boolean {
  const next = conversations.some((entry) => entry.id === value.id) ? conversations.map((entry) => entry.id === value.id ? value : entry) : [...conversations, value];
  if (!bounded(next)) return false;
  publish(next); return true;
}
/** Changes only the title of the stored conversation, so an edit begun before its latest turn cannot undo that turn; nothing when it is gone. */
export function renameConversation(id: string, title: string): void {
  const stored = conversations.find((entry) => entry.id === id);
  if (stored !== undefined) updateConversation({ ...stored, title });
}
export function setShowDenoising(value: boolean): void { showDenoising = value; notify(); }
export function useShowDenoising(): boolean {
  return useSyncExternalStore(subscribe, () => showDenoising);
}
/** Whether there is any conversation: for the shell, which a stream's updates to one must not render again. */
export function useHasConversations(): boolean {
  return useSyncExternalStore(subscribe, () => conversations.length > 0);
}
/** What the sidebar shows of a conversation. */
export interface ConversationRow { readonly id: string; readonly title: string }
let rows: readonly ConversationRow[] = [];
let rowsOf = conversations;
function conversationRows(): readonly ConversationRow[] {
  if (rowsOf === conversations) return rows;
  rowsOf = conversations;
  const sorted = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt);
  if (sorted.length !== rows.length || sorted.some((entry, index) => entry.id !== rows[index].id || entry.title !== rows[index].title)) rows = sorted.map(({ id, title }) => ({ id, title }));
  return rows;
}
/** The conversations, newest activity first: the same list until a title, the order or the set changes, so a stream's updates to one do not render the sidebar again. */
export function useConversationRows(): readonly ConversationRow[] {
  return useSyncExternalStore(subscribe, conversationRows);
}
export function useConversations(): ChatConversation[] {
  return useSyncExternalStore(subscribe, () => conversations);
}
