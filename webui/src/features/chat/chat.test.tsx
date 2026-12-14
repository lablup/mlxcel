// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import bootstrap from '../../../../tests/fixtures/webui/examples/bootstrap.model-free.json';
import catalog from '../../../../tests/fixtures/webui/examples/catalog.page.json';
import { initialSnapshot } from '../../state/reducer';
import type { WebUiSnapshot } from '../../api/types';
import { WebUiHttpError, type ChatStreamHandlers } from '../../api/client';
import { t } from '../../i18n/catalog';
import { Chat } from './chat';
import { clockTime } from '../activity/format';
import { consumeNewConversationRequest, newConversation, replaceConversations, requestNewConversation, useConversations } from './session';
import type { ChatConversation, ChatTurn } from './history';
import { useGenerationDefaults } from '../settings/generation-preferences';
import { isDisabled } from '../../design-system/disabled';
let preferences: ReturnType<typeof useGenerationDefaults>;
function DefaultsControl(): null { preferences = useGenerationDefaults(); return null; }
let conversationCount = 0;
function ConversationsProbe(): null { conversationCount = useConversations().length; return null; }
function key(target: EventTarget, init: KeyboardEventInit & { keyCode?: number }): KeyboardEvent { const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }); if (init.keyCode !== undefined) Object.defineProperty(event, 'keyCode', { value: init.keyCode }); act(() => { target.dispatchEvent(event); }); return event; }
function parameter(name: string, value: string): void {
 const label = Array.from(host.querySelectorAll('label')).find(item => item.textContent?.startsWith(`Next turn ${name}`));
 const field = label?.querySelector('input'); if (!field) throw new Error(`Missing parameter ${name}`);
 act(() => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(field, value); field.dispatchEvent(new Event('input', { bubbles: true })); });
}
const completion = async (_id:string,_body:unknown,handlers:ChatStreamHandlers): Promise<void> => { handlers.onFrame({data:JSON.stringify({choices:[{index:0,delta:{content:'Hello'},finish_reason:'stop'}]}),event:'message',id:null,retry:null}); };
const mocked = vi.hoisted(() => ({ snapshot: null as WebUiSnapshot | null, stream: vi.fn(), select: vi.fn(), runtime: vi.fn(), load: vi.fn() }));
vi.mock('../../state', () => ({useWebUi:()=>mocked.snapshot,useWebUiActions:()=>({streamChatCompletions:mocked.stream,selectModel:mocked.select,refreshRuntime:mocked.runtime,loadModel:mocked.load})}));
let host: HTMLDivElement, root: Root;
function button(name:string): HTMLButtonElement { const value=Array.from(host.querySelectorAll('button')).find(item=>item.textContent===name);if(!value)throw new Error(`Missing ${name}`);return value; }
// The draft guard's confirmation: answer it, then let the resolved promise run its action.
async function answerDiscard(confirm: boolean): Promise<void> { const dialog = document.querySelector('[data-testid="chat-discard-draft-dialog"]'); if (!dialog) throw new Error('Missing discard dialog'); await act(async () => { document.querySelector<HTMLButtonElement>(`[data-testid="chat-discard-draft-dialog-${confirm ? 'confirm' : 'cancel'}"]`)?.click(); }); }
function input(text:string): HTMLTextAreaElement {const field=host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]');if(!field)throw new Error('Missing composer');act(()=>{Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value')?.set?.call(field,text);field.dispatchEvent(new Event('input',{bubbles:true}));});return field;}
beforeEach(()=>{
 vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT',true);replaceConversations([]);
 HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) { this.setAttribute('open', ''); };
 HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) { if (!this.hasAttribute('open')) return; this.removeAttribute('open'); this.dispatchEvent(new Event('close')); };
 const entry={...catalog.items[0],lifecycle:{...catalog.items[0].lifecycle,state:'ready'},capabilities:[{task:'chat',phase:'provider_ready',available:true,reason:null}]};
 mocked.snapshot={...initialSnapshot(),auth:{status:'authenticated',tokenPresent:true},bootstrap,connection:'ready',catalog:[entry],selectedModelId:entry.identity.id} as WebUiSnapshot;
 mocked.stream.mockReset();mocked.runtime.mockReset();mocked.runtime.mockResolvedValue({measurements:{}});mocked.load.mockReset();mocked.select.mockReset();
 host=document.createElement('div');document.body.append(host);root=createRoot(host);act(()=>root.render(<><DefaultsControl/><Chat locale="en"/></>));act(()=>preferences.reset());
});
afterEach(()=>{act(()=>preferences.reset());act(()=>root.unmount());host.remove();replaceConversations([]);vi.unstubAllGlobals();});
describe('Chat real component composition',()=>{
 it('sends frozen identity and explicit request parameters, then retains cancelled partial output',async()=>{
  let frame:ChatStreamHandlers|undefined;let signal:AbortSignal|undefined;
  mocked.stream.mockImplementation((_id:string,_body:unknown,handlers:ChatStreamHandlers,upstream:AbortSignal)=>{frame=handlers;signal=upstream;return new Promise<void>((_resolve,reject)=>upstream.addEventListener('abort',()=>reject(new DOMException('aborted','AbortError'))));});
  input('Hello');await act(async()=>button('Send').click());
  expect(mocked.stream.mock.calls[0][0]).toBe(catalog.items[0].identity.id);expect(mocked.stream.mock.calls[0][1]).toMatchObject({model:'alpha',stream:true,messages:[{role:'user',content:'Hello'}],stream_options:{include_usage:true}});
  await act(async()=>frame?.onFrame({data:JSON.stringify({choices:[{index:0,delta:{content:'Partial'},finish_reason:null}]}),event:'message',id:null,retry:null}));
  await act(async()=>button('Stop').click());
  expect(signal?.aborted).toBe(true);expect(host.textContent).toContain(t('en','chat.transcript.status.cancelled'));expect(host.textContent).toContain('Partial');expect(mocked.stream).toHaveBeenCalledOnce();expect(mocked.runtime).toHaveBeenCalledOnce();
 });
 for (const locale of ['en','ko'] as const) it(`announces a stopped request with a formatted clock time, never the raw RFC 3339 value (${locale})`,async()=>{
  const measuredAt='2026-10-15T19:02:45.302834164+00:00';
  mocked.runtime.mockResolvedValue({measurements:{active_requests:{measured_at:measuredAt}}});
  mocked.stream.mockImplementation((_id:string,_body:unknown,_handlers:ChatStreamHandlers,upstream:AbortSignal)=>new Promise<void>((_resolve,reject)=>upstream.addEventListener('abort',()=>reject(new DOMException('aborted','AbortError')))));
  act(()=>root.render(<><DefaultsControl/><Chat locale={locale}/></>));
  const field=host.querySelector<HTMLTextAreaElement>(`textarea[aria-label="${t(locale,'chat.composer.label')}"]`);if(!field)throw new Error('Missing composer');
  act(()=>{Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value')?.set?.call(field,'Hello');field.dispatchEvent(new Event('input',{bubbles:true}));});
  await act(async()=>button(t(locale,'common.send')).click());
  await act(async()=>button(t(locale,'chat.stop')).click());
  const announcement=host.querySelector('.chat-announcement')?.textContent??'';
  expect(announcement).not.toContain(measuredAt);expect(announcement).not.toMatch(/\d{4}-\d{2}-\d{2}T|\+00:00/);
  expect(announcement).toBe(t(locale,'chat.announce.aborted_observed',{time:clockTime(measuredAt,locale)}));
 });
 it('does not send Enter while composing or Shift+Enter',async()=>{
  const field=input('한글');
  await act(async()=>{field.dispatchEvent(new CompositionEvent('compositionstart',{bubbles:true}));field.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true,isComposing:true}));});expect(mocked.stream).not.toHaveBeenCalled();
  act(()=>{field.dispatchEvent(new CompositionEvent('compositionend',{bubbles:true}));field.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',shiftKey:true,bubbles:true}));});expect(mocked.stream).not.toHaveBeenCalled();
 });
 it('does not call inference for a response beyond the complete JSON transport budget',async()=>{
  if(mocked.snapshot?.bootstrap)mocked.snapshot={...mocked.snapshot,bootstrap:{...mocked.snapshot.bootstrap,media_limits:{...mocked.snapshot.bootstrap.media_limits,max_body_bytes:10}}};
  act(()=>root.render(<Chat locale="en"/>));parameter('max_tokens', '64');input('Hello');await act(async()=>button('Send').click());expect(mocked.stream).not.toHaveBeenCalled();expect(host.textContent).toContain('complete request exceeds');
  if (mocked.snapshot?.bootstrap) mocked.snapshot = { ...mocked.snapshot, bootstrap: { ...mocked.snapshot.bootstrap, media_limits: { ...mocked.snapshot.bootstrap.media_limits, max_body_bytes: bootstrap.media_limits.max_body_bytes } } };
  act(()=>root.render(<Chat locale="en"/>)); mocked.stream.mockImplementation(completion);
  await act(async()=>button('Send').click()); expect(mocked.stream.mock.calls[0][1]).toHaveProperty('max_tokens', 64);
 });
 it('preserves errored partial output without automatic retry on disconnect',async()=>{
  mocked.stream.mockImplementation(async(_id:string,_body:unknown,handlers:ChatStreamHandlers)=>{handlers.onFrame({data:JSON.stringify({choices:[{index:0,delta:{reasoning_content:'Thinking'},finish_reason:null}]}),event:'message',id:null,retry:null});throw new Error('disconnect');});
  input('Hello');await act(async()=>button('Send').click());expect(host.textContent).toContain('Thinking');expect(host.textContent).toContain('Generation failed or disconnected');expect(mocked.stream).toHaveBeenCalledOnce();
 });
 it('allows text-only generation when server image admission is disabled', async()=>{
  if(mocked.snapshot?.bootstrap)mocked.snapshot={...mocked.snapshot,bootstrap:{...mocked.snapshot.bootstrap,media_limits:{...mocked.snapshot.bootstrap.media_limits,max_images:0}}};
  act(()=>root.render(<Chat locale="en"/>));
  mocked.stream.mockImplementation(async(_id:string,_body:unknown,handlers:ChatStreamHandlers)=>{handlers.onFrame({data:JSON.stringify({choices:[{index:0,delta:{content:'Hello'},finish_reason:'stop'}]}),event:'message',id:null,retry:null});});
  input('Hello');await act(async()=>button('Send').click());
  expect(mocked.stream).toHaveBeenCalledOnce();expect(host.querySelector('input[accept="image/png,image/jpeg,image/webp"]')).toBeNull();expect(host.textContent).toContain(t('en','chat.announce.complete'));
 });

 it.each([['context overflow',400],['authentication expiration',401],['unavailable server',503]] as const)('does not retry or complete after %s',async(_name,status)=>{
  mocked.stream.mockRejectedValue(new WebUiHttpError(status,null));
  input('Hello');await act(async()=>button('Send').click());
  expect(mocked.stream).toHaveBeenCalledOnce();expect(host.textContent).toContain('Generation failed or disconnected');expect(host.textContent).not.toContain(t('en','chat.announce.complete'));
 });
 it('marks an empty completed transport as an error rather than a completed answer',async()=>{
  mocked.stream.mockResolvedValue(undefined);input('Hello');await act(async()=>button('Send').click());
  expect(mocked.stream).toHaveBeenCalledOnce();expect(host.textContent).toContain('Generation failed or disconnected');
 });

 it('inherits canonical session defaults and consumes valid overrides once', async () => {
  act(() => preferences.setDefaults({ temperature: 0.7, max_tokens: 32 }));
  parameter('temperature', '0'); parameter('seed', '0');
  mocked.stream.mockImplementation(completion);
  input('First'); await act(async () => button('Send').click());
  expect(mocked.stream.mock.calls[0][1]).toMatchObject({ temperature: 0, max_tokens: 32, seed: 0 });
  input('Second'); await act(async () => button('Send').click());
  expect(mocked.stream.mock.calls[1][1]).toMatchObject({ temperature: 0.7, max_tokens: 32 });
  expect(mocked.stream.mock.calls[1][1]).not.toHaveProperty('seed');
  expect(mocked.stream.mock.calls[1][1]).not.toHaveProperty('top_k');
 });
 it('rejects invalid drafts without consuming them or silently sending server defaults', async () => {
  parameter('max_tokens', '-1'); input('Hello');
  await act(async () => button('Send').click()); expect(mocked.stream).not.toHaveBeenCalled();
  expect(host.textContent).toContain('outside its supported range');
  parameter('max_tokens', '64'); parameter('temperature', 'NaN');
  await act(async () => button('Send').click()); expect(mocked.stream).not.toHaveBeenCalled();
  parameter('temperature', ''); mocked.stream.mockImplementation(completion);
  await act(async () => button('Send').click()); expect(mocked.stream.mock.calls[0][1]).toHaveProperty('max_tokens', 64);
  expect(mocked.stream.mock.calls[0][1]).not.toHaveProperty('temperature');
 });
 it('freezes running parameters and identity while changes apply to the next turn', async () => {
  let finish: (() => void) | undefined;
  mocked.stream.mockImplementation((_id:string,_body:unknown,handlers:ChatStreamHandlers) => new Promise<void>(resolve => { finish = () => { void completion(_id,_body,handlers); resolve(); }; }));
  act(() => preferences.setDefaults({ temperature: 0.2 })); input('First'); await act(async () => button('Send').click());
  const body = structuredClone(mocked.stream.mock.calls[0][1]);
  act(() => preferences.setDefaults({ temperature: 0.9 })); parameter('max_tokens', '128');
  const previous = mocked.snapshot?.catalog[0]; if (!previous || !mocked.snapshot) throw new Error('Missing fixture');
  mocked.snapshot = { ...mocked.snapshot, selectedModelId: 'second', catalog: [...mocked.snapshot.catalog, { ...previous, identity: { ...previous.identity, id: 'second', inference_id: 'second-inference', revision: 42 } }] };
  act(() => root.render(<><DefaultsControl/><Chat locale="en"/></>));
  expect(mocked.stream.mock.calls[0][1]).toEqual(body); expect(mocked.stream).toHaveBeenCalledOnce();
  await act(async () => finish?.()); mocked.stream.mockImplementation(completion);
  input('Second'); await act(async () => button('Send').click());
  expect(mocked.stream.mock.calls[1][0]).toBe('second');
  expect(mocked.stream.mock.calls[1][1]).toMatchObject({model: 'second-inference', temperature: 0.9, max_tokens: 128 });
  expect(mocked.stream.mock.calls[0][1]).toEqual(body);
 });

 describe('keyboard shortcuts', () => {
  const renderChat = (): void => act(() => root.render(<React.StrictMode><DefaultsControl/><ConversationsProbe/><Chat locale="en"/></React.StrictMode>));
  const composer = (): HTMLTextAreaElement => { const field = host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]'); if (!field) throw new Error('Missing composer'); return field; };
  it.each([['metaKey'], ['ctrlKey']] as const)('sends with %s+Enter from the composer', async (modifier) => {
   mocked.stream.mockImplementation(completion);
   const field = input('Hello');
   let event: KeyboardEvent | undefined;
   await act(async () => { event = key(field, { key: 'Enter', [modifier]: true }); });
   expect(event?.defaultPrevented).toBe(true);
   expect(mocked.stream).toHaveBeenCalledOnce();
   expect(mocked.stream.mock.calls[0][1]).toMatchObject({ messages: [{ role: 'user', content: 'Hello' }] });
  });
  it('does not send with Cmd/Ctrl+Enter during composition, on keyCode 229, or with an empty draft', async () => {
   const field = input('한글');
   await act(async () => { key(field, { key: 'Enter', metaKey: true, isComposing: true }); });
   await act(async () => { key(field, { key: 'Enter', ctrlKey: true, keyCode: 229 }); });
   act(() => { field.dispatchEvent(new CompositionEvent('compositionstart', { bubbles: true })); });
   await act(async () => { key(field, { key: 'Enter', metaKey: true }); });
   act(() => { field.dispatchEvent(new CompositionEvent('compositionend', { bubbles: true })); });
   expect(mocked.stream).not.toHaveBeenCalled();
   input('');
   await act(async () => { key(field, { key: 'Enter', metaKey: true }); });
   expect(mocked.stream).not.toHaveBeenCalled();
  });
  it('starts a new empty conversation with Ctrl+N from the composer on a non-Apple platform, but not mid-composition or with an extra modifier', async () => {
   renderChat();
   expect(conversationCount).toBe(0);
   input('draft text');
   const first = key(composer(), { key: 'n', ctrlKey: true });
   expect(first.defaultPrevented).toBe(true);
   // The draft is not discarded silently: Cancel keeps it, Discard starts the conversation.
   await answerDiscard(false);
   expect(conversationCount).toBe(0);
   expect(composer().value).toBe('draft text');
   key(composer(), { key: 'n', ctrlKey: true });
   await answerDiscard(true);
   expect(conversationCount).toBe(1);
   expect(composer().value).toBe('');
   key(composer(), { key: 'n', ctrlKey: true, isComposing: true });
   key(composer(), { key: 'n', ctrlKey: true, altKey: true });
   key(composer(), { key: 'n', ctrlKey: true, shiftKey: true });
   expect(conversationCount).toBe(1);
  });
  it('creates with Meta+N but leaves Ctrl+N as the native caret-movement binding on an Apple platform', async () => {
   const platform = vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue('MacIntel');
   try {
    renderChat();
    input('draft text');
    // Ctrl+N on macOS is Cocoa/Emacs "move down a line" inside a textarea; it must fall
    // through untouched, without preventDefault, so the native caret movement still happens.
    const ctrlEvent = key(composer(), { key: 'n', ctrlKey: true });
    expect(ctrlEvent.defaultPrevented).toBe(false);
    expect(conversationCount).toBe(0);
    expect(composer().value).toBe('draft text');
    const metaEvent = key(composer(), { key: 'N', metaKey: true });
    expect(metaEvent.defaultPrevented).toBe(true);
    await answerDiscard(true);
    expect(conversationCount).toBe(1);
    expect(composer().value).toBe('');
   } finally {
    platform.mockRestore();
   }
  });
  it('ignores a held key repeat for the composer new-conversation shortcut', async () => {
   renderChat();
   input('draft text');
   key(composer(), { key: 'n', ctrlKey: true, repeat: true });
   expect(conversationCount).toBe(0);
   expect(document.querySelector('[data-testid="chat-discard-draft-dialog"]')).toBeNull();
   expect(composer().value).toBe('draft text');
   key(composer(), { key: 'n', ctrlKey: true });
   await answerDiscard(true);
   expect(conversationCount).toBe(1);
  });
  it('consumes a pending request exactly once on mount under StrictMode', () => {
   act(() => root.render(<ConversationsProbe/>));
   requestNewConversation();
   renderChat();
   expect(conversationCount).toBe(1);
   expect(host.querySelector('[data-testid="chat-title"]')).not.toBeNull();
   act(() => root.render(<ConversationsProbe/>));
   renderChat();
   expect(conversationCount).toBe(1);
   expect(consumeNewConversationRequest()).toBe(false);
  });
  it('consumes a request raised while Chat is already mounted', () => {
   renderChat();
   act(() => requestNewConversation());
   expect(conversationCount).toBe(1);
   act(() => requestNewConversation());
   expect(conversationCount).toBe(2);
  });
  it('drops a request at the 50-conversation cap without creating one', () => {
   replaceConversations(Array.from({ length: 50 }, () => newConversation('Kept')));
   requestNewConversation();
   renderChat();
   expect(conversationCount).toBe(50);
   expect(consumeNewConversationRequest()).toBe(false);
   key(composer(), { key: 'n', metaKey: true });
   expect(conversationCount).toBe(50);
  });
 });
});

describe('conversation view', () => {
 const conversation = (title: string, updatedAt: number, turns: ChatTurn[] = []): ChatConversation => ({ ...newConversation(title), updatedAt, turns });
 const rows = (): HTMLButtonElement[] => Array.from(host.querySelectorAll<HTMLButtonElement>('button.chat-row-select'));
 const titles = (): string[] => rows().map((row) => row.querySelector('.chat-row-title')?.textContent ?? '');
 const labelled = (label: string): HTMLButtonElement => { const found = Array.from(host.querySelectorAll<HTMLButtonElement>('button')).find((item) => item.getAttribute('aria-label') === label); if (!found) throw new Error(`Missing ${label}`); return found; };
 const heading = (): string => host.querySelector('.chat-conversation-title')?.textContent ?? '';
 const frames = async (count = 4): Promise<void> => { for (let index = 0; index < count; index++) await act(async () => { await new Promise<void>((resolve) => requestAnimationFrame(() => resolve())); }); };
 const type = (field: HTMLInputElement, value: string): void => act(() => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(field, value); field.dispatchEvent(new Event('input', { bubbles: true })); });
 const renameField = (): HTMLInputElement => { const field = host.querySelector<HTMLInputElement>('input.chat-row-rename'); if (!field) throw new Error('Missing rename field'); return field; };
 beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); this.dispatchEvent(new Event('close')); };
 });
 it('lists conversations newest first, marks the current one and switches in one click, asking before it drops a draft', async () => {
  act(() => replaceConversations([conversation('Older', 1_000), conversation('Newer', 5_000)]));
  expect(titles()).toEqual(['Newer', 'Older']);
  expect(host.querySelector('nav.chat-list-pane')?.getAttribute('aria-label')).toBe(t('en', 'chat.list.label'));
  // Conversation navigation lives in the list: New conversation heads it.
  expect(host.querySelector('nav.chat-list-pane')?.contains(button(t('en', 'chat.new_conversation')))).toBe(true);
  expect(host.querySelector('[aria-current="true"]')).toBeNull();
  expect(rows()[1].textContent).toContain(t('en', 'chat.list.no_messages'));
  act(() => rows()[0].click());
  expect(heading()).toBe('Newer');
  input('draft text');
  act(() => rows()[1].click());
  await answerDiscard(false);
  expect(heading()).toBe('Newer');
  expect(host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')?.value).toBe('draft text');
  act(() => rows()[1].click());
  await answerDiscard(true);
  expect(rows()[1].getAttribute('aria-current')).toBe('true');
  expect(heading()).toBe('Older');
  expect(host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')?.value).toBe('');
 });
 it('disables switching while a request runs', async () => {
  act(() => replaceConversations([conversation('Other', 1_000)]));
  mocked.stream.mockImplementation(() => new Promise<void>(() => undefined));
  input('Hello'); await act(async () => button('Send').click());
  expect(heading()).toBe('Hello');
  expect(rows().every(isDisabled)).toBe(true);
  act(() => rows().find((row) => row.textContent?.includes('Other'))?.click());
  expect(heading()).toBe('Hello');
 });
 it('moves focus between rows with the arrow, Home and End keys', () => {
  act(() => replaceConversations([conversation('One', 3_000), conversation('Two', 2_000), conversation('Three', 1_000)]));
  act(() => rows()[0].focus());
  key(rows()[0], { key: 'ArrowDown' }); expect(document.activeElement).toBe(rows()[1]);
  key(rows()[1], { key: 'End' }); expect(document.activeElement).toBe(rows()[2]);
  key(rows()[2], { key: 'ArrowDown' }); expect(document.activeElement).toBe(rows()[2]);
  key(rows()[2], { key: 'Home' }); expect(document.activeElement).toBe(rows()[0]);
  key(rows()[0], { key: 'ArrowUp' }); expect(document.activeElement).toBe(rows()[0]);
 });
 it('renames inline: Enter or blur commits up to 120 characters, Escape and blank input keep the title', () => {
  act(() => replaceConversations([conversation('Plan', 1_000)]));
  act(() => labelled('Rename Plan').click());
  expect(document.activeElement).toBe(renameField()); expect(renameField().value).toBe('Plan');
  type(renameField(), 'Draft'); key(renameField(), { key: 'Escape' });
  expect(titles()).toEqual(['Plan']);
  act(() => labelled('Rename Plan').click()); type(renameField(), 'Trip'); key(renameField(), { key: 'Enter' });
  expect(titles()).toEqual(['Trip']);
  act(() => labelled('Rename Trip').click()); type(renameField(), 'x'.repeat(130)); act(() => renameField().blur());
  expect(titles()).toEqual(['x'.repeat(120)]);
  act(() => labelled(`Rename ${'x'.repeat(120)}`).click()); type(renameField(), '   '); key(renameField(), { key: 'Enter' });
  expect(titles()).toEqual(['x'.repeat(120)]);
  act(() => labelled(`Rename ${'x'.repeat(120)}`).click()); type(renameField(), 'Composing');
  key(renameField(), { key: 'Enter', isComposing: true });
  expect(renameField().value).toBe('Composing');
 });
 it('deletes a conversation only after confirming, and clears it when it was current', async () => {
  act(() => replaceConversations([conversation('Keep', 1_000), conversation('Drop', 2_000)]));
  act(() => rows()[0].click()); expect(heading()).toBe('Drop');
  const dialog = (): HTMLDialogElement | null => document.querySelector('dialog[data-testid="chat-delete-conversation-dialog"]');
  await act(async () => labelled('Delete Drop').click());
  expect(dialog()?.open).toBe(true); expect(dialog()?.textContent).toContain(t('en', 'chat.list.delete.confirm.title', { title: 'Drop' }));
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="chat-delete-conversation-dialog-cancel"]')?.click());
  expect(titles()).toEqual(['Drop', 'Keep']);
  await act(async () => labelled('Delete Drop').click());
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="chat-delete-conversation-dialog-confirm"]')?.click());
  expect(titles()).toEqual(['Keep']); expect(heading()).toBe(t('en', 'chat.conversation.default_title'));
 });
 it('shows an empty list and still creates a conversation on the first send', async () => {
  expect(host.querySelector('[data-testid="chat-list-empty"]')?.textContent).toContain(t('en', 'chat.list.empty.title'));
  mocked.stream.mockImplementation(completion);
  input('First prompt'); await act(async () => button('Send').click());
  expect(titles()).toEqual(['First prompt']);
 });
 it('explains the 50-conversation cap next to the disabled New conversation button', () => {
  act(() => replaceConversations(Array.from({ length: 50 }, (_, index) => conversation(`Chat ${index}`, index))));
  expect(isDisabled(button(t('en', 'chat.new_conversation')))).toBe(true);
  expect(host.querySelector('[data-testid="chat-list-limit"]')?.textContent).toBe(t('en', 'chat.list.limit'));
 });
 it('marks the Parameters tool with a dot while overrides or a system prompt differ from the defaults, and says so in its description', async () => {
  const tool = (): HTMLButtonElement | null => host.querySelector<HTMLButtonElement>('[data-testid="chat-settings-open"]');
  const description = (): string => document.getElementById(tool()?.getAttribute('aria-describedby') ?? '')?.textContent ?? '';
  expect(tool()?.getAttribute('aria-label')).toBe(t('en', 'chat.settings.title'));
  expect(tool()?.closest('.chat-scope-tool')?.hasAttribute('data-changed')).toBe(false);
  expect(tool()?.hasAttribute('aria-describedby')).toBe(false);
  parameter('seed', '7'); parameter('max_tokens', '64');
  expect(tool()?.closest('.chat-scope-tool')?.hasAttribute('data-changed')).toBe(true);
  expect(description()).toBe(t('en', 'chat.overrides', { keys: 'max_tokens, seed' }));
  expect(host.querySelector('[data-testid="chat-overrides"]')?.textContent).toBe(description());
  // The name never changes with the state.
  expect(tool()?.getAttribute('aria-label')).toBe(t('en', 'chat.settings.title'));
  await act(async () => button(t('en', 'chat.params.clear')).click());
  expect(tool()?.closest('.chat-scope-tool')?.hasAttribute('data-changed')).toBe(false);
  act(() => replaceConversations([conversation('Prompted', 1_000)]));
  act(() => rows()[0].click());
  const prompt = Array.from(host.querySelectorAll('[data-testid="chat-settings-drawer"] label')).find((label) => label.textContent?.startsWith(t('en', 'chat.settings.system_prompt')))?.querySelector('textarea');
  if (!prompt) throw new Error('Missing system prompt');
  act(() => { Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set?.call(prompt, 'Be brief.'); prompt.dispatchEvent(new Event('input', { bubbles: true })); });
  expect(description()).toBe(t('en', 'chat.params.changed_system'));
 });
 it('names the privacy tool and keeps its dot off while only image inclusion is checked', () => {
  const tool = (): HTMLButtonElement | null => host.querySelector<HTMLButtonElement>('[data-testid="chat-privacy-open"]');
  expect(tool()?.getAttribute('aria-label')).toBe(t('en', 'chat.privacy.summary'));
  expect(tool()?.closest('.chat-scope-tool')?.hasAttribute('data-changed')).toBe(false);
  // Including images alone saves nothing, so it is no change from memory-only.
  const images = Array.from(host.querySelectorAll<HTMLInputElement>('[data-testid="chat-privacy-dialog"] input[type="checkbox"]'))[1];
  act(() => images.click());
  expect(tool()?.closest('.chat-scope-tool')?.hasAttribute('data-changed')).toBe(false);
 });
 it('keeps the system prompt and next-turn parameters in the Parameters dialog, local history in its own dialog, and no drawer or details in the main column', () => {
  act(() => replaceConversations([conversation('Settings', 1_000)]));
  act(() => rows()[0].click());
  const parameters = host.querySelector('dialog[data-testid="chat-settings-drawer"]');
  const privacy = host.querySelector('dialog[data-testid="chat-privacy-dialog"]');
  expect(Array.from(parameters?.querySelectorAll('h3') ?? []).map((item) => item.textContent)).toEqual([t('en', 'chat.settings.summary'), t('en', 'chat.params.summary')]);
  expect(Array.from(parameters?.querySelectorAll('label') ?? []).some((label) => label.textContent?.startsWith(t('en', 'chat.settings.system_prompt')))).toBe(true);
  expect(parameters?.querySelector('input[type="checkbox"]')).toBeNull();
  expect(privacy?.querySelector('h2')?.textContent).toBe(t('en', 'chat.privacy.summary'));
  expect(privacy?.querySelector('input[type="checkbox"]')).not.toBeNull();
  expect(host.querySelector('.astryx-drawer')).toBeNull();
  expect(host.querySelectorAll('.chat-panes details')).toHaveLength(0);
  expect(parameters?.querySelectorAll('details')).toHaveLength(0);
 });
 it('keeps the Parameters dialog open on an Escape that only ends an IME composition, and closes on a plain Escape', async () => {
  act(() => replaceConversations([conversation('Dialog', 1_000)]));
  act(() => rows()[0].click());
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-settings-open"]')?.click());
  await frames();
  const dialog = host.querySelector<HTMLDialogElement>('dialog[data-testid="chat-settings-drawer"]');
  expect(dialog?.open).toBe(true);
  const prompt = Array.from(dialog?.querySelectorAll('label') ?? []).find((label) => label.textContent?.startsWith(t('en', 'chat.settings.system_prompt')))?.querySelector('textarea');
  if (!prompt) throw new Error('Missing system prompt');
  act(() => prompt.focus());
  await act(async () => { key(prompt, { key: 'Escape', isComposing: true }); key(prompt, { key: 'Escape', keyCode: 229 }); });
  expect(dialog?.open).toBe(true);
  await act(async () => { key(prompt, { key: 'Escape' }); });
  expect(dialog?.open).toBe(false);
  expect(host.querySelector('[data-testid="chat-settings-open"]')?.getAttribute('aria-expanded')).toBe('false');
 });
 it('retries a failed last turn with its stored prompt, in place, without touching the draft', async () => {
  mocked.stream.mockRejectedValueOnce(new Error('disconnect'));
  input('Tell me a story'); await act(async () => button('Send').click());
  expect(host.querySelector('.chat-status')?.getAttribute('data-status')).toBe('error');
  input('unsent draft');
  mocked.stream.mockImplementation(completion);
  await act(async () => labelled(t('en', 'chat.message.retry')).click());
  expect(mocked.stream).toHaveBeenCalledTimes(2);
  expect(mocked.stream.mock.calls[1][1]).toMatchObject({ messages: [{ role: 'user', content: 'Tell me a story' }] });
  expect(host.querySelectorAll('article.chat-turn')).toHaveLength(1);
  expect(host.querySelector('.chat-status')?.getAttribute('data-status')).toBe('complete');
  expect(host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')?.value).toBe('unsent draft');
 });
 it('regenerates the last answer in place with the same history, leaving the draft alone', async () => {
  mocked.stream.mockImplementation(completion);
  input('First'); await act(async () => button('Send').click());
  input('Second'); await act(async () => button('Send').click());
  input('unsent draft');
  const regenerate = (): HTMLButtonElement[] => Array.from(host.querySelectorAll<HTMLButtonElement>('button')).filter((item) => item.getAttribute('aria-label') === t('en', 'chat.message.regenerate'));
  expect(regenerate()).toHaveLength(2);
  await act(async () => regenerate()[1].click());
  expect(document.querySelector('[data-testid="chat-regenerate-dialog"]')).toBeNull();
  expect(mocked.stream).toHaveBeenCalledTimes(3);
  // The same request path and the same history: the first turn, then the second prompt again.
  expect(mocked.stream.mock.calls[2][1]).toMatchObject({ model: 'alpha', stream: true, messages: [{ role: 'user', content: 'First' }, { role: 'assistant', content: 'Hello' }, { role: 'user', content: 'Second' }] });
  expect(host.querySelectorAll('article.chat-turn')).toHaveLength(2);
  expect(host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')?.value).toBe('unsent draft');
 });
 it('asks before regenerating an earlier answer, which discards the turns after it', async () => {
  mocked.stream.mockImplementation(completion);
  input('First'); await act(async () => button('Send').click());
  input('Second'); await act(async () => button('Send').click());
  const regenerate = (): HTMLButtonElement[] => Array.from(host.querySelectorAll<HTMLButtonElement>('button')).filter((item) => item.getAttribute('aria-label') === t('en', 'chat.message.regenerate'));
  await act(async () => regenerate()[0].click());
  const dialog = document.querySelector<HTMLDialogElement>('dialog[data-testid="chat-regenerate-dialog"]');
  expect(dialog?.open).toBe(true);
  expect(dialog?.textContent).toContain(t('en', 'chat.message.regenerate.confirm.body'));
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="chat-regenerate-dialog-cancel"]')?.click());
  expect(mocked.stream).toHaveBeenCalledTimes(2);
  expect(host.querySelectorAll('article.chat-turn')).toHaveLength(2);
  await act(async () => regenerate()[0].click());
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="chat-regenerate-dialog-confirm"]')?.click());
  expect(mocked.stream).toHaveBeenCalledTimes(3);
  expect(mocked.stream.mock.calls[2][1]).toMatchObject({ messages: [{ role: 'user', content: 'First' }] });
  expect(host.querySelectorAll('article.chat-turn')).toHaveLength(1);
 });
 it('notes on the edit confirmation that the unsent draft is replaced', async () => {
  mocked.stream.mockImplementation(completion);
  input('First'); await act(async () => button('Send').click());
  input('draft text');
  await act(async () => labelled(t('en', 'chat.transcript.edit')).click());
  const edit = document.querySelector('dialog[data-testid="chat-edit-dialog"]');
  expect(edit?.textContent).toContain(t('en', 'chat.draft.discard.note'));
  await act(async () => document.querySelector<HTMLButtonElement>('[data-testid="chat-edit-dialog-cancel"]')?.click());
 });
 it('keeps focus on an enabled control when panes switch while a request runs', async () => {
  vi.stubGlobal('matchMedia', vi.fn((query: string) => ({ matches: query === '(max-width: 960px)', media: query, addEventListener: () => undefined, removeEventListener: () => undefined })));
  act(() => root.render(<><DefaultsControl/><Chat locale="en"/></>));
  mocked.stream.mockImplementation(() => new Promise<void>(() => undefined));
  input('Hello'); await act(async () => button('Send').click());
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-list-open"]')?.click());
  await frames(2);
  expect(document.activeElement).toBe(host.querySelector('[data-testid="chat-list-back"]'));
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-list-back"]')?.click());
  await frames(2);
  expect(document.activeElement).toBe(button(t('en', 'chat.stop')));
 });
 it('shows one pane at a time at 960px and below, switching from the conversation header and on selection', async () => {
  const listeners = new Set<() => void>();
  vi.stubGlobal('matchMedia', vi.fn((query: string) => ({ matches: query === '(max-width: 960px)', media: query, addEventListener: (_: string, listener: () => void) => listeners.add(listener), removeEventListener: (_: string, listener: () => void) => listeners.delete(listener) })));
  act(() => root.render(<><DefaultsControl/><Chat locale="en"/></>));
  act(() => replaceConversations([conversation('Mobile', 1_000)]));
  const panes = (): string | null => host.querySelector('.chat-panes')?.getAttribute('data-pane') ?? null;
  expect(panes()).toBe('conversation');
  expect(host.querySelector('nav.chat-list-pane')).not.toBeNull();
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-list-open"]')?.click());
  expect(panes()).toBe('list');
  await frames(2);
  expect(document.activeElement).toBe(button(t('en', 'chat.new_conversation')));
  await act(async () => rows()[0].click());
  expect(panes()).toBe('conversation');
  expect(heading()).toBe('Mobile');
  await frames(2);
  expect(document.activeElement).toBe(host.querySelector('textarea[aria-label="Message"]'));
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-list-open"]')?.click());
  await act(async () => host.querySelector<HTMLButtonElement>('[data-testid="chat-list-back"]')?.click());
  expect(panes()).toBe('conversation');
  expect(host.querySelector('[data-testid="chat-list-drawer"]')).toBeNull();
 });

});
