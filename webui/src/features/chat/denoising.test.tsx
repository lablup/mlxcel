// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Show denoising through the real Chat: the control, the request body and the transcript.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import bootstrap from '../../../../tests/fixtures/webui/examples/bootstrap.model-free.json';
import catalog from '../../../../tests/fixtures/webui/examples/catalog.page.json';
import type { ChatStreamHandlers } from '../../api/client';
import type { WebUiSnapshot } from '../../api/types';
import { isDisabled } from '../../design-system/disabled';
import { t } from '../../i18n/catalog';
import { initialSnapshot } from '../../state/reducer';
import { Chat } from './chat';
import { replaceConversations, setShowDenoising } from './session';

const mocked = vi.hoisted(() => ({ snapshot: null as WebUiSnapshot | null, stream: vi.fn(), runtime: vi.fn() }));
vi.mock('../../state', () => ({ useWebUi: () => mocked.snapshot, useWebUiActions: () => ({ streamChatCompletions: mocked.stream, refreshRuntime: mocked.runtime, selectModel: vi.fn(), loadModel: vi.fn() }) }));

let host: HTMLDivElement;
let root: Root;
let stream: { handlers: ChatStreamHandlers; finish: () => void; fail: () => void } | null = null;
const chat = { task: 'chat', phase: 'provider_ready', available: true, reason: null };
const previews = { task: 'denoising_preview', phase: 'provider_ready', available: true, reason: null };

function mount(capabilities: unknown[]): void {
  const entry = { ...catalog.items[0], lifecycle: { ...catalog.items[0].lifecycle, state: 'ready' }, capabilities };
  mocked.snapshot = { ...initialSnapshot(), auth: { status: 'authenticated', tokenPresent: true }, bootstrap, connection: 'ready', catalog: [entry], selectedModelId: entry.identity.id } as WebUiSnapshot;
  act(() => root.render(<Chat locale="en" />));
}
const named = (label: string): HTMLButtonElement => {
  const found = [...host.querySelectorAll<HTMLButtonElement>('button')].find((item) => item.getAttribute('aria-label') === label || item.textContent === label);
  if (!found) throw new Error(`Missing ${label}`);
  return found;
};
async function send(text = 'Hello'): Promise<void> {
  const field = host.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]');
  if (!field) throw new Error('Missing composer');
  act(() => { Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set?.call(field, text); field.dispatchEvent(new Event('input', { bubbles: true })); });
  await act(async () => named('Send').click());
}
/** One snapshot, then the redraw it waits for. */
async function snapshot(content: string, reasoning = '', finish: string | null = null, wait = 50): Promise<void> {
  await act(async () => {
    stream?.handlers.onFrame({ data: JSON.stringify({ choices: [{ index: 0, delta: { content, reasoning_content: reasoning }, finish_reason: finish }] }), event: 'message', id: null, retry: null });
    await vi.advanceTimersByTimeAsync(wait);
  });
}
const control = (): HTMLInputElement | null => document.querySelector('[data-testid="chat-show-denoising"]');
const shown = (): string => host.querySelector('.chat-denoising')?.textContent ?? '';
const marks = (): string[] => [...host.querySelectorAll('.chat-denoising mark')].map((node) => node.textContent ?? '');
const frame = async (delta: unknown, finish: string | null = null): Promise<void> => {
  await act(async () => {
    stream?.handlers.onFrame({ data: JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] }), event: 'message', id: null, retry: null });
    await vi.advanceTimersByTimeAsync(50);
  });
};
const announcement = (): string => host.querySelector('.chat-announcement')?.textContent ?? '';

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  replaceConversations([]); setShowDenoising(true); stream = null;
  HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) { this.setAttribute('open', ''); };
  HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) { this.removeAttribute('open'); };
  mocked.runtime.mockReset(); mocked.runtime.mockResolvedValue({ measurements: {} });
  mocked.stream.mockReset();
  mocked.stream.mockImplementation((_id: string, _body: unknown, handlers: ChatStreamHandlers, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
    signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
    stream = { handlers, finish: resolve, fail: () => reject(new Error('disconnect')) };
  }));
  host = document.createElement('div'); document.body.append(host); root = createRoot(host);
});
afterEach(() => { act(() => root.unmount()); host.remove(); delete document.documentElement.dataset.reduceMotion; replaceConversations([]); setShowDenoising(true); vi.unstubAllGlobals(); vi.useRealTimers(); });

describe('Show denoising', () => {
  const plain = { model: 'alpha', stream: true, messages: [{ role: 'user', content: 'Hello' }], stream_options: { include_usage: true } };
  it.each([['no preview capability', [chat]], ['an unconfirmed one', [chat, { ...previews, available: false }]], ['one from before the load', [chat, { ...previews, phase: 'pre_load' }]]])('offers nothing and sends the ordinary request with %s', async (_name, capabilities) => {
    mount(capabilities);
    expect(control()).toBeNull();
    await send();
    expect(JSON.stringify(mocked.stream.mock.calls[0][1])).toBe(JSON.stringify(plain));
    // Its stream appends, as it always did.
    await snapshot('One '); await snapshot('two');
    expect(host.querySelector('.chat-markdown')?.textContent).toBe('One two');
    expect(announcement()).toBe(t('en', 'chat.announce.generating'));
  });
  it('is on by default, asks for previews, and keeps being off for later messages', async () => {
    mount([chat, previews]);
    expect(control()?.checked).toBe(true);
    await send();
    expect(mocked.stream.mock.calls[0][1]).toEqual({ ...plain, diffusing: true });
    await snapshot('Final', '', 'stop'); await act(async () => stream?.finish());
    act(() => control()?.click());
    expect(control()?.checked).toBe(false);
    expect(host.querySelector('[data-testid="chat-overrides"]')?.textContent).toBe(t('en', 'chat.denoising.hidden'));
    await send('Again');
    expect(mocked.stream.mock.calls[1][1]).not.toHaveProperty('diffusing');
    await act(async () => stream?.finish());
    act(() => root.unmount()); root = createRoot(host); mount([chat, previews]);
    expect(control()?.checked).toBe(false);
  });
  it('replaces snapshots as plain text, marks what changed, then renders the committed Markdown', async () => {
    mount([chat, previews]);
    await send();
    expect(host.querySelector('.chat-status')?.textContent).toContain(t('en', 'chat.transcript.status.denoising'));
    expect(announcement()).toBe(t('en', 'chat.announce.denoising'));
    await snapshot('**The cat');
    expect(shown()).toBe('**The cat');
    await snapshot('**The dog** sat');
    expect(shown()).toBe('**The dog** sat');
    expect(marks()).toEqual(['dog** sat']);
    // A clock tick redraws the turn without a new snapshot; the marks stay.
    await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
    expect(marks()).toEqual(['dog** sat']);
    await snapshot('**The dog**');
    expect(shown()).toBe('**The dog**');
    expect(host.querySelector('.chat-markdown')).toBeNull();
    expect(isDisabled(named('Copy response'))).toBe(true);
    expect(announcement()).toBe(t('en', 'chat.announce.denoising'));
    await snapshot('**The dog** ran.', '', 'stop'); await act(async () => stream?.finish());
    expect(host.querySelector('.chat-denoising')).toBeNull();
    expect(host.querySelector('.chat-markdown strong')?.textContent).toBe('The dog');
    expect(isDisabled(named('Copy response'))).toBe(false);
    expect(announcement()).toBe(t('en', 'chat.announce.complete'));
  });
  it('shows the thinking while it is denoised and closes it with the answer', async () => {
    mount([chat, previews]);
    await send();
    await snapshot('', 'Let me think');
    const details = (): HTMLElement | null => host.querySelector('.chat-reasoning');
    const isOpen = (): string | null | undefined => details()?.querySelector(':scope > button')?.getAttribute('aria-expanded');
    expect(isOpen()).toBe('true');
    expect(details()?.querySelector('mark')?.textContent).toBe('Let me think');
    await snapshot('Let me think');
    expect(details()).toBeNull();
    expect(shown()).toBe('Let me think');
    await snapshot('Answer', 'Thought', 'stop'); await act(async () => stream?.finish());
    expect(isOpen()).toBe('false');
    expect(details()?.textContent).toContain('Thought');
  });
  it('marks a channel only in the snapshot that changed it', async () => {
    mount([chat, previews]);
    await send();
    const thinking = (): string[] => [...host.querySelectorAll('.chat-reasoning mark')].map((node) => node.textContent ?? '');
    await snapshot('', 'Let me think'); await snapshot('Mars', 'Let me see');
    expect([thinking(), marks()]).toEqual([['see'], ['Mars']]);
    await snapshot('Mars is red', 'Let me see');
    expect([thinking(), marks()]).toEqual([[], ['is red']]);
  });
  it('appends the answer of a server that ignores the request', async () => {
    mount([chat, previews]);
    await send();
    await frame({ role: 'assistant' }); await frame({ content: 'One **two** ' });
    expect(host.querySelector('.chat-status')?.textContent).toContain(t('en', 'chat.transcript.status.streaming'));
    expect(host.querySelector('.chat-markdown strong')?.textContent).toBe('two');
    await frame({ content: 'three' }); await frame({}, 'stop'); await act(async () => stream?.finish());
    expect(host.querySelector('.chat-markdown')?.textContent).toBe('One two three');
    expect(host.querySelector('[data-testid="chat-not-final"]')).toBeNull();
    expect(isDisabled(named('Copy response'))).toBe(false);
    expect(announcement()).toBe(t('en', 'chat.announce.complete'));
  });
  it('says that a long draft is cut, without offering a copy, and cuts no emoji', async () => {
    mount([chat, previews]);
    await send();
    await snapshot(`${'x'.repeat(65_535)}😀 and more`);
    expect(host.querySelector('[data-testid="chat-denoising-text"]')?.textContent).toBe('x'.repeat(65_535));
    expect(host.querySelector('.chat-denoising .chat-markdown-note')?.textContent).toBe(t('en', 'chat.denoising.truncated'));
  });
  it('draws markup, links and images in a draft as text', async () => {
    mount([chat, previews]);
    await send();
    const hostile = '<img src=x onerror=alert(1)><script>alert(1)</script>\n[a](https://example.com) ![b](https://example.com/b.png) [c](javascript:alert(1))\n\u202Eltr\u0000';
    await snapshot(hostile, hostile); await snapshot(`${hostile} more`, `${hostile} more`);
    expect([...host.querySelectorAll('[data-testid="chat-denoising-text"]')].map((node) => node.textContent)).toEqual([`${hostile} more`, `${hostile} more`]);
    expect([...host.querySelectorAll('[data-testid="chat-denoising-text"] *')].map((node) => node.localName).filter((name) => name !== 'span' && name !== 'mark')).toEqual([]);
    expect([...host.querySelectorAll('[data-testid="chat-denoising-text"] *')].flatMap((node) => node.getAttributeNames()).filter((name) => name !== 'class')).toEqual([]);
  });
  it.each(['stop', 'error', 'leaving'] as const)('leaves no timer behind after %s, and ignores later snapshots', async (end) => {
    document.documentElement.dataset.reduceMotion = 'true';
    mount([chat, previews]);
    const idle = vi.getTimerCount();
    await send();
    // The redraw under reduced motion is still waiting when the turn ends.
    await snapshot('Draft', '', null, 0);
    expect(vi.getTimerCount()).toBeGreaterThan(idle);
    if (end === 'stop') await act(async () => named('Stop').click()); else if (end === 'error') await act(async () => stream?.fail()); else await act(async () => root.render(<></>));
    // Dialogs return focus in a timer of no delay when they close with the page.
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(vi.getTimerCount()).toBeLessThanOrEqual(idle);
    await snapshot('Late draft', '', null, 1_000);
    if (end === 'leaving') await act(async () => root.render(<Chat locale="en" />));
    expect(host.textContent).not.toContain('Late draft');
  });
  it('shows no reasoning section for a thinking block that holds only line breaks', async () => {
    mount([chat, previews]);
    await send();
    await snapshot('Draft', '\n\n');
    expect(host.querySelector('.chat-reasoning')).toBeNull();
    await snapshot('Answer', '\n\n', 'stop'); await act(async () => stream?.finish());
    expect(host.querySelector('.chat-reasoning')).toBeNull();
  });
  it.each(['stop', 'error'] as const)('keeps the last snapshot after %s, labelled as not final and not copyable', async (end) => {
    mount([chat, previews]);
    await send();
    await snapshot('First draft'); await snapshot('Second draft');
    if (end === 'stop') await act(async () => named('Stop').click()); else await act(async () => stream?.fail());
    expect(shown()).toBe('Second draft');
    expect(marks()).toEqual([]);
    expect(host.querySelector('[data-testid="chat-not-final"]')?.textContent).toBe(t('en', 'chat.denoising.not_final'));
    expect(host.querySelector('.chat-status')?.textContent).toBe(t('en', end === 'stop' ? 'chat.transcript.status.cancelled' : 'chat.transcript.status.error'));
    expect(isDisabled(named('Copy response'))).toBe(true);
    // No message promises that partial output is preserved.
    if (end === 'error') expect([host.querySelector('.chat-turn-error')?.textContent, announcement()]).toEqual([t('en', 'chat.error.denoising_failed'), t('en', 'chat.announce.denoising_failed')]);
    // The next request does not carry the draft.
    await send('Next');
    expect((mocked.stream.mock.calls[1][1] as { messages: unknown }).messages).toEqual([{ role: 'user', content: 'Hello' }, { role: 'user', content: 'Next' }]);
  });
  it('retries a failed draft with a fresh request in its place', async () => {
    mount([chat, previews]);
    await send();
    await snapshot('Broken draft'); await act(async () => stream?.fail());
    await act(async () => named('Retry response').click());
    expect(mocked.stream.mock.calls[1][1]).toEqual(mocked.stream.mock.calls[0][1]);
    expect(host.textContent).not.toContain('Broken draft');
    await snapshot('Answer', '', 'stop'); await act(async () => stream?.finish());
    expect(host.querySelectorAll('.chat-turn')).toHaveLength(1);
    expect(host.querySelector('.chat-markdown')?.textContent).toBe('Answer');
  });
  it('keeps a running turn as it was sent when the option or the model changes', async () => {
    mount([chat, previews]);
    await send();
    await snapshot('First');
    act(() => control()?.click());
    await snapshot('Second');
    expect(shown()).toBe('Second');
    // The provider reloaded without previews, or another model was selected.
    mount([chat]);
    expect(control()).toBeNull();
    await snapshot('Third');
    expect(shown()).toBe('Third');
    await snapshot('Done', '', 'stop'); await act(async () => stream?.finish());
    expect(host.querySelector('.chat-markdown')?.textContent).toBe('Done');
    await send('Next');
    expect(mocked.stream.mock.calls[1][1]).not.toHaveProperty('diffusing');
  });
  it.each(['system', 'settings'] as const)('redraws more slowly under reduced motion from the %s, and shows the committed answer at once', async (source) => {
    if (source === 'settings') document.documentElement.dataset.reduceMotion = 'true';
    else vi.stubGlobal('matchMedia', (query: string) => ({ matches: query.includes('reduced-motion'), addEventListener: () => undefined, removeEventListener: () => undefined }));
    mount([chat, previews]);
    await send();
    await snapshot('First', '', null, 100);
    expect(shown()).toBe('');
    await snapshot('Second', '', null, 400);
    expect(shown()).toBe('Second');
    await snapshot('Done', '', 'stop', 0); await act(async () => stream?.finish());
    expect(host.querySelector('.chat-markdown')?.textContent).toBe('Done');
  });
});
