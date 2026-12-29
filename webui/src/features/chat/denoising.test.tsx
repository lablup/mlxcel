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
    const details = (): HTMLDetailsElement | null => host.querySelector('.chat-reasoning');
    expect(details()?.open).toBe(true);
    expect(details()?.querySelector('mark')?.textContent).toBe('Let me think');
    await snapshot('Let me think');
    expect(details()).toBeNull();
    expect(shown()).toBe('Let me think');
    await snapshot('Answer', 'Thought', 'stop'); await act(async () => stream?.finish());
    expect(details()?.open).toBe(false);
    expect(details()?.textContent).toContain('Thought');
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
    // The next request does not carry the draft.
    await send('Next');
    expect((mocked.stream.mock.calls[1][1] as { messages: unknown }).messages).toEqual([{ role: 'user', content: 'Hello' }, { role: 'user', content: 'Next' }]);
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
