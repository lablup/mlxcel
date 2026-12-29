// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { chatStrings } from './strings';
import { t } from '../../i18n/catalog';
import type { ChatTurn } from './history';
import { MessageList } from './message-list';
import { isDisabled } from '../../design-system/disabled';

const STARTED = Date.UTC(2026, 8, 19, 5, 30, 0);
const turn = (id: string, patch: Partial<ChatTurn> = {}): ChatTurn => ({ id, modelId: 'opaque', modelRevision: 1, inferenceId: 'model', modelName: 'qwen3-0.6b-4bit', prompt: `Prompt ${id}`, content: `Answer ${id}`, reasoning: '', tools: [], status: 'complete', finishReason: 'stop', usage: null, ttftMs: null, elapsedMs: 1500, error: null, parameters: {}, images: [], startedAt: STARTED, ...patch });
let host: HTMLDivElement;
let root: Root;
const onEdit = vi.fn();
const onReuse = vi.fn();
const onRegenerate = vi.fn();
function render(turns: ChatTurn[], busy = false, locale: 'en' | 'ko' = 'en', canSend = true): void { act(() => root.render(<MessageList turns={turns} onEdit={onEdit} onReuse={onReuse} onRegenerate={onRegenerate} busy={busy} canSend={canSend} locale={locale} />)); }
const named = (label: string): HTMLButtonElement[] => [...host.querySelectorAll<HTMLButtonElement>('button')].filter((button) => button.getAttribute('aria-label') === label || button.textContent === label);

beforeEach(() => { vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true); onEdit.mockReset(); onReuse.mockReset(); onRegenerate.mockReset(); host = document.createElement('div'); document.body.append(host); root = createRoot(host); });
afterEach(() => { act(() => root.unmount()); host.remove(); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('MessageList', () => {
  it('hides reasoning that is only line breaks, and leaves an opened Reasoning section open while the answer streams', () => {
    const streaming = (patch: Partial<ChatTurn>): ChatTurn => turn('a', { status: 'streaming', content: '', finishReason: null, elapsedMs: null, ...patch });
    const reasoning = (): HTMLElement | null => host.querySelector('.chat-reasoning');
    const isOpen = (): string | null | undefined => reasoning()?.querySelector(':scope > button')?.getAttribute('aria-expanded');
    render([streaming({ reasoning: '\n\n' })]);
    expect(reasoning()).toBeNull();
    expect(host.querySelector('.chat-waiting')?.textContent).toBe(t('en', 'chat.transcript.waiting'));
    render([streaming({ reasoning: '\n\nFirst' })]);
    expect(isOpen()).toBe('false');
    expect(host.querySelector('.chat-reasoning-text')?.textContent).toBe('\n\nFirst');
    act(() => reasoning()?.querySelector<HTMLButtonElement>(':scope > button')?.click());
    render([streaming({ reasoning: '\n\nFirst thought', content: 'Answer' })]);
    render([turn('a', { reasoning: '\n\nFirst thought', content: 'Answer' })]);
    expect(isOpen()).toBe('true');
    expect(host.querySelector('.chat-denoising, .chat-not-final')).toBeNull();
  });
  it('keeps the end in view when the list shrinks, but not a place the reader opened above it', () => {
    let resized = (): void => undefined;
    vi.stubGlobal('ResizeObserver', class { constructor(callback: () => void) { resized = callback; } observe(): void { /* The test resizes. */ } disconnect(): void { /* Nothing to release. */ } });
    render([turn('a')]);
    const list = host.querySelector<HTMLElement>('.chat-messages');
    if (!list) throw new Error('Missing list');
    const size = { scrollHeight: 1000, clientHeight: 400 };
    for (const key of ['scrollHeight', 'clientHeight'] as const) Object.defineProperty(list, key, { configurable: true, get: () => size[key] });
    resized(); list.scrollTop = 600;
    size.clientHeight = 300; resized();
    expect(list.scrollTop).toBe(1000);
    // Opening the reasoning of the last answer moves the end away without a scroll event.
    list.scrollTop = 700; size.scrollHeight = 1600;
    size.clientHeight = 260; resized();
    expect(list.scrollTop).toBe(700);
  });
  it('renders each turn as a user message and an assistant message with distinct role markup', () => {
    render([turn('a')]);
    const article = host.querySelector('article.chat-turn');
    expect(article?.getAttribute('aria-label')).toBe(t('en', 'chat.transcript.turn_label', { model: 'qwen3-0.6b-4bit' }));
    const user = article?.querySelector('.chat-message--user[data-role="user"]');
    const assistant = article?.querySelector('.chat-message--assistant[data-role="assistant"]');
    expect(user?.querySelector('.chat-role')?.textContent).toBe(t('en', 'chat.message.you'));
    expect(user?.querySelector('.chat-prompt')?.textContent).toBe('Prompt a');
    expect(assistant?.querySelector('.chat-model-name')?.textContent).toBe('qwen3-0.6b-4bit');
    expect(assistant?.querySelector('.chat-markdown')?.textContent).toContain('Answer a');
    // Send time on the prompt, completion time on the answer.
    expect(user?.querySelector('time')?.getAttribute('dateTime')).toBe(new Date(STARTED).toISOString());
    expect(assistant?.querySelector('time')?.getAttribute('dateTime')).toBe(new Date(STARTED + 1500).toISOString());
  });
  it('omits timestamps for turns imported from version-1 history', () => {
    render([turn('a', { startedAt: 0 })]);
    expect(host.querySelector('time')).toBeNull();
  });
  it('omits a timestamp a Date cannot hold instead of failing to render', () => {
    // Imported history bounds elapsedMs only as finite, so the completion time can pass the
    // largest time a Date holds (8.64e15 ms); formatting it would throw during render.
    render([turn('a', { elapsedMs: 1e300 }), turn('b', { startedAt: 8.64e15 + 1, elapsedMs: null })]);
    expect(host.querySelectorAll('article.chat-turn')).toHaveLength(2);
    expect([...host.querySelectorAll('time')].map((node) => node.getAttribute('dateTime'))).toEqual([new Date(STARTED).toISOString()]);
  });
  it.each(['complete', 'cancelled', 'interrupted', 'error'] as const)('labels a %s turn without printing the status value', (status) => {
    render([turn('a', { status, finishReason: status === 'complete' ? 'stop' : null })]);
    const label = host.querySelector(`.chat-status[data-status="${status}"]`)?.textContent ?? '';
    expect(label).toBe(t('en', `chat.transcript.status.${status}`));
    expect(label).not.toMatch(/streaming|complete|cancelled|interrupted|error/i);
  });
  it('keeps every status label and the completion announcement free of raw status words in both locales', () => {
    const keys = ['chat.transcript.status.streaming', 'chat.transcript.status.complete', 'chat.transcript.status.cancelled', 'chat.transcript.status.interrupted', 'chat.transcript.status.error', 'chat.announce.complete', 'chat.message.elapsed'];
    for (const entry of chatStrings.filter((item) => keys.includes(item.key))) for (const value of [entry.en, entry.ko]) expect(value, entry.key).not.toMatch(/streaming|complete|cancelled|interrupted|error/i);
  });
  it('counts elapsed seconds once a second while a turn streams, and stops when it ends', () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] });
    vi.setSystemTime(STARTED + 2_400);
    render([turn('a', { status: 'streaming', content: '', finishReason: null, elapsedMs: null })]);
    const status = (): string => host.querySelector('.chat-status')?.textContent ?? '';
    expect(status()).toBe(t('en', 'chat.message.elapsed', { status: t('en', 'chat.transcript.status.streaming'), seconds: '2' }));
    expect(host.textContent).toContain(t('en', 'chat.transcript.waiting'));
    act(() => { vi.advanceTimersByTime(1000); });
    expect(status()).toContain('3');
    act(() => { vi.advanceTimersByTime(2000); });
    expect(status()).toContain('5');
    render([turn('a')]);
    expect(status()).toBe(t('en', 'chat.transcript.status.complete'));
    expect(vi.getTimerCount()).toBe(0);
  });
  it('offers Regenerate on every finished answer, named Retry on a last turn that did not finish', () => {
    const retry = t('en', 'chat.message.retry');
    const regenerate = t('en', 'chat.message.regenerate');
    render([turn('a', { status: 'error' }), turn('b')]);
    expect(named(retry)).toHaveLength(0);
    expect(named(regenerate)).toHaveLength(2);
    render([turn('a'), turn('b', { status: 'cancelled' })]);
    expect(named(retry)).toHaveLength(0);
    expect(named(regenerate)).toHaveLength(2);
    render([turn('a'), turn('b', { status: 'interrupted' })]);
    expect(named(retry)).toHaveLength(1);
    expect(named(regenerate)).toHaveLength(1);
    // A streaming answer has nothing to run again yet.
    render([turn('a'), turn('b', { status: 'streaming', content: '', finishReason: null, elapsedMs: null })]);
    expect(named(regenerate)).toHaveLength(1);
    expect(named(retry)).toHaveLength(0);
    render([turn('a'), turn('b', { status: 'error', error: 'Generation failed' })]);
    // Retry is a labelled button right under the error, not one of the icons a mouse sees only on hover.
    expect(named(retry)[0].textContent).toBe(retry);
    expect(named(retry)[0].closest('.chat-message-actions')).toBeNull();
    expect(named(retry)[0].previousElementSibling?.textContent).toBe('Generation failed');
    act(() => named(retry)[0].click());
    expect(onRegenerate).toHaveBeenCalledExactlyOnceWith('b');
    act(() => named(regenerate)[0].click());
    expect(onRegenerate).toHaveBeenLastCalledWith('a');
    render([turn('a'), turn('b', { status: 'error' })], true);
    expect(isDisabled(named(retry)[0])).toBe(true);
    expect(isDisabled(named(regenerate)[0])).toBe(true);
    // Regenerate sends, so without a model Send would accept it is disabled like Send.
    render([turn('a'), turn('b', { status: 'error' })], false, 'en', false);
    expect(isDisabled(named(retry)[0])).toBe(true);
    expect(isDisabled(named(regenerate)[0])).toBe(true);
    expect(isDisabled(named(t('en', 'chat.transcript.edit'))[1])).toBe(false);
  });
  it('keeps one action bar per message: copy, its own action and an overflow menu, named by what they act on', () => {
    render([turn('a'), turn('b')]);
    expect(named(t('en', 'chat.transcript.edit'))).toHaveLength(2);
    expect(named(t('en', 'chat.message.copy_prompt'))).toHaveLength(2);
    expect(named(t('en', 'chat.transcript.copy'))).toHaveLength(2);
    expect(named(t('en', 'chat.message.more_prompt'))).toHaveLength(2);
    expect(named(t('en', 'chat.message.more_response'))).toHaveLength(2);
    for (const bar of host.querySelectorAll('.chat-message-actions')) expect(bar.getAttribute('role')).toBe('group');
    act(() => named(t('en', 'chat.transcript.edit'))[1].click());
    expect(onEdit).toHaveBeenCalledExactlyOnceWith(1);
    const more = named(t('en', 'chat.message.more_response'))[0];
    expect(more.getAttribute('aria-haspopup')).toBe('menu');
    // The details panel is closed until its overflow item opens it (browser spec).
    const panel = host.querySelector<HTMLElement>('.chat-details');
    expect(panel?.hidden).toBe(true);
    expect(panel?.getAttribute('aria-label')).toBe(t('en', 'chat.transcript.details'));
    expect(panel?.querySelector('.chat-metrics > dl')).not.toBeNull();
  });
  it('keeps reasoning collapsed as plain text and shows tool calls as inert cards', () => {
    render([turn('a', { reasoning: '<b>thinking</b>', tools: [{ index: 0, id: 'call', name: '', arguments: '{"x":1}' }] })]);
    const reasoning = host.querySelector('.chat-reasoning');
    expect(reasoning?.querySelector(':scope > button')?.getAttribute('aria-expanded')).toBe('false');
    expect(reasoning?.querySelector('.chat-reasoning-text')?.textContent).toBe('<b>thinking</b>');
    expect(reasoning?.querySelector('b, pre')).toBeNull();
    const tool = host.querySelector('.chat-tool');
    expect(tool?.getAttribute('aria-label')).toBe(t('en', 'chat.transcript.tool_call', { name: t('en', 'chat.transcript.tool_name_pending') }));
    expect(tool?.textContent).toContain(t('en', 'chat.tool_call'));
    expect(tool?.textContent).toContain(t('en', 'chat.message.not_executed'));
    expect(tool?.querySelector('pre')?.textContent).toBe('{"x":1}');
  });
  it('announces copy results and keeps the select-the-text fallback', async () => {
    const writeText = vi.fn().mockRejectedValueOnce(new Error('denied')).mockResolvedValue(undefined);
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } });
    render([turn('a')]);
    await act(async () => { named(t('en', 'chat.transcript.copy'))[0].click(); });
    expect(host.querySelector('.chat-message--assistant [role="status"]:not(button [role="status"])')?.textContent).toBe(t('en', 'chat.transcript.copy_failed'));
    await act(async () => { named(t('en', 'chat.message.copy_prompt'))[0].click(); });
    expect(writeText).toHaveBeenLastCalledWith('Prompt a');
    expect(host.querySelector('.chat-message--user [role="status"]:not(button [role="status"])')?.textContent).toBe(t('en', 'chat.message.copied_prompt'));
  });
  it('names the transcript in the active locale', () => {
    render([turn('a')], false, 'ko');
    expect(host.querySelector('section[aria-label]')?.getAttribute('aria-label')).toBe(t('ko', 'chat.transcript.label'));
  });
});
