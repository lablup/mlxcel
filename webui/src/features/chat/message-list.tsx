// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// The conversation's messages: each turn is a user message (inline-end) and an assistant
// message (inline-start), in the one scrolling region of the conversation pane.
import React, { memo, useCallback, useEffect, useId, useRef, useState } from 'react';
import { formatNumber, formatTokensPerSecond } from '../../design-system/format';
import { ActionMenu, Badge, Button, Disclosure, IconButton, Metadata } from '../../design-system/primitives';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import type { ChatTurn } from './history';
import { DenoisingText } from './denoising';
import { SafeMarkdown } from './markdown';
import { decodeRate } from './stream';
import { formatClock, isoTime, useNow } from './time';

// Status copy never prints the enum value itself; see the labels in strings.ts.
const STATUS_KEYS: Record<ChatTurn['status'], StringKey> = {
  streaming: 'chat.transcript.status.streaming',
  complete: 'chat.transcript.status.complete',
  cancelled: 'chat.transcript.status.cancelled',
  interrupted: 'chat.transcript.status.interrupted',
  error: 'chat.transcript.status.error',
};

/** Retry is offered only on a conversation's last turn, and only when it did not finish cleanly. */
export function canRetry(turn: ChatTurn, last: boolean): boolean {
  return last && (turn.status === 'error' || turn.status === 'interrupted');
}
/**
 * Every assistant turn that is not streaming can run again with the history before it. On the
 * last turn that did not finish cleanly the same action is named Retry; elsewhere Regenerate.
 */
export function canRegenerate(turn: ChatTurn): boolean {
  return turn.status !== 'streaming';
}

function Clock({ at, locale }: { at: number; locale: Locale }): React.JSX.Element | null {
  // startedAt 0 marks a turn imported from a version-1 payload, whose time is unknown; so is
  // an imported time a Date cannot hold (isoTime is then undefined).
  const iso = at > 0 ? isoTime(at) : undefined;
  return iso !== undefined ? <time className="chat-time" dateTime={iso}>{formatClock(at, locale)}</time> : null;
}

// The only per-second timer in Chat, mounted while its turn streams.
function Elapsed({ startedAt, denoising, locale }: { startedAt: number; denoising: boolean; locale: Locale }): React.JSX.Element {
  const now = useNow(1000);
  const seconds = startedAt > 0 ? Math.max(0, Math.floor((now - startedAt) / 1000)) : 0;
  return <>{t(locale, 'chat.message.elapsed', { status: t(locale, denoising ? 'chat.transcript.status.denoising' : STATUS_KEYS.streaming), seconds: String(seconds) })}</>;
}

function useCopy(): [StringKey | null, (text: string, done: StringKey, failed: StringKey) => void] {
  const [status, setStatus] = useState<StringKey | null>(null);
  const copy = (text: string, done: StringKey, failed: StringKey): void => {
    void (async () => { try { await navigator.clipboard.writeText(text); setStatus(done); } catch { setStatus(failed); } })();
  };
  return [status, copy];
}

// One action bar per message: copy, the message's own action, then its overflow menu.
function UserMessage({ turn, index, busy, locale, onEdit, onReuse }: { turn: ChatTurn; index: number; busy: boolean; locale: Locale; onEdit: (index: number) => void; onReuse: (index: number) => void }): React.JSX.Element {
  const [copyStatus, copy] = useCopy();
  return <div className="chat-message chat-message--user" data-role="user">
    <span className="chat-role sr-only">{t(locale, 'chat.message.you')}</span>
    <div className="chat-bubble chat-bubble--user">
      <p className="chat-prompt">{turn.prompt}</p>
      {turn.images.length > 0 ? <p className="chat-attachments">{t(locale, 'chat.transcript.images', { count: String(turn.images.length) })}</p> : null}
    </div>
    <div className="chat-message-tools">
      <div className="chat-message-actions" role="group" aria-label={t(locale, 'chat.message.prompt_actions')}>
        <IconButton label={t(locale, 'chat.message.copy_prompt')} icon="copy" onClick={() => copy(turn.prompt, 'chat.message.copied_prompt', 'chat.message.copy_prompt_failed')} />
        <IconButton label={t(locale, 'chat.transcript.edit')} icon="edit" disabled={busy} onClick={() => onEdit(index)} />
        <ActionMenu label={t(locale, 'chat.message.more_prompt')} actions={[{ id: 'reuse', label: t(locale, 'chat.message.reuse_prompt'), disabled: busy, onSelect: () => onReuse(index) }]} />
      </div>
      <Clock at={turn.startedAt} locale={locale} />
      <span className="chat-copy-status" role="status">{copyStatus === null ? '' : t(locale, copyStatus)}</span>
    </div>
  </div>;
}

function AssistantMessage({ turn, last, busy, canSend, locale, onRegenerate }: { turn: ChatTurn; last: boolean; busy: boolean; canSend: boolean; locale: Locale; onRegenerate: (turnId: string) => void }): React.JSX.Element {
  const [copyStatus, copy] = useCopy();
  const [details, setDetails] = useState(false);
  const detailsId = useId();
  const streaming = turn.status === 'streaming';
  // A denoising snapshot stands in for the answer until the committed text arrives; on a turn
  // that never finished it stays on screen, labelled as not final.
  const preview = turn.preview ?? null;
  const shown = preview ?? turn;
  // A model that skips its thinking still sends the empty block's line breaks.
  const thoughts = shown.reasoning.trim() !== '';
  // A snapshot opens the section and its end closes it; in between the reader's own choice stands.
  const previewing = preview !== null;
  const [reasoning, setReasoning] = useState({ previewing, open: previewing });
  if (reasoning.previewing !== previewing) setReasoning({ previewing, open: previewing });
  const rate = decodeRate(turn);
  const unknown = t(locale, 'chat.transcript.unknown');
  const retry = canRetry(turn, last);
  const finishedAt = turn.startedAt > 0 && turn.elapsedMs !== null ? turn.startedAt + Math.round(turn.elapsedMs) : turn.startedAt;
  return <div className="chat-message chat-message--assistant" data-role="assistant">
    <div className="chat-message-meta">
      <span className="chat-model-name">{turn.modelName}</span>
      <span className="chat-status" data-status={turn.status}>{streaming ? <Elapsed startedAt={turn.startedAt} denoising={preview !== null} locale={locale} /> : t(locale, STATUS_KEYS[turn.status])}</span>
    </div>
    <div className="chat-bubble chat-bubble--assistant">
      {/* Open while a snapshot is shown: the thinking is where most of the denoising happens. */}
      {thoughts ? <Disclosure className="chat-reasoning" label={streaming && !shown.content ? t(locale, 'chat.transcript.reasoning_thinking') : t(locale, 'chat.reasoning')} open={reasoning.open} onOpenChange={(open) => setReasoning({ ...reasoning, open })}><p className="chat-reasoning-text">{preview ? <DenoisingText snapshot={preview} channel="reasoning" live={streaming} locale={locale} /> : turn.reasoning}</p></Disclosure> : null}
      {streaming && !shown.content ? <p className="chat-waiting">{thoughts ? t(locale, 'chat.transcript.thinking') : t(locale, 'chat.transcript.waiting')}</p> : null}
      {preview === null ? <SafeMarkdown text={turn.content} streaming={streaming} locale={locale} /> : preview.content ? <p className="chat-denoising"><DenoisingText snapshot={preview} channel="content" live={streaming} locale={locale} /></p> : null}
      {preview !== null && !streaming && (preview.content || thoughts) ? <p className="chat-not-final" data-testid="chat-not-final">{t(locale, 'chat.denoising.not_final')}</p> : null}
      {turn.tools.map((tool) => {
        const name = tool.name || t(locale, 'chat.transcript.tool_name_pending');
        return <div key={tool.index} className="chat-tool" role="group" aria-label={t(locale, 'chat.transcript.tool_call', { name })}>
          <div className="chat-tool-head"><span className="chat-tool-label">{t(locale, 'chat.tool_call')}</span><code>{name}</code><Badge>{t(locale, 'chat.message.not_executed')}</Badge></div>
          <pre>{tool.arguments}</pre>
        </div>;
      })}
      {turn.error ? <p className="chat-turn-error" role="alert">{turn.error}</p> : null}
      {/* Always on screen, unlike the icon buttons below, which a mouse sees on hover only. */}
      {retry ? <Button className="chat-retry" icon="retry" disabled={busy || !canSend} onClick={() => onRegenerate(turn.id)}>{t(locale, 'chat.message.retry')}</Button> : null}
    </div>
    <div className="chat-message-tools">
      <Clock at={finishedAt} locale={locale} />
      <div className="chat-message-actions" role="group" aria-label={t(locale, 'chat.message.response_actions')}>
        <IconButton label={t(locale, 'chat.transcript.copy')} icon="copy" disabled={preview !== null} onClick={() => copy(turn.content, 'chat.transcript.copied', 'chat.transcript.copy_failed')} />
        {canRegenerate(turn) && !retry ? <IconButton label={t(locale, 'chat.message.regenerate')} icon="retry" disabled={busy || !canSend} onClick={() => onRegenerate(turn.id)} /> : null}
        <ActionMenu label={t(locale, 'chat.message.more_response')} actions={[{ id: 'details', label: t(locale, details ? 'chat.transcript.details_hide' : 'chat.transcript.details_show'), icon: 'details', onSelect: () => setDetails(!details) }]} />
      </div>
      <span className="chat-copy-status" role="status">{copyStatus === null ? '' : t(locale, copyStatus)}</span>
    </div>
    <div className="chat-details" id={detailsId} role="region" aria-label={t(locale, 'chat.transcript.details')} hidden={!details}>
      <Metadata className="chat-metrics" rows={[
        { label: t(locale, 'chat.transcript.finish_reason'), value: turn.finishReason ?? unknown },
        { label: t(locale, 'chat.transcript.usage'), value: turn.usage ? t(locale, 'chat.transcript.usage_value', { prompt: formatNumber(turn.usage.prompt_tokens, locale), completion: formatNumber(turn.usage.completion_tokens, locale), total: formatNumber(turn.usage.total_tokens, locale) }) : unknown },
        { label: t(locale, 'chat.transcript.first_delta'), value: turn.ttftMs === null ? unknown : `${formatNumber(Math.round(turn.ttftMs), locale)} ms` },
        { label: t(locale, 'chat.transcript.decode_rate'), value: rate === null ? unknown : formatTokensPerSecond(rate, locale) },
      ]} />
      <p>{t(locale, 'chat.transcript.metrics_note')}</p>
      <pre>{JSON.stringify(turn.parameters, null, 2)}</pre>
    </div>
  </div>;
}

// Historical turns are immutable, so memo keeps them out of every 50 ms stream flush.
const Turn = memo(function Turn({ turn, index, last, busy, canSend, locale, onEdit, onReuse, onRegenerate }: { turn: ChatTurn; index: number; last: boolean; busy: boolean; canSend: boolean; locale: Locale; onEdit: (index: number) => void; onReuse: (index: number) => void; onRegenerate: (turnId: string) => void }): React.JSX.Element {
  return <article className="chat-turn" aria-label={t(locale, 'chat.transcript.turn_label', { model: turn.modelName })}>
    <UserMessage turn={turn} index={index} busy={busy} locale={locale} onEdit={onEdit} onReuse={onReuse} />
    <AssistantMessage turn={turn} last={last} busy={busy} canSend={canSend} locale={locale} onRegenerate={onRegenerate} />
  </article>;
});

/** Whether a list `height` pixels tall shows the end of the conversation, or nearly. */
const atEnd = (node: HTMLElement, height: number): boolean => node.scrollHeight - node.scrollTop - height < 80;

// `canSend` is whether Send would be admitted now (a Ready chat model on a live connection):
// Regenerate and Retry send, so they are disabled exactly when Send is, rather than doing nothing on click.
export function MessageList({ turns, onEdit, onReuse, onRegenerate, busy, canSend = true, locale }: { turns: readonly ChatTurn[]; onEdit: (index: number) => void; onReuse: (index: number) => void; onRegenerate: (turnId: string) => void; busy: boolean; canSend?: boolean; locale: Locale }): React.JSX.Element {
  // Stable callbacks, so a parent re-render does not re-render every memoized turn.
  const editRef = useRef(onEdit); editRef.current = onEdit;
  const reuseRef = useRef(onReuse); reuseRef.current = onReuse;
  const regenerateRef = useRef(onRegenerate); regenerateRef.current = onRegenerate;
  const editAt = useCallback((index: number) => editRef.current(index), []);
  const reuseAt = useCallback((index: number) => reuseRef.current(index), []);
  const regenerateAt = useCallback((turnId: string) => regenerateRef.current(turnId), []);
  const scroll = useRef<HTMLDivElement>(null);
  const following = useRef(true);
  const [showJump, setShowJump] = useState(false);
  const last = turns.at(-1);
  // Follow new output only while the reader is at the end and not selecting text.
  const follow = useCallback(() => {
    if (following.current && scroll.current && window.getSelection()?.isCollapsed !== false) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, []);
  useEffect(follow, [follow, last?.content, last?.reasoning, last?.preview, last?.status, turns.length]);
  // A longer status line or draft under the list shrinks it, which would hide its last lines. Only a
  // reader who was at the end before the resize is kept there: opening Reasoning or the response
  // details moves the end away without a scroll event, and that place must not jump.
  useEffect(() => {
    const node = scroll.current;
    if (!node || typeof ResizeObserver === 'undefined') return undefined;
    let height = node.clientHeight;
    const observer = new ResizeObserver(() => {
      const wasAtEnd = atEnd(node, height);
      height = node.clientHeight;
      if (wasAtEnd) follow();
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [follow]);
  return <section className="chat-transcript" aria-label={t(locale, 'chat.transcript.label')}>
    <div className="chat-messages" ref={scroll} tabIndex={0} onScroll={() => {
      const node = scroll.current;
      if (!node) return;
      following.current = atEnd(node, node.clientHeight);
      setShowJump(!following.current);
    }}>{turns.map((turn, index) => <Turn key={turn.id} turn={turn} index={index} last={index === turns.length - 1} busy={busy} canSend={canSend} locale={locale} onEdit={editAt} onReuse={reuseAt} onRegenerate={regenerateAt} />)}</div>
    {showJump ? <Button className="chat-jump" onClick={() => { following.current = true; if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight; setShowJump(false); }}>{t(locale, 'chat.transcript.jump')}</Button> : null}
  </section>;
}
