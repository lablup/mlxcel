// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// The conversations under New conversation in the sidebar (and in the navigation drawer below
// 1024 px): one row per conversation, newest activity first. Selecting and deleting are
// requests Chat answers, because Chat owns the running request and the unsent draft; a rename
// touches neither and is written here.
import React, { memo, useCallback, useMemo, useRef, useState } from 'react';
import { ActionMenu, RowButton } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import type { ChatConversation } from './history';
import { updateConversation, useChatLocked, useConversations, useCurrentConversation, type ChatRequest } from './session';

/** The longest title a conversation keeps. */
export const TITLE_LIMIT = 120;
export const CONVERSATION_LIMIT = 50;
/** Rows before the rest fold behind Show all, so the other sections stay on screen. */
const RECENT_ROWS = 8;

type RowProps = { item: ChatConversation; current: boolean; disabled: boolean; locale: Locale; onRequest: (request: ChatRequest) => void };

// Memoized with a stable callback: a stream flush replaces only the streaming conversation, so
// the other rows skip the re-render.
const Row = memo(function Row({ item, current, disabled, locale, onRequest }: RowProps): React.JSX.Element {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState('');
  // The edit ends once, whichever of Enter, Escape or blur comes first; a ref, because the
  // blur a browser may fire while React removes the field still sees `editing` as true.
  const open = useRef(false);
  const composing = useRef(false);
  const selectRef = useRef<HTMLButtonElement>(null);
  const start = (): void => { open.current = true; setValue(item.title); setEditing(true); };
  // Enter and blur commit, Escape cancels. Keyboard endings return focus to the row;
  // a blur leaves it wherever the pointer or Tab moved it.
  const finish = (commit: boolean, refocus: boolean): void => {
    if (!open.current) return;
    open.current = false;
    setEditing(false);
    if (commit && !disabled && value.trim()) updateConversation({ ...item, title: value.slice(0, TITLE_LIMIT) });
    if (refocus) window.setTimeout(() => selectRef.current?.focus(), 0);
  };
  return <li className="chat-row" data-current={current || undefined}>
    {editing
      ? <input className="chat-row-rename" aria-label={t(locale, 'chat.list.rename_field', { title: item.title })} value={value} maxLength={TITLE_LIMIT} autoFocus
        onChange={(event) => setValue(event.currentTarget.value)}
        onCompositionStart={() => { composing.current = true; }} onCompositionEnd={() => { composing.current = false; }}
        onBlur={() => finish(true, false)}
        // Capture phase: an Escape that cancels the rename must not also reach the drawer
        // around the list (Astryx's layer stack listens on it) and close it.
        onKeyDownCapture={(event) => {
          if (event.key !== 'Escape' && event.key !== 'Enter') return;
          if (composing.current || event.nativeEvent.isComposing || event.keyCode === 229) return;
          event.preventDefault();
          event.stopPropagation();
          finish(event.key === 'Enter', true);
        }} />
      : <RowButton ref={selectRef} className="chat-row-select" title={item.title} aria-current={current ? 'page' : undefined} disabled={disabled && !current} onClick={() => onRequest({ kind: 'select', id: item.id })}>{item.title}</RowButton>}
    {editing ? null : <ActionMenu label={t(locale, 'chat.list.actions', { title: item.title })} disabled={disabled} actions={[
      { id: 'rename', label: t(locale, 'chat.list.rename'), icon: 'edit', onSelect: start },
      { id: 'delete', label: t(locale, 'common.delete'), icon: 'trash', onSelect: () => onRequest({ kind: 'delete', id: item.id }) },
    ]} />}
  </li>;
});

// Up/Down and Home/End move between the rows; Tab still reaches every control.
function moveFocus(event: React.KeyboardEvent<HTMLUListElement>): void {
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey || event.nativeEvent.isComposing) return;
  const rows = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button.chat-row-select:not(:disabled)'));
  const index = rows.findIndex((row) => row === event.target);
  if (index === -1) return;
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? rows.length - 1 : Math.min(rows.length - 1, Math.max(0, index + (event.key === 'ArrowDown' ? 1 : -1)));
  event.preventDefault();
  rows[next]?.focus();
}

export interface ConversationNavProps {
  readonly locale: Locale;
  /** Chat is the open route, so the conversation it shows is the current row. */
  readonly active: boolean;
  readonly onRequest: (request: ChatRequest) => void;
}

export function ConversationNav(props: ConversationNavProps): React.JSX.Element {
  const { locale } = props;
  const conversations = useConversations();
  const currentId = useCurrentConversation();
  const locked = useChatLocked();
  const [all, setAll] = useState(false);
  const sorted = useMemo(() => [...conversations].sort((a, b) => b.updatedAt - a.updatedAt), [conversations]);
  // The conversation Chat shows stays in the short list, however old it is.
  const shown = all ? sorted : sorted.filter((item, index) => index < RECENT_ROWS || item.id === currentId);
  const handler = useRef(props.onRequest); handler.current = props.onRequest;
  const onRequest = useCallback((request: ChatRequest) => handler.current(request), []);
  return <div className="chat-nav">
    <ul className="chat-list-rows" aria-label={t(locale, 'chat.list.label')} data-testid="chat-list" onKeyDown={moveFocus}>
      {shown.map((item) => <Row key={item.id} item={item} current={props.active && item.id === currentId} disabled={locked && props.active} locale={locale} onRequest={onRequest} />)}
    </ul>
    {sorted.length > RECENT_ROWS ? <RowButton className="chat-row-select chat-list-more" aria-expanded={all} onClick={() => setAll(!all)}>{all ? t(locale, 'chat.list.show_recent') : t(locale, 'chat.list.show_all', { count: String(sorted.length) })}</RowButton> : null}
    {conversations.length >= CONVERSATION_LIMIT ? <p className="chat-list-limit" data-testid="chat-list-limit">{t(locale, 'chat.list.limit')}</p> : null}
  </div>;
}
