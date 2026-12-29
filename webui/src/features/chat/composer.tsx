// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// The composer: one rounded bar with everything a turn needs. The `+` menu (attach images), the
// message field, the model for the next turn and a round Send or Stop. Chat owns the draft, the images, the keyboard handling and every send guard; this
// is the markup.
import React, { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ActionMenu, Button, IconButton } from '../../design-system/primitives';
import { localeTag } from '../../design-system/format';
import { t, type Locale } from '../../i18n/catalog';
import type { ChatTurn } from './history';
import { MAX_PROMPT_CHARACTERS } from './stream';

const MIN_ROWS = 1;
const MAX_ROWS = 8;
/** The character count appears from here on; before it, it says nothing a writer needs. */
const COUNT_FROM = MAX_PROMPT_CHARACTERS * 0.9;

export interface ComposerProps {
  readonly locale: Locale;
  readonly textareaRef: React.RefObject<HTMLTextAreaElement | null>;
  readonly draft: string;
  readonly onDraftChange: (value: string) => void;
  readonly images: ChatTurn['images'];
  readonly onRemoveImage: (index: number) => void;
  readonly canImage: boolean;
  readonly onAddImages: (files: FileList) => void;
  /** The model for the next turn (ModelPicker), in the composer's bar. */
  readonly picker: React.ReactNode;
  /** A request, history operation or image load is running. */
  readonly disabled: boolean;
  /** A request is running: Stop replaces Send. */
  readonly running: boolean;
  readonly canSend: boolean;
  readonly onSend: () => void;
  readonly onStop: () => void;
  readonly onKeyDown: (event: React.KeyboardEvent<HTMLTextAreaElement>) => void;
  readonly onCompositionStart: () => void;
  readonly onCompositionEnd: () => void;
}

// Grow from one to eight rows with the content, through the rows attribute rather than
// an inline height (CSP). Beyond eight rows the field scrolls internally.
function useAutoRows(field: React.RefObject<HTMLTextAreaElement | null>, value: string): number {
  const [rows, setRows] = useState(MIN_ROWS);
  const measure = useCallback((): void => {
    const node = field.current;
    if (!node) return;
    const style = window.getComputedStyle(node);
    const line = Number.parseFloat(style.lineHeight);
    const padding = Number.parseFloat(style.paddingTop) + Number.parseFloat(style.paddingBottom);
    if (!Number.isFinite(line) || line <= 0 || !Number.isFinite(padding)) return;
    // Measure at one row, so scrollHeight reflects the content rather than the current rows.
    const current = node.rows;
    node.rows = MIN_ROWS;
    // scrollHeight is rounded to whole pixels, so round rather than ceil (2 lines of 22.4px read as 45px).
    const needed = Math.round((node.scrollHeight - padding) / line);
    node.rows = current;
    setRows(Math.min(MAX_ROWS, Math.max(MIN_ROWS, needed)));
  }, [field]);
  useLayoutEffect(measure, [measure, value]);
  // The window, the model's name and the `+` menu change the field's width, and with it where the lines wrap.
  useEffect(() => {
    const node = field.current;
    if (!node || typeof ResizeObserver === 'undefined') return undefined;
    let width = node.offsetWidth;
    const observer = new ResizeObserver(() => {
      if (node.offsetWidth === width) return;
      width = node.offsetWidth;
      measure();
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [field, measure]);
  return rows;
}

export function Composer(props: ComposerProps): React.JSX.Element {
  const { locale } = props;
  const fileRef = useRef<HTMLInputElement>(null);
  const hintId = useId();
  const countId = useId();
  const rows = useAutoRows(props.textareaRef, props.draft);
  const full = props.draft.length >= MAX_PROMPT_CHARACTERS;
  const counted = props.draft.length >= COUNT_FROM;
  // Every 50 ms stream flush re-renders the composer; build the formatter once per locale.
  const number = useMemo(() => new Intl.NumberFormat(localeTag(locale)), [locale]);
  return <div className="chat-composer">
    {props.images.length ? <div className="chat-images">{props.images.map((image, index) => <figure key={`${image.name}-${index}`}><img src={image.dataUrl} alt={image.name} /><Button disabled={props.disabled} onClick={() => props.onRemoveImage(index)}>{t(locale, 'chat.images.remove', { name: image.name })}</Button></figure>)}</div> : null}
    <div className="chat-composer-box">
      {/* The `+` menu exists only while the model accepts images; the file input it opens
          stays outside the menu, so it is mounted whether or not the menu is open. */}
      {props.canImage ? <>
        <ActionMenu label={t(locale, 'chat.composer.add')} icon="add" placement="above" disabled={props.disabled} testId="chat-composer-add" actions={[{ id: 'attach', label: t(locale, 'chat.images.attach'), icon: 'attach', onSelect: () => fileRef.current?.click() }]} />
        <input ref={fileRef} className="chat-file-input" type="file" aria-label={t(locale, 'chat.images.label')} accept="image/png,image/jpeg,image/webp" multiple disabled={props.disabled} onChange={(event) => {
          const files = event.target.files;
          if (files) props.onAddImages(files);
          event.target.value = '';
        }} />
      </> : null}
      <textarea ref={props.textareaRef} rows={rows} placeholder={t(locale, 'chat.composer.placeholder')} aria-label={t(locale, 'chat.composer.label')} aria-describedby={counted ? `${hintId} ${countId}` : hintId} value={props.draft} maxLength={MAX_PROMPT_CHARACTERS} disabled={props.disabled} onChange={(event) => props.onDraftChange(event.target.value)} onCompositionStart={props.onCompositionStart} onCompositionEnd={props.onCompositionEnd} onKeyDown={props.onKeyDown} />
      <div className="chat-composer-bar">
        <div className="chat-composer-picker">{props.picker}</div>
        {props.running
          ? <IconButton className="chat-send" icon="stop" label={t(locale, 'chat.stop')} onClick={props.onStop} />
          : <IconButton className="chat-send" tone="primary" icon="send" label={t(locale, 'common.send')} disabled={!props.canSend} onClick={props.onSend} />}
      </div>
    </div>
    <span id={hintId} className="sr-only">{t(locale, 'chat.composer.hint')}</span>
    {counted ? <p className="chat-count" id={countId} data-full={full || undefined}>{t(locale, 'chat.composer.count', { count: number.format(props.draft.length), max: number.format(MAX_PROMPT_CHARACTERS) })}{full ? ` · ${t(locale, 'chat.composer.limit')}` : ''}</p> : null}
  </div>;
}
