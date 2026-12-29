// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// A turn that is still being denoised: the newest snapshot as plain text, with the characters
// that changed since the snapshot shown before it marked. Markdown waits for the committed text,
// so half-formed syntax never moves the layout.
import React, { memo, useMemo, useState } from 'react';
import { t, type Locale } from '../../i18n/catalog';
import { changedSegments } from './denoising-diff';
import { MAX_MARKDOWN_CHARS } from './markdown';

/** `live` marks changes; a stopped or failed turn keeps its last snapshot unmarked. */
export const DenoisingText = memo(function DenoisingText({ text, live, locale }: { text: string; live: boolean; locale: Locale }): React.JSX.Element {
  const shown = text.slice(0, MAX_MARKDOWN_CHARS);
  // The snapshot on screen before this one. State, not a ref: a re-render with the same text
  // (the elapsed clock, another turn's change) must keep the marks.
  const [pair, setPair] = useState({ previous: '', shown });
  if (pair.shown !== shown) setPair({ previous: pair.shown, shown });
  const segments = useMemo(() => live ? changedSegments(pair.previous, pair.shown) : [{ text: pair.shown, changed: false }], [live, pair]);
  return <>
    <span className="chat-denoising-text" data-testid="chat-denoising-text">{segments.map((segment, index) => segment.changed ? <mark key={index}>{segment.text}</mark> : <React.Fragment key={index}>{segment.text}</React.Fragment>)}</span>
    {text.length > MAX_MARKDOWN_CHARS ? <span className="chat-markdown-note">{t(locale, 'chat.markdown.truncated')}</span> : null}
  </>;
});
