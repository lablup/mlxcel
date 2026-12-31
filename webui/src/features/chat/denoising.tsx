// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// A turn that is still being denoised: the newest snapshot as plain text, with the characters
// that changed since the snapshot shown before it marked. Markdown waits for the committed text,
// so half-formed syntax never moves the layout.
import React, { memo, useMemo, useState } from 'react';
import { t, type Locale } from '../../i18n/catalog';
import { changedSegments, lineBlocks } from './denoising-diff';
import type { ChatTurn } from './history';
import { drawnText } from './markdown';

/** One channel of a snapshot. `live` marks changes; a stopped or failed turn keeps its last snapshot unmarked. */
export const DenoisingText = memo(function DenoisingText({ snapshot, channel, live, locale }: { snapshot: NonNullable<ChatTurn['preview']>; channel: 'content' | 'reasoning'; live: boolean; locale: Locale }): React.JSX.Element {
  const shown = drawnText(snapshot[channel]);
  // The text on screen before this snapshot. State, not a ref: a re-render with the same snapshot
  // (the elapsed clock, another turn's change) must keep the marks, and a new snapshot that changed
  // only the other channel must clear them.
  const [pair, setPair] = useState({ snapshot, previous: '', shown });
  if (pair.snapshot !== snapshot) setPair({ snapshot, previous: pair.shown, shown });
  const blocks = useMemo(() => lineBlocks(live ? changedSegments(pair.previous, pair.shown) : [{ text: pair.shown, changed: false }]), [live, pair]);
  return <>
    <span className="chat-denoising-text" data-testid="chat-denoising-text">{blocks.map((runs, block) => <span key={block} className="chat-denoising-block">{runs.map((run, index) => run.changed ? <mark key={index}>{run.text}</mark> : <React.Fragment key={index}>{run.text}</React.Fragment>)}</span>)}</span>
    {shown.length < snapshot[channel].length ? <span className="chat-markdown-note">{t(locale, 'chat.denoising.truncated')}</span> : null}
  </>;
});
