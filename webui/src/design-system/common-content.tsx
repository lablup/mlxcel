// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// What the screens behind sign-in are made of, over ui-common: cards, lists, disclosures, links and
// the empty, waiting, progress and notice states. No first-paint module may import this file: the
// bundler keeps every export any chunk uses in the chunk of the first importer.
import React, { useEffect, useState } from 'react';
import { Banner } from '@lablup/ui-common/Banner';
import { Card as CommonCard } from '@lablup/ui-common/Card';
import { Collapsible } from '@lablup/ui-common/Collapsible';
import { EmptyState as CommonEmptyState } from '@lablup/ui-common/EmptyState';
import { List as CommonList, ListItem } from '@lablup/ui-common/List';
import { ProgressBar as CommonProgressBar } from '@lablup/ui-common/ProgressBar';
import { Skeleton } from '@lablup/ui-common/Skeleton';
import { SmoothHeight as CommonSmoothHeight } from '@lablup/ui-common/components/SmoothHeight';
import { Icon, type IconName } from './icons';

export { Link } from '@lablup/ui-common/Link';

export function List(props: { children: React.ReactNode; label?: string; className?: string; testId?: string; onKeyDown?: (event: React.KeyboardEvent<HTMLElement>) => void }): React.JSX.Element {
  return <CommonList aria-label={props.label} className={props.className} data-testid={props.testId} onKeyDown={props.onKeyDown}>{props.children}</CommonList>;
}

export interface ListRowProps {
  readonly label: React.ReactNode;
  readonly description?: React.ReactNode;
  /** A control or glyph at the inline end; a press on a control there does not activate the row. */
  readonly end?: React.ReactNode;
  /** The row stands for where the person is (aria-current="page" on its button). */
  readonly current?: boolean;
  readonly disabled?: boolean;
  readonly onClick?: () => void;
  readonly className?: string;
  readonly title?: string;
  /** Written as data-anchor on the row. */
  readonly anchor?: string;
  readonly testId?: string;
  /** The row element; the row's own button is its first button. */
  readonly ref?: React.Ref<HTMLLIElement>;
}

/** A list row that activates as a whole through its own button. */
export function ListRow(props: ListRowProps): React.JSX.Element {
  // ListItem passes its rest props to the row, and moves aria-current to the button itself.
  const rest = { 'data-testid': props.testId, 'data-anchor': props.anchor, 'data-current': props.current || undefined, title: props.title, ...(props.current ? { 'aria-current': 'page' as const } : {}) };
  return <ListItem {...rest} ref={props.ref} className={props.className} label={props.label} description={props.description} endContent={props.end} isSelected={props.current} isDisabled={props.disabled} onClick={props.onClick} />;
}

/** A section that opens and closes under its own button. Pass the content as a function to build it only while open. */
export function Disclosure(props: { label: React.ReactNode; children: React.ReactNode | (() => React.ReactNode); open?: boolean; onOpenChange?: (open: boolean) => void; className?: string; testId?: string }): React.JSX.Element {
  const [ownOpen, setOwnOpen] = React.useState(false);
  const open = props.open ?? ownOpen;
  const change = (next: boolean): void => { setOwnOpen(next); props.onOpenChange?.(next); };
  return (
    <Collapsible className={`ds-disclosure ${props.className ?? ''}`.trim()} data-testid={props.testId} trigger={props.label} chevronPosition="start" isOpen={open} onOpenChange={change}>
      {typeof props.children === 'function' ? (open ? props.children() : null) : props.children}
    </Collapsible>
  );
}

// Astryx Card renders a role-less div, so product cards pass their landmark role
// (an aria-label on a role-less div is an axe aria-prohibited-attr failure).
export function Card(props: { children: React.ReactNode; className?: string; role?: 'article' | 'region'; ariaLabel?: string; tabIndex?: number }): React.JSX.Element {
  return <CommonCard className={`ds-card surface-card ${props.className ?? ''}`.trim()} role={props.role ?? 'article'} aria-label={props.ariaLabel} tabIndex={props.tabIndex}>{props.children}</CommonCard>;
}

export function ProgressBar(props: { label: string; value?: number; detail?: string }): React.JSX.Element {
  const value = props.value === undefined || !Number.isFinite(props.value) ? undefined : Math.max(0, Math.min(100, props.value));
  return <div className="ds-progress"><CommonProgressBar value={value} isIndeterminate={value === undefined} label={props.label} isLabelHidden className="ds-progress__bar" />{props.detail ? <small>{props.detail}</small> : null}</div>;
}

// One 40 px icon at rest, a title, one line of text and the view's primary action (while a list
// is empty the empty state owns that action). The product outline puts the title at level two.
export function EmptyState(props: { title: string; body: string; action?: React.ReactNode; icon?: IconName; testId?: string }): React.JSX.Element {
  return <section className="ds-empty" data-testid={props.testId}><CommonEmptyState title={props.title} description={props.body} icon={<Icon name={props.icon ?? 'models'} className="ds-empty__icon" />} headingLevel={2} actions={props.action} /></section>;
}

/**
 * A notice banner over Astryx Banner: information, a warning or a success that belongs to the
 * view under it. Errors are not notices: they are the inline error banner (ErrorBanner). The
 * banner is a polite status, its optional action sits at its end, and it has no collapsible body.
 */
export function NoticeBanner(props: { tone: 'info' | 'warning' | 'success'; title: string; body?: string; action?: React.ReactNode; testId?: string }): React.JSX.Element {
  return <div className="ds-notice" data-tone={props.tone} data-testid={props.testId}><Banner status={props.tone} title={props.title} description={props.body} endContent={props.action} collapsible={false} /></div>;
}

// One announced status for a whole waiting region, with the localized label kept
// visible. Astryx skeletons are always decorative; the region owns the single status.
export function LoadingStatus(props: { label: string; rows?: number }): React.JSX.Element {
  return <div className="ds-loading" role="status">
    <p className="ds-loading__label">{props.label}</p>
    <div className="ds-loading__shapes" aria-hidden="true">{Array.from({ length: props.rows ?? 3 }, (_, index) => <Skeleton key={index} width="100%" height="20px" />)}</div>
  </div>;
}

// Covers the package transition (motion-standard) with margin for the last change.
const SETTLE_MS = 400;

// Animates height changes while `animate` is true (for example, while operations are
// in flight) and for one settle window after it turns false, so the final change
// still animates. SmoothHeight's active state pins an inline height with
// overflow:hidden; releasing it once settled means a steady list never clips the focus
// rings of controls at its edges.
export function SmoothHeight(props: { animate: boolean; children: React.ReactNode }): React.JSX.Element {
  const [previous, setPrevious] = useState(props.animate);
  const [settling, setSettling] = useState(false);
  // Bumped on every transition to false, even while already settling, so the effect
  // below always restarts a fresh SETTLE_MS window from the latest one. Keying the
  // effect on `settling` alone missed a false -> true -> false sequence inside the
  // window: setSettling(true) while settling was already true is a no-op value-wise,
  // so the effect would not rerun and the original timer ended the window early.
  const [settledFrom, setSettledFrom] = useState(0);
  if (previous !== props.animate) {
    setPrevious(props.animate);
    if (!props.animate) {
      setSettling(true);
      setSettledFrom((token) => token + 1);
    }
  }
  useEffect(() => {
    if (!settling) return;
    const timer = window.setTimeout(() => setSettling(false), SETTLE_MS);
    return () => window.clearTimeout(timer);
  }, [settling, settledFrom]);
  return <CommonSmoothHeight active={props.animate || settling} className="ds-smooth-height">{props.children}</CommonSmoothHeight>;
}
