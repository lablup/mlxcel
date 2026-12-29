// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { Badge as CommonBadge, type BadgeVariant } from '@lablup/ui-common/Badge';
import { CountBadge as CommonCountBadge } from '@lablup/ui-common/components/CountBadge';
import { StatCard as CommonStatCard } from '@lablup/ui-common/components/StatCard';
import { formatExactTime, formatRelativeTime } from './format';
import type { Locale } from '../i18n/catalog';

// A measurement tile. Values arrive already formatted as strings:
// - formatCompactNumber is not adopted. It abbreviates to 1.2K/3.4M and otherwise
//   falls back to a locale-less toLocaleString(), while design-system/format.ts
//   threads the explicit ko-KR/en-US Locale through Intl.NumberFormat. format.ts
//   stays the single formatter.
// - animate stays off, and usePrefersReducedMotion is not adopted. The hook reads only
//   the OS prefers-reduced-motion query and cannot see the in-app Settings toggle
//   (data-reduce-motion), so the count-up would ignore it. CSS stays the only
//   reduced-motion mechanism: tokens.css and components.css also stop the shared
//   components' transitions and animations under data-reduce-motion.
// - loading renders the package's skeletons in place of the value and hint. Astryx skeletons
//   are always decorative (aria-hidden); the caller owns one localized status for the whole
//   waiting region (the LoadingStatus convention).
// - sparkline is the package's trailing slot on the value line.
// - unit is the small text after the figure ("tokens/s"); the figure itself is large and light.
export function StatCard(props: { label: string; value: string; unit?: string; hint?: React.ReactNode; className?: string; testId?: string; loading?: boolean; sparkline?: React.ReactNode }): React.JSX.Element {
  return <CommonStatCard label={props.label} value={props.value} valueSuffix={props.unit} ariaLabel={props.unit ? `${props.label}: ${props.value} ${props.unit}` : undefined} hint={props.hint} loading={props.loading} sparkline={props.sparkline} className={`ds-stat-card ${props.className ?? ''}`.trim()} testId={props.testId} />;
}

// Secondary metadata badge. Lifecycle state keeps using StatusBadge (StatusDot).
// `warning` flags a fact that blocks an action (an unsupported checkpoint, an unavailable task).
const badgeVariants: Record<'neutral' | 'accent' | 'warning', BadgeVariant> = { neutral: 'neutral', accent: 'info', warning: 'warning' };
export function Badge(props: { children: React.ReactNode; tone?: keyof typeof badgeVariants }): React.JSX.Element {
  const tone = props.tone ?? 'neutral';
  return <CommonBadge variant={badgeVariants[tone]} className={`ds-badge ds-badge--${tone}`} label={props.children} />;
}

// A count is a count badge, and badges are for counts only. Around a child it is ui-common's
// CountBadge, an overlay at the child's corner; on its own it is the same pill inline, beside the
// label it counts. `label` is the accessible name ("12 conversations"): a bare number rarely says
// what it counts. A zero count renders nothing unless `showZero`.
export function CountBadge(props: { count: number; label: string; max?: number; showZero?: boolean; children?: React.ReactNode; testId?: string }): React.JSX.Element | null {
  const max = props.max ?? 99;
  if (props.children !== undefined) return <CommonCountBadge count={props.count} max={max} isZeroShown={props.showZero} size="sm" label={props.label} className="ds-count-badge ds-count-badge--overlay">{props.children}</CommonCountBadge>;
  if (props.count === 0 && !props.showZero) return null;
  return <span className="ds-count-badge" role="img" aria-label={props.label} data-testid={props.testId}>{props.count > max ? `${max}+` : String(props.count)}</span>;
}

// One line of counts under a list page's title: "12 models · 2 running · 1 failed". A screen
// shows either this line or one row of stat cards, never both.
export function StatSummary(props: { label: string; items: ReadonlyArray<{ value: string; label: string }>; testId?: string }): React.JSX.Element {
  return <p className="ds-stat-summary" aria-label={props.label} data-testid={props.testId}>{props.items.map((item, index) => <span className="ds-stat-summary__item" key={index}><strong>{item.value}</strong> {item.label}</span>)}</p>;
}

// One row of stat cards (a dashboard's figures), as a named group; the tiles wrap to more rows on a narrow column.
export function StatCardRow(props: { label: string; children: React.ReactNode; testId?: string }): React.JSX.Element {
  return <div className="ds-stat-card-row" role="group" aria-label={props.label} data-testid={props.testId}>{props.children}</div>;
}

// A point in time. `relative` is the list form ("5 minutes ago"), with the exact time as its
// title; `exact` is the full date and time. `now` comes from the caller (a snapshot's own
// clock), so a list of timestamps renders against one instant and nothing here starts a timer.
export function Timestamp(props: { value: number | string | Date; locale: Locale; form?: 'relative' | 'exact'; now?: number; testId?: string }): React.JSX.Element {
  const date = props.value instanceof Date ? props.value : new Date(props.value);
  const exact = formatExactTime(date, props.locale);
  const iso = Number.isFinite(date.getTime()) ? date.toISOString() : undefined;
  if (props.form === 'exact') return <time className="ds-timestamp" dateTime={iso} data-testid={props.testId}>{exact}</time>;
  return <time className="ds-timestamp" dateTime={iso} title={exact} data-testid={props.testId}>{formatRelativeTime(date, props.now ?? Date.now(), props.locale)}</time>;
}
