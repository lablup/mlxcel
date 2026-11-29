// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { ErrorState, type ErrorTone } from '@lablup/ui-common/components/ErrorState';
import { Skeleton } from '@lablup/ui-common/Skeleton';
import { Banner } from '@lablup/ui-common/Banner';

type BannerTone = 'error' | 'warning' | 'info';
const errorTones: Record<BannerTone, ErrorTone> = { error: 'danger', warning: 'warning', info: 'accent' };

// Keeps the ErrorBanner name and props over the shared ErrorState, so the 23 call
// sites (and sibling issues that rely on the name) are unchanged. The action stays a
// ReactNode rendered here: ErrorState's primaryAction {label, onClick} cannot express
// an anchor or an icon-bearing Button.
export function ErrorBanner(props: { title: string; body: string; action?: React.ReactNode; tone?: BannerTone; testId?: string }): React.JSX.Element {
  const tone = props.tone ?? 'error';
  return <section className="ds-banner" data-tone={tone} role={tone === 'info' ? 'status' : 'alert'} data-testid={props.testId} ref={(element) => {
    // ErrorState always renders role="alert" aria-live="polite" and an h2 title. The
    // section stays the only live region with the product's status/alert split, and
    // the title stays out of the document outline like the previous <strong>.
    const state = element?.querySelector('.uic-error-state');
    state?.removeAttribute('role');
    state?.removeAttribute('aria-live');
    element?.querySelector('.uic-error-state__title')?.setAttribute('role', 'none');
  }}><ErrorState tone={errorTones[tone]} title={props.title} message={props.body} showIcon={false} />{props.action}</section>;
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
