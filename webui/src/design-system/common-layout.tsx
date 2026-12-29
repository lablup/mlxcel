// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { createPortal } from 'react-dom';
import { PageHeader as CommonPageHeader } from '@lablup/ui-common/components/PageHeader';
import { PageLayout as CommonPageLayout } from '@lablup/ui-common/components/PageLayout';
import { Button } from './common-adapters';
import { HeaderActions, PageHeaderSlotContext } from './shell-header';

// The shell's content column. PageLayout is a width container only: "wide" caps it
// at 1400px and centers it; the shell keeps .app-shell, .app-header and the grid.
export function PageLayout(props: { children: React.ReactNode; className?: string }): React.JSX.Element {
  return <CommonPageLayout variant="wide" className={`ds-page-layout ${props.className ?? ''}`.trim()}>{props.children}</CommonPageLayout>;
}

// A Retry button always carries a localized label: the package default is English.
type PageHeaderRetry = { onRetry?: undefined; retryLabel?: undefined } | { onRetry: () => void; retryLabel: string };

export type PageHeaderProps = {
  title: string;
  description?: string;
  titleTestId?: string;
  descriptionTestId?: string;
  className?: string;
  /** `content` (default): the title and actions head the content column. `shell`: they sit in the shell's header row, for a route that is a workspace (Chat). */
  placement?: 'content' | 'shell';
  /** Route actions beside the title; the ones that do not fit fold into one overflow menu. */
  actions?: React.ReactNode;
  /** The route's stale or action error, shown as an inline error banner at the top of the content column. */
  error?: string | null;
  errorDetail?: string | null;
  /** Test id for the error banner. */
  errorTestId?: string;
} & PageHeaderRetry;

// Shell contract: every route renders exactly one PageHeader as the first child of the shell's
// PageLayout. Its bar (the route's one h1 and its actions) heads the content column, apart from
// the shell's own actions, which float at the top right; a workspace route sends the bar to the
// shell's header row through PageHeaderSlotContext instead. The description and the error follow
// in the content column.
// The h1 is always the route's dialog focus fallback (tabIndex=-1 plus
// data-dialog-focus-fallback), so restoreModalFocus always finds one named landing target
// when a dialog closes after its opener is gone. ui-common PageHeader forwards only
// className and its h1 takes no other attributes, so the ref bridge applies the fallback and
// the product test id. There is no eyebrow slot and no dismiss control.
export function PageHeader(props: PageHeaderProps): React.JSX.Element {
  const slot = React.useContext(PageHeaderSlotContext);
  // A <section> without a name is no landmark, and it scopes ui-common's <header> back to a plain
  // header: inside the shell's banner it would otherwise be a second, nested banner.
  const bar = <section className="ds-page-header-bar" data-header-bar="" ref={(element) => {
    const heading = element?.querySelector<HTMLElement>('.uic-page-header__title');
    if (!heading) return;
    heading.tabIndex = -1;
    heading.setAttribute('data-dialog-focus-fallback', '');
    heading.title = props.title;
    if (props.titleTestId) heading.dataset.testid = props.titleTestId;
  }}><CommonPageHeader title={props.title} actions={props.actions ? <HeaderActions moreLabel={slot?.moreLabel ?? ''}>{props.actions}</HeaderActions> : undefined} /></section>;
  return <div className={`ds-page-header ${props.className ?? ''}`.trim()}>
    {slot === undefined || props.placement !== 'shell' ? bar : slot.element ? createPortal(bar, slot.element) : null}
    {props.description ? <p className="ds-page-description" data-testid={props.descriptionTestId}>{props.description}</p> : null}
    {props.error ? <div className="ds-page-error" role="alert" data-testid={props.errorTestId}>
      <div className="ds-page-error__body"><p className="ds-page-error__text">{props.error}</p>{props.errorDetail ? <p className="ds-page-error__detail">{props.errorDetail}</p> : null}</div>
      {props.onRetry ? <Button onClick={props.onRetry}>{props.retryLabel}</Button> : null}
    </div> : null}
  </div>;
}
