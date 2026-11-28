// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The page slot of the shell header. The shell owns the 52 px bar; a route's PageHeader
// (common-layout.tsx) sends its title and actions there through this context, so a route still
// renders exactly one PageHeader and never knows where the bar is. This module imports no
// package: it is part of the first bundle.
import React, { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { IconButton } from './common-adapters';

export interface PageHeaderSlot {
  /** The header element that receives the route's title and actions; null until the shell has mounted it. */
  readonly element: HTMLElement | null;
  /** The localized name of the one overflow menu ("More actions"). */
  readonly moreLabel: string;
}

/**
 * `undefined` outside a shell (a screen rendered on its own, as unit tests do): the PageHeader
 * then renders its bar inline. Inside a shell it is always an object, so the choice between the
 * portal and the inline form never changes while a route is mounted.
 */
export const PageHeaderSlotContext = React.createContext<PageHeaderSlot | undefined>(undefined);

// An action in the menu may open a dialog or a drawer. The menu stays open under it (the page is
// inert meanwhile), so the surface returns focus to its opener when it closes, not to nothing.
const inModal = (element: Element): boolean => element.closest('dialog, [role="dialog"]') !== null;

/**
 * A route's actions in the header. They stay in one element whether they fit or not, so a
 * control inside (a Select's value, a busy button) keeps its state when the bar narrows. When
 * the bar's content is wider than the bar, that element becomes the panel of one overflow menu
 * behind a horizontal ellipsis; it returns to the bar once the bar is as wide as the content was.
 */
export function HeaderActions(props: { moreLabel: string; children: React.ReactNode }): React.JSX.Element {
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const needed = useRef(0);
  const panelId = useId();
  const [folded, setFolded] = useState(false);
  const [open, setOpen] = useState(false);

  useLayoutEffect(() => {
    const element = root.current;
    const bar = element?.closest<HTMLElement>('[data-header-bar]');
    if (!element || !bar || typeof ResizeObserver === 'undefined') return;
    const measure = (): void => {
      if (!folded) {
        if (bar.scrollWidth > bar.clientWidth + 1) {
          needed.current = bar.scrollWidth;
          setFolded(true);
        }
      } else if (bar.clientWidth >= needed.current) {
        setFolded(false);
        setOpen(false);
      }
    };
    const observer = new ResizeObserver(measure);
    observer.observe(bar);
    observer.observe(element);
    measure();
    return () => observer.disconnect();
  }, [folded]);

  const close = useCallback((restore: boolean) => {
    setOpen(false);
    if (restore) trigger.current?.focus();
  }, []);
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent): void => {
      if (event.target instanceof Element && !root.current?.contains(event.target) && !inModal(event.target)) close(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open, close]);

  return (
    <div
      className="ds-header-actions"
      data-folded={folded}
      ref={root}
      onKeyDown={(event) => {
        // A layer opened from inside the panel (a Select list, a tooltip) answers its own Escape first.
        if (event.key !== 'Escape' || !open || event.defaultPrevented || event.nativeEvent.isComposing) return;
        event.stopPropagation();
        close(true);
      }}
      onBlur={(event) => {
        if (open && event.relatedTarget instanceof Element && !event.currentTarget.contains(event.relatedTarget) && !inModal(event.relatedTarget)) close(false);
      }}
    >
      {folded ? <IconButton ref={trigger} label={props.moreLabel} icon="more" aria-expanded={open} aria-haspopup aria-controls={panelId} onClick={() => setOpen((value) => !value)} data-testid="header-more" /> : null}
      <div id={panelId} className="ds-header-actions__items" role={folded ? 'group' : undefined} aria-label={folded ? props.moreLabel : undefined} hidden={folded && !open}>{props.children}</div>
    </div>
  );
}
