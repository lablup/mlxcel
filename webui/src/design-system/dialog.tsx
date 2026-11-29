// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The one modal-dialog primitive: a sized dialog with an optional pill-tab strip between its
// title and its scrolling body, and body and footer slots that own their padding and scroll. It
// replaces the side Drawer and the inspector column (docs/webui/design-system.md#dialogs).
// Part of the first bundle (the command palette and keyboard help use it): no package import
// beyond the seam modules it already shares with them.
import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Button, IconButton } from './common-adapters';
import { useModalDialogLayer } from './common-overlays';
import { useLibraryString } from './common-i18n';

/** small 28 rem, medium 40 rem, large 60 rem, fullscreen the viewport less a 1 rem margin. */
export type DialogSize = 'small' | 'medium' | 'large' | 'fullscreen';

/**
 * A tab strip for the dialog, from `useTabStrip` in common-tabs.tsx: the strip sits between the
 * title and the body, and the body becomes the active tab's panel. Plain data, so this module
 * does not pull the tab list into the first bundle.
 */
export interface DialogTabs {
  readonly strip: React.ReactNode;
  readonly panelProps: { readonly role: 'tabpanel'; readonly id: string; readonly 'aria-labelledby': string };
}

export type DialogProps = {
  open: boolean;
  title: string;
  /** The body slot: it owns its padding and is the only part that scrolls. */
  children: React.ReactNode;
  onClose: () => void;
  size?: DialogSize;
  tabs?: DialogTabs;
  /** The footer slot, for the dialog's actions: it owns its padding and stays in place while the body scrolls. */
  footer?: React.ReactNode;
  labelledBy?: string;
  testId?: string;
  closeLabel?: string;
};

// The native showModal() top layer, the Tab focus trap, and focus restoration through
// restoreModalFocus, including the fallback to a named page heading. Staying on the native
// element instead of ui-common Modal is a recorded decision: docs/webui/ui-common.md#dialog-decision.
export function Dialog(props: DialogProps): React.JSX.Element {
  const ref = useRef<HTMLDialogElement>(null);
  // A caller without a product close label gets Astryx's, in the catalog locale.
  const libraryClose = useLibraryString('@astryx.dialog.close');
  const previousFocus = useRef<HTMLElement | null>(null);
  const generatedTitleId = useId();
  const titleId = props.labelledBy ?? generatedTitleId;
  const closingFromProp = useRef(false);
  const onCloseRef = useRef(props.onClose);
  onCloseRef.current = props.onClose;
  const body = useRef<HTMLDivElement>(null);
  const tabbed = props.tabs !== undefined;

  // A body that scrolls is a keyboard stop of its own, so it can be scrolled when nothing inside
  // it takes focus (axe scrollable-region-focusable); without tabs it is then a region named by
  // the title. A body that fits gets neither. It keeps its stop while it has focus, since
  // removing it would drop focus to <body>.
  useEffect(() => {
    const element = body.current;
    if (!element || !props.open) return;
    const apply = (): void => {
      if (element.scrollHeight > element.clientHeight + 1) {
        element.tabIndex = 0;
        if (!tabbed) { element.setAttribute('role', 'region'); element.setAttribute('aria-labelledby', titleId); }
      } else if (document.activeElement !== element) {
        element.removeAttribute('tabindex');
        if (!tabbed) { element.removeAttribute('role'); element.removeAttribute('aria-labelledby'); }
      }
    };
    apply();
    const mutations = new MutationObserver(apply);
    mutations.observe(element, { childList: true, subtree: true, characterData: true });
    const resizes = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(apply);
    resizes?.observe(element);
    return () => { mutations.disconnect(); resizes?.disconnect(); };
  }, [props.open, tabbed, titleId]);

  // Escape closes the dialog through Astryx's layer stack, like a user-initiated close.
  const dismiss = useCallback(() => ref.current?.close(), []);
  useModalDialogLayer(props.open, ref, dismiss);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (props.open && !dialog.open) {
      previousFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      dialog.showModal();
      const focusTarget = dialog.querySelector<HTMLElement>('[data-autofocus], button, input, select, textarea, a[href], [tabindex]:not([tabindex="-1"])');
      focusTarget?.focus();
    }
    if (!props.open && dialog.open) {
      closingFromProp.current = true;
      dialog.close();
    }
  }, [props.open]);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    const restoreFocus = (): void => {
      const target = previousFocus.current;
      restoreModalFocus(dialog, target);
      previousFocus.current = null;
    };
    const handleClose = (): void => {
      const closedByProp = closingFromProp.current;
      if (closedByProp) closingFromProp.current = false;
      else onCloseRef.current();
      window.setTimeout(restoreFocus, 0);
    };
    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key !== 'Tab') return;
      const focusable = Array.from(dialog.querySelectorAll<HTMLElement>('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])')).filter((item) => item.offsetParent !== null || item === document.activeElement);
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    dialog.addEventListener('close', handleClose);
    dialog.addEventListener('keydown', handleKeyDown);
    return () => {
      dialog.removeEventListener('close', handleClose);
      dialog.removeEventListener('keydown', handleKeyDown);
      // Feature confirmations may unmount without a native close event.
      const target = previousFocus.current;
      window.setTimeout(() => restoreModalFocus(dialog, target), 0);
    };
  }, []);

  return (
    <dialog className="ds-dialog" data-size={props.size ?? 'medium'} ref={ref} aria-labelledby={titleId} data-testid={props.testId}>
      <header className="ds-dialog__header">
        <h2 id={titleId}>{props.title}</h2>
        <IconButton label={props.closeLabel ?? libraryClose} icon="close" onClick={() => { const target = previousFocus.current; closingFromProp.current = true; onCloseRef.current(); ref.current?.close(); window.setTimeout(() => { const dialog = ref.current; if (dialog) restoreModalFocus(dialog, target); }, 0); }} data-testid="dialog-close" />
      </header>
      {props.tabs ? <div className="ds-dialog__tabs">{props.tabs.strip}</div> : null}
      <div className="ds-dialog__body" ref={body} {...props.tabs?.panelProps}>{props.children}</div>
      {props.footer ? <footer className="ds-dialog__footer">{props.footer}</footer> : null}
    </dialog>
  );
}

// Do not steal focus from a newly opened modal or an intentionally focused control.
function restoreModalFocus(dialog: HTMLDialogElement, target: HTMLElement | null): void {
  if (dialog.isConnected && dialog.open) return;
  const active = document.activeElement;
  if (active && active !== document.body && active !== document.documentElement && !dialog.contains(active)) return;
  // Another dialog took over; an open Drawer (also a native <dialog>) is where focus may return.
  if (document.querySelector('dialog[open]:not(.astryx-drawer)')) return;
  const usable = (element: HTMLElement | null): element is HTMLElement => !!element?.isConnected && element !== document.body && !element.matches(':disabled, [aria-disabled="true"]') && !element.closest('[inert], [hidden]');
  if (usable(target)) { target.focus(); return; }
  // A dialog opened from an open Drawer whose opener went away (a confirmed Stop disables it):
  // focus stays in the Drawer, at its close button, rather than on the inert page behind it.
  const host = Array.from(document.querySelectorAll<HTMLElement>('dialog[open][aria-modal="true"]')).filter((element) => element !== dialog).at(-1);
  if (host) {
    const inHost = host.querySelector<HTMLElement>('[data-autofocus]') ?? host.querySelector<HTMLElement>('button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled)');
    if (usable(inHost)) inHost.focus();
    return;
  }
  const fallback = document.querySelector<HTMLElement>('[data-dialog-focus-fallback]') ?? document.querySelector<HTMLElement>('main button:not(:disabled)');
  if (usable(fallback)) fallback.focus();
}

export type ConfirmDialogProps = { open: boolean; title: string; body: string; confirmLabel: string; cancelLabel: string; closeLabel?: string; tone?: 'danger'; busy?: boolean; testId: string; onConfirm: () => void; onClose: () => void };

/** Localized confirmation built from Dialog: Escape, the close button and Cancel all call onClose; busy disables confirm instead of closing. */
export function ConfirmDialog(props: ConfirmDialogProps): React.JSX.Element {
  return (
    <Dialog open={props.open} title={props.title} size="small" onClose={props.onClose} testId={props.testId} closeLabel={props.closeLabel} footer={<>
      <Button data-testid={`${props.testId}-cancel`} onClick={props.onClose}>{props.cancelLabel}</Button>
      <Button tone={props.tone ?? 'primary'} busy={props.busy} disabled={props.busy} data-testid={`${props.testId}-confirm`} onClick={props.onConfirm}>{props.confirmLabel}</Button>
    </>}>
      <p>{props.body}</p>
    </Dialog>
  );
}

/** What a destructive action asks before it runs. The copy names the object, its source and the consequence (docs/webui/ux-contract.md). */
export type ConfirmRequest = Pick<ConfirmDialogProps, 'title' | 'body' | 'confirmLabel' | 'cancelLabel' | 'closeLabel' | 'testId'> & { tone?: 'danger' | 'primary' };

/**
 * The one shared confirmation for destructive actions. `ask` opens the dialog and resolves true
 * when the user confirms, false on Cancel, Escape or the close button; render `dialog` once in
 * the component. A second `ask` while one is open resolves the first as false.
 */
export function useConfirm(): { readonly ask: (request: ConfirmRequest) => Promise<boolean>; readonly dialog: React.JSX.Element | null } {
  const [request, setRequest] = useState<ConfirmRequest | null>(null);
  const [open, setOpen] = useState(false);
  const settle = useRef<((answer: boolean) => void) | null>(null);
  const answer = useCallback((value: boolean) => {
    settle.current?.(value);
    settle.current = null;
    setOpen(false);
  }, []);
  const ask = useCallback((next: ConfirmRequest) => new Promise<boolean>((resolve) => {
    settle.current?.(false);
    settle.current = resolve;
    setRequest(next);
    setOpen(true);
  }), []);
  // An unmounting owner leaves no promise pending.
  useEffect(() => () => { settle.current?.(false); settle.current = null; }, []);
  const dialog = request === null ? null : <ConfirmDialog open={open} title={request.title} body={request.body} confirmLabel={request.confirmLabel} cancelLabel={request.cancelLabel} closeLabel={request.closeLabel} tone={request.tone === 'primary' ? undefined : 'danger'} testId={request.testId} onConfirm={() => answer(true)} onClose={() => answer(false)} />;
  return { ask, dialog };
}
