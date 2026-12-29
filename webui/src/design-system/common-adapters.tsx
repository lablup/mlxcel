// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React from 'react';
import { Button as CommonButton, type ButtonVariant } from '@lablup/ui-common/Button';
import { StatusDot, type StatusDotVariant } from '@lablup/ui-common/StatusDot';
import { ProgressBar as CommonProgressBar } from '@lablup/ui-common/ProgressBar';
import { EmptyState as CommonEmptyState } from '@lablup/ui-common/EmptyState';
import { Icon, type IconName } from './icons';

export type ButtonTone = 'primary' | 'secondary' | 'danger' | 'ghost';
/** A button's answer to the action it started: a spinner while pending, then a check or a cross. */
export type ButtonFeedback = 'idle' | 'pending' | 'success' | 'error';
export type LifecycleState = 'unloaded' | 'loading' | 'ready' | 'draining' | 'unloading' | 'failed';

// The product button surface: the props the feature call sites use, not Astryx's whole prop
// bag. Arbitrary native props (onFocus, name, form) are deliberately not advertised; extend
// this type explicitly when a real consumer needs one.
export type ButtonProps = {
  children?: React.ReactNode;
  tone?: ButtonTone;
  busy?: boolean;
  /** From `useButtonFeedback`: `pending` is the busy spinner, `success` a check, `error` a cross, in the icon slot. */
  feedback?: ButtonFeedback;
  /** Announced once when `feedback` settles ("Done", "Failed"); the glyph itself is decorative. */
  feedbackLabel?: string;
  /** A leading glyph from the product's one icon family. */
  icon?: IconName;
  disabled?: boolean;
  type?: 'button' | 'submit' | 'reset';
  onClick?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onDoubleClick?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onMouseDown?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onMouseEnter?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onKeyDown?: (event: React.KeyboardEvent<HTMLButtonElement>) => void;
  title?: string;
  id?: string;
  role?: React.AriaRole;
  tabIndex?: number;
  className?: string;
  ref?: React.Ref<HTMLButtonElement>;
  'aria-label'?: string;
  'aria-pressed'?: boolean;
  'aria-expanded'?: boolean;
  'aria-haspopup'?: boolean | 'menu' | 'listbox' | 'tree' | 'grid' | 'dialog';
  'aria-controls'?: string;
  'aria-describedby'?: string;
  'aria-busy'?: boolean;
  'data-testid'?: string;
  /** Other data attributes (`data-autofocus` for a dialog's initial focus). */
  [data: `data-${string}`]: string | undefined;
};

const buttonVariants: Record<ButtonTone, ButtonVariant> = { primary: 'primary', secondary: 'secondary', danger: 'destructive', ghost: 'ghost' };

/**
 * The visible text of a button's children, which Astryx needs as its required `label` (it
 * becomes the accessible name when the children are not that plain string). Separate pieces
 * (a name beside a status) are joined with a space, as a reader would hear them.
 */
function textOf(node: React.ReactNode): string {
  if (node === null || node === undefined || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(textOf).filter((part) => part.trim() !== '').join(' ').replace(/\s+/g, ' ').trim();
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) return textOf(node.props.children);
  return '';
}

// Astryx's BaseProps leave out `title`; the product keeps the native tooltip and test ids.
type NativeExtras = { title?: string; role?: React.AriaRole };

const feedbackIcons: Partial<Record<ButtonFeedback, IconName>> = { success: 'check', error: 'close' };

export function Button({ tone = 'secondary', busy = false, feedback = 'idle', feedbackLabel, icon, disabled = false, className = '', children, 'aria-label': ariaLabel, title, role, ref, ...supported }: ButtonProps): React.JSX.Element {
  const label = ariaLabel ?? textOf(children);
  const extras: NativeExtras = { title, role };
  const glyph = feedbackIcons[feedback] ?? icon;
  const settled = feedback === 'success' || feedback === 'error';
  const button = <CommonButton {...supported} {...extras} ref={ref} label={label} variant={buttonVariants[tone]} icon={glyph ? <Icon name={glyph} /> : undefined} isLoading={busy || feedback === 'pending'} isDisabled={disabled} data-feedback={feedback === 'idle' ? undefined : feedback} className={`ds-button ds-button-${tone} ${className}`.trim()}>{children}</CommonButton>;
  // The live region exists only for a button that reports feedback, so every other button stays one element.
  return feedbackLabel === undefined ? button : <>{button}<span className="sr-only" role="status">{settled ? feedbackLabel : ''}</span></>;
}

/**
 * Runs an action and reports it on the button that started it: `pending` while the returned
 * promise is open, then `success` or `error` for `settleMs`, then `idle` again. A second
 * activation while pending is dropped. A rejection is reported and swallowed here; the caller
 * shows the reason in its own error surface.
 */
export function useButtonFeedback(action: () => unknown, settleMs = 1600): { readonly feedback: ButtonFeedback; readonly run: () => void } {
  const [feedback, setFeedback] = React.useState<ButtonFeedback>('idle');
  const actionRef = React.useRef(action);
  React.useEffect(() => { actionRef.current = action; });
  const timer = React.useRef<number | null>(null);
  const alive = React.useRef(true);
  const pending = React.useRef(false);
  React.useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; if (timer.current !== null) window.clearTimeout(timer.current); };
  }, []);
  const run = React.useCallback(() => {
    if (pending.current) return;
    pending.current = true;
    if (timer.current !== null) window.clearTimeout(timer.current);
    setFeedback('pending');
    const settle = (next: ButtonFeedback): void => {
      pending.current = false;
      if (!alive.current) return;
      setFeedback(next);
      timer.current = window.setTimeout(() => { if (alive.current) setFeedback('idle'); }, settleMs);
    };
    Promise.resolve().then(() => actionRef.current()).then(() => settle('success'), () => settle('error'));
  }, [settleMs]);
  return { feedback, run };
}

export type IconButtonProps = Omit<ButtonProps, 'children' | 'tone' | 'aria-label'> & { label: string; icon: IconName; tone?: 'secondary' | 'danger' | 'primary' };

// `danger` keeps the outlined control and draws the glyph in the error color, so a destructive
// action in a dense row reads as one without a filled red button on every line. `primary` is the
// accent-filled round button, for a view whose one main action needs no label (Send).
export function IconButton({ label, icon, tone = 'secondary', busy = false, disabled = false, className = '', title, role, ref, ...supported }: IconButtonProps): React.JSX.Element {
  const extras: NativeExtras = { title: title ?? label, role };
  return <CommonButton {...supported} {...extras} ref={ref} isIconOnly icon={<Icon name={icon} />} label={label} variant="secondary" isLoading={busy} isDisabled={disabled} className={`ds-icon-button ${tone === 'secondary' ? '' : `ds-icon-button-${tone} `}${className}`.trim()} />;
}

const lifecycleVariants: Record<LifecycleState, StatusDotVariant> = {
  unloaded: 'neutral', loading: 'accent', ready: 'success', draining: 'warning', unloading: 'warning', failed: 'error',
};
// StatusDot renders only the dot; the domain label stays visible beside it and is the name.
// `inline` drops the pill (border, fill, padding) for a dot and label set in running text.
export function StatusBadge(props: { state: LifecycleState; children: string; label?: string; appearance?: 'pill' | 'inline' }): React.JSX.Element {
  return <span className={props.appearance === 'inline' ? 'ds-status-wrap ds-status-wrap--inline' : 'ds-status-wrap'} data-state={props.state} aria-label={props.label}>
    <span className="ds-status"><StatusDot variant={lifecycleVariants[props.state]} label={props.children} aria-hidden="true" className="ds-status__dot" /><span className="ds-status__label">{props.children}</span></span>
  </span>;
}

export function ProgressBar(props: { label: string; value?: number; detail?: string }): React.JSX.Element {
  const value = props.value === undefined || !Number.isFinite(props.value) ? undefined : Math.max(0, Math.min(100, props.value));
  return <div className="ds-progress"><CommonProgressBar value={value} isIndeterminate={value === undefined} label={props.label} isLabelHidden className="ds-progress__bar" />{props.detail ? <small>{props.detail}</small> : null}</div>;
}

// One 64 px icon at rest, a title, one line of text and the view's primary action (while a list
// is empty the empty state owns that action). The product outline puts the title at level two.
export function EmptyState(props: { title: string; body: string; action?: React.ReactNode; icon?: IconName; testId?: string }): React.JSX.Element {
  return <section className="ds-empty" data-testid={props.testId}><CommonEmptyState title={props.title} description={props.body} icon={<Icon name={props.icon ?? 'models'} className="ds-empty__icon" />} headingLevel={2} actions={props.action} /></section>;
}
