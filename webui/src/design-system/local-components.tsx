// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The product's own controls with no ui-common counterpart (fields, the session-key form; the
// native Dialog lives in dialog.tsx and is re-exported here). Feature pages reach them through primitives.tsx; the first-paint modules
// (app, shell, connection surfaces, command palette) import this module directly.
import React, { useId } from 'react';
import { Icon } from './icons';
import { Button } from './common-adapters';
import { ErrorBanner } from './common-feedback';

export { ConfirmDialog, Dialog, useConfirm } from './dialog';
export type { ConfirmDialogProps, ConfirmRequest, DialogProps, DialogSize, DialogTabs } from './dialog';

export function Field(props: { label: string; /** The accessible name where the visible label is short for the group it stands in; it contains that label. */ name?: string; value: string; onChange?: (value: string) => void; placeholder?: string; disabled?: boolean; busy?: boolean; error?: string; hint?: string; testId?: string }): React.JSX.Element {
  const id = useId();
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  return (
    <label className="ds-field" htmlFor={id} data-disabled={props.disabled || props.busy || undefined}>
      <span id={labelId}>{props.label}</span>
      <input id={id} aria-labelledby={props.name === undefined ? labelId : undefined} aria-label={props.name} value={props.value} placeholder={props.placeholder} disabled={props.disabled || props.busy} aria-busy={props.busy || undefined} aria-invalid={props.error ? 'true' : undefined} aria-describedby={describedBy} data-testid={props.testId} onChange={(event) => props.onChange?.(event.currentTarget.value)} />
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </label>
  );
}

export function StaticTable(props: { caption: string; children: React.ReactNode }): React.JSX.Element {
  return <table className="ds-table"><caption>{props.caption}</caption>{props.children}</table>;
}

export function DenseList(props: { label: string; children: React.ReactNode }): React.JSX.Element {
  return <ul className="ds-list" aria-label={props.label}>{props.children}</ul>;
}

export function AuthGate(props: { title: string; body: string; actionLabel: string }): React.JSX.Element {
  return <ErrorBanner tone="warning" title={props.title} body={props.body} action={<Button><Icon name="key" />{props.actionLabel}</Button>} />;
}

/** The sign-in form: the route's one h1 (and its dialog focus fallback), one field with the fact about the key beside it, one action. Clear key appears while an attempt runs or after one failed. */
export function LoginView(props: { title: string; titleTestId?: string; /** A sample beside another heading (the gallery): an h2 that is no focus fallback. */ sample?: boolean; tokenLabel: string; tokenHelp: string; submitLabel: string; logoutLabel?: string; /** Why sign-in is on screen when the person did not ask for it. */ notice?: string; error?: string; busy?: boolean; onSubmit: (token: string) => void; onLogout?: () => void; testId?: string }): React.JSX.Element {
  const [token, setToken] = React.useState('');
  const helpId = React.useId();
  React.useEffect(() => () => setToken(''), []);
  const handleSubmit = (event: React.FormEvent): void => {
    event.preventDefault();
    if (props.busy || token.trim().length === 0) return;
    const submitted = token;
    setToken('');
    props.onSubmit(submitted);
  };
  const handleLogout = (): void => {
    setToken('');
    props.onLogout?.();
  };
  return (
    <form className="ds-login" data-testid={props.testId} autoComplete="off" onSubmit={handleSubmit}>
      {props.sample ? <h2 className="ds-login__title">{props.title}</h2> : <h1 className="ds-login__title" tabIndex={-1} data-dialog-focus-fallback="" data-testid={props.titleTestId}>{props.title}</h1>}
      {props.notice ? <p className="ds-login__notice" role="alert" data-testid="login-notice">{props.notice}</p> : null}
      <label className="ds-field">
        <span>{props.tokenLabel}</span>
        <input type="password" autoComplete="off" spellCheck={false} autoCapitalize="none" autoCorrect="off" value={token} disabled={props.busy} aria-invalid={props.error ? 'true' : undefined} aria-describedby={helpId} onChange={(event) => setToken(event.currentTarget.value)} />
        <small id={helpId} data-tone={props.error ? 'error' : 'hint'}>{props.error ?? props.tokenHelp}</small>
      </label>
      <div className="dialog-actions"><Button tone="primary" type="submit" busy={props.busy} disabled={token.trim().length === 0}>{props.submitLabel}</Button>{props.onLogout && props.logoutLabel && (props.busy || props.error) ? <Button type="button" onClick={handleLogout}>{props.logoutLabel}</Button> : null}</div>
    </form>
  );
}

export function SchemaMismatchView(props: { title: string; body: string; actionLabel: string; onRecover: () => void }): React.JSX.Element {
  return <ErrorBanner tone="error" title={props.title} body={props.body} action={<Button onClick={props.onRecover}><Icon name="schema" />{props.actionLabel}</Button>} />;
}

/** A labelled on/off checkbox. The label text alone is its accessible name; the hint and error describe it. */
export function Toggle(props: { label: string; checked: boolean; onChange: (checked: boolean) => void; ref?: React.Ref<HTMLInputElement>; disabled?: boolean; hint?: string; error?: string; testId?: string }): React.JSX.Element {
  const id = useId();
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  return (
    <label className="toggle" data-disabled={props.disabled || undefined}>
      {/* Named by the span, as Field is: the hint and error sit inside the label but must not join the name. */}
      <input type="checkbox" role="switch" checked={props.checked} disabled={props.disabled} aria-labelledby={labelId} aria-invalid={props.error ? 'true' : undefined} aria-describedby={describedBy} data-testid={props.testId} onChange={(event) => props.onChange(event.currentTarget.checked)} ref={props.ref} />
      <span id={labelId}>{props.label}</span>
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </label>
  );
}
