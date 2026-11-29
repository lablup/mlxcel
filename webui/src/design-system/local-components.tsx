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

export function Field(props: { label: string; value: string; onChange?: (value: string) => void; placeholder?: string; disabled?: boolean; busy?: boolean; error?: string; hint?: string; testId?: string }): React.JSX.Element {
  const id = useId();
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  return (
    <label className="ds-field" htmlFor={id} data-disabled={props.disabled || props.busy || undefined}>
      <span id={labelId}>{props.label}</span>
      <input id={id} aria-labelledby={labelId} value={props.value} placeholder={props.placeholder} disabled={props.disabled || props.busy} aria-busy={props.busy || undefined} aria-invalid={props.error ? 'true' : undefined} aria-describedby={describedBy} data-testid={props.testId} onChange={(event) => props.onChange?.(event.currentTarget.value)} />
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </label>
  );
}

export function Inspector(props: { title: string; children: React.ReactNode }): React.JSX.Element {
  return (
    <aside className="ds-inspector" aria-label={props.title}>
      <h2>{props.title}</h2>
      {props.children}
    </aside>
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

export function LoginView(props: { title: string; body: string; tokenLabel: string; tokenHelp: string; submitLabel: string; logoutLabel?: string; error?: string; busy?: boolean; onSubmit: (token: string) => void; onLogout?: () => void; testId?: string }): React.JSX.Element {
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
      <h2>{props.title}</h2>
      <p>{props.body}</p>
      <label className="ds-field">
        <span>{props.tokenLabel}</span>
        <input type="password" autoComplete="off" spellCheck={false} autoCapitalize="none" autoCorrect="off" value={token} disabled={props.busy} aria-invalid={props.error ? 'true' : undefined} aria-describedby={helpId} onChange={(event) => setToken(event.currentTarget.value)} />
        <small id={helpId} data-tone={props.error ? 'error' : 'hint'}>{props.error ?? props.tokenHelp}</small>
      </label>
      <div className="dialog-actions"><Button tone="primary" type="submit" busy={props.busy} disabled={token.trim().length === 0}>{props.submitLabel}</Button>{props.onLogout && props.logoutLabel ? <Button type="button" onClick={handleLogout}>{props.logoutLabel}</Button> : null}</div>
    </form>
  );
}

export function SchemaMismatchView(props: { title: string; body: string; actionLabel: string; onRecover: () => void }): React.JSX.Element {
  return <ErrorBanner tone="error" title={props.title} body={props.body} action={<Button onClick={props.onRecover}><Icon name="schema" />{props.actionLabel}</Button>} />;
}

/** A labelled on/off checkbox. The label text alone is its accessible name; the hint and error describe it. */
export function Toggle(props: { label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean; hint?: string; error?: string; testId?: string }): React.JSX.Element {
  const id = useId();
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  return (
    <label className="toggle" data-disabled={props.disabled || undefined}>
      {/* Named by the span, as Field is: the hint and error sit inside the label but must not join the name. */}
      <input type="checkbox" checked={props.checked} disabled={props.disabled} aria-labelledby={labelId} aria-invalid={props.error ? 'true' : undefined} aria-describedby={describedBy} data-testid={props.testId} onChange={(event) => props.onChange(event.currentTarget.checked)} />
      <span id={labelId}>{props.label}</span>
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </label>
  );
}
