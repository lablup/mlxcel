// Copyright 2025-2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The product's own compositions of the shared controls (the session-key form and the connection
// views; the native Dialog lives in dialog.tsx and is re-exported here). Feature pages reach them through primitives.tsx; the first-paint modules
// (app, shell, connection surfaces, command palette) import this module directly.
import React from 'react';
import { Icon } from './icons';
import { Button } from './common-adapters';
import { ErrorBanner } from './common-feedback';
import { SecretField } from './common-input';

export { ConfirmDialog, Dialog, useConfirm } from './dialog';
export type { ConfirmDialogProps, ConfirmRequest, DialogProps, DialogSize, DialogTabs } from './dialog';

export function AuthGate(props: { title: string; body: string; actionLabel: string }): React.JSX.Element {
  return <ErrorBanner tone="warning" title={props.title} body={props.body} action={<Button><Icon name="key" />{props.actionLabel}</Button>} />;
}

/** The sign-in form: the route's one h1 (and its dialog focus fallback), one field with the fact about the key beside it, one action. Clear key appears while an attempt runs or after one failed. */
export function LoginView(props: { title: string; titleTestId?: string; /** A sample beside another heading (the gallery): an h2 that is no focus fallback. */ sample?: boolean; tokenLabel: string; tokenHelp: string; showTokenLabel: string; hideTokenLabel: string; submitLabel: string; logoutLabel?: string; /** Why sign-in is on screen when the person did not ask for it. */ notice?: string; error?: string; busy?: boolean; onSubmit: (token: string) => void; onLogout?: () => void; testId?: string }): React.JSX.Element {
  const [token, setToken] = React.useState('');
  // Counts the presses of Clear key: each starts a new field, which is masked again.
  const [cleared, setCleared] = React.useState(0);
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
    setCleared((count) => count + 1);
    props.onLogout?.();
  };
  return (
    <form className="ds-login" data-testid={props.testId} autoComplete="off" onSubmit={handleSubmit}>
      {props.sample ? <h2 className="ds-login__title">{props.title}</h2> : <h1 className="ds-login__title" tabIndex={-1} data-dialog-focus-fallback="" data-testid={props.titleTestId}>{props.title}</h1>}
      {props.notice ? <p className="ds-login__notice" role="alert" data-testid="login-notice">{props.notice}</p> : null}
      <SecretField key={cleared} label={props.tokenLabel} value={token} onChange={setToken} disabled={props.busy} hint={props.error ? undefined : props.tokenHelp} error={props.error} showLabel={props.showTokenLabel} hideLabel={props.hideTokenLabel} />
      <div className="dialog-actions"><Button tone="primary" type="submit" busy={props.busy} disabled={token.trim().length === 0}>{props.submitLabel}</Button>{props.onLogout && props.logoutLabel && (props.busy || props.error) ? <Button type="button" onClick={handleLogout}>{props.logoutLabel}</Button> : null}</div>
    </form>
  );
}

export function SchemaMismatchView(props: { title: string; body: string; actionLabel: string; onRecover: () => void }): React.JSX.Element {
  return <ErrorBanner tone="error" title={props.title} body={props.body} action={<Button onClick={props.onRecover}><Icon name="schema" />{props.actionLabel}</Button>} />;
}
