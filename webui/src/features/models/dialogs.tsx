// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useState } from 'react';
import type { CatalogEntry, Operation, WebUiSnapshot } from '../../api/types';
import { actionVerb, Button, Dialog, Field, Select, Toggle } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { ModelsErrorBanner } from './error-banner';
import { isolate, sourceLabel } from './labels';
import { stateLabel } from './state-label';
import { evictionCandidates, validRepo, validRevision } from './policy';

export type Confirmation =
  | { kind: 'delete' | 'unload' | 'capacity'; entry: CatalogEntry; instance: string | null }
  | { kind: 'cancel'; operation: Operation; instance: string | null };
export function ConfirmAction({
  value,
  state,
  locale,
  busy,
  onClose,
  onConfirm,
}: {
  value: Confirmation;
  state: WebUiSnapshot;
  locale: Locale;
  busy: boolean;
  onClose: () => void;
  onConfirm: (target?: string, revision?: number) => void;
}): React.JSX.Element {
  const [token, setToken] = useState('');
  const [victimRevision, setVictimRevision] = useState<number>();
  const candidates = value.kind === 'capacity' ? evictionCandidates(state, value.entry.identity.id) : [];
  const name =
    value.kind === 'cancel'
      ? value.operation.target.target_kind === 'download'
        ? value.operation.target.repo_id
        : value.operation.operation_id
      : value.entry.identity.display_name;
  const title =
    value.kind === 'unload'
      ? t(locale, 'models.library.unload_named', { name: isolate(name) })
      : t(locale, value.kind === 'delete' ? 'models.library.delete' : value.kind === 'cancel' ? 'models.library.cancel_download' : 'models.library.capacity');
  const body =
    value.kind === 'capacity'
      ? t(locale, 'models.library.capacity_body')
      : value.kind === 'cancel'
        ? t(locale, 'models.library.cancel_body', { name: isolate(name) })
        : value.kind === 'delete'
          ? t(locale, 'models.library.delete_body', { name: isolate(name), source: sourceLabel(locale, value.entry.identity.source) })
          : // The title names the model. Only a model that is answering has requests to wait for.
            [
              ...(value.entry.lifecycle.active_requests > 0 ? [t(locale, 'models.library.unload_active', { count: value.entry.lifecycle.active_requests.toLocaleString(locale) })] : []),
              t(locale, 'models.library.unload_body'),
            ].join(' ');
  const same =
    state.serverInstanceId === value.instance &&
    (value.kind === 'cancel' ||
      state.catalog.some(
        (entry) =>
          entry.identity.id === value.entry.identity.id && entry.identity.revision === value.entry.identity.revision,
      ));
  const valid =
    same &&
    (value.kind === 'delete'
      ? token === value.entry.identity.id
      : value.kind !== 'capacity' || candidates.some((entry) => entry.identity.id === token && entry.identity.revision === victimRevision));
  const confirmLabel =
    value.kind === 'capacity'
      ? t(locale, 'models.library.evict_load')
      : value.kind === 'delete'
        ? actionVerb(locale, 'delete')
        : value.kind === 'unload'
          ? actionVerb(locale, 'stop')
          : t(locale, 'models.library.confirm');
  // A confirmation is a small dialog with its two actions in the footer; the capacity one lists
  // the running models and holds a selector, so it takes the medium width.
  const footer = (
    <>
      <Button onClick={onClose}>{t(locale, 'models.library.cancel')}</Button>
      <Button
        tone={value.kind === 'capacity' ? 'primary' : value.kind === 'unload' ? 'secondary' : 'danger'}
        icon={value.kind === 'delete' ? 'trash' : value.kind === 'unload' ? 'stop' : undefined}
        data-testid="models-confirm-submit"
        busy={busy}
        disabled={!valid || busy}
        onClick={() => onConfirm(value.kind === 'capacity' ? token : undefined, victimRevision)}
      >
        {confirmLabel}
      </Button>
    </>
  );
  return (
    <Dialog open title={title} size={value.kind === 'capacity' ? 'medium' : 'small'} footer={footer} onClose={onClose} closeLabel={t(locale, 'common.close')} testId="models-confirm">
      <p className="models-wrap">{body}</p>
      {value.kind === 'delete' ? <code className="models-wrap">{value.entry.identity.id}</code> : null}
      {value.kind === 'capacity' && token && !valid ? <p role="alert">{t(locale, 'models.library.stale')}</p> : null}
      {!same ? <p role="alert">{t(locale, 'models.library.stale')}</p> : null}
      {value.kind === 'delete' ? (
        <Field
          label={t(locale, 'models.library.confirm_name')}
          value={token}
          onChange={setToken}
          testId="models-confirm-name"
        />
      ) : null}
      {value.kind === 'capacity' ? (
        <>
          <ul>
            {state.catalog
              .filter((entry) => ['ready', 'loading', 'draining', 'unloading'].includes(entry.lifecycle.state))
              .map((entry) => (
                <li key={entry.identity.id} className="models-wrap">
                  <bdi>{entry.identity.display_name}</bdi> · {stateLabel(locale, entry.lifecycle.state)} · {t(locale, 'models.library.active')}:{' '}
                  {entry.lifecycle.active_requests}
                </li>
              ))}
          </ul>
          <Select
            locale={locale}
            label={t(locale, 'models.library.eviction')}
            value={token}
            onChange={(id) => { setToken(id); setVictimRevision(candidates.find((entry) => entry.identity.id === id)?.identity.revision); }}
            options={[
              { value: '', label: t(locale, 'models.library.choose') },
              ...candidates.map((entry) => ({ value: entry.identity.id, label: entry.identity.display_name })),
            ]}
            testId="models-eviction-target"
          />
        </>
      ) : null}
    </Dialog>
  );
}

export function AddModel({
  locale,
  state,
  busy,
  onClose,
  onDownload,
  initial,
  error,
}: {
  locale: Locale;
  state: WebUiSnapshot;
  busy: boolean;
  onClose: () => void;
  onDownload: (repo: string, revision: string) => void;
  initial?: { repo: string; revision: string };
  error?: string | null;
}): React.JSX.Element {
  const [repo, setRepo] = useState(initial?.repo ?? '');
  const [revision, setRevision] = useState(initial?.revision ?? '');
  const [publicRepo, setPublicRepo] = useState(false);
  const valid = validRepo(repo.trim()) && validRevision(revision.trim());
  const submit = (): void => {
    if (valid && publicRepo && !busy) onDownload(repo.trim(), revision.trim());
  };
  return (
    <Dialog
      open
      title={t(locale, 'models.library.add')}
      onClose={onClose}
      closeLabel={t(locale, 'common.close')}
      testId="models-add-dialog"
      size="medium"
      footer={
        <>
          <Button onClick={onClose}>{t(locale, 'models.library.cancel')}</Button>
          <Button tone="primary" busy={busy} disabled={!valid || !publicRepo || busy} data-testid="models-download-submit" onClick={submit}>
            {t(locale, 'models.library.add')}
          </Button>
        </>
      }
    >
      {/* Enter in a field submits; the footer's Add runs the same check. */}
      <form
        className="models-add-form"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {error ? <ModelsErrorBanner locale={locale} title={t(locale, 'models.library.error')} body={t(locale, 'models.library.add_error_body')} detail={error} testId="models-add-error" /> : null}
        <p>{t(locale, 'models.library.network')}</p>
        <ul>
          {state.bootstrap?.roots
            .filter((item) => item.kind === 'cache')
            .map((item, index) => (
              <li key={index}>{item.display_name}</li>
            ))}
        </ul>
        <Field
          label={t(locale, 'models.library.repo')}
          value={repo}
          onChange={setRepo}
          testId="models-repo"
          error={repo && !validRepo(repo.trim()) ? t(locale, 'models.library.repo_invalid') : undefined}
        />
        <Field
          label={t(locale, 'models.library.revision')}
          value={revision}
          onChange={setRevision}
          testId="models-revision"
        />
        <Toggle label={t(locale, 'models.library.public')} checked={publicRepo} onChange={setPublicRepo} testId="models-public-repo" />
        <p>{t(locale, 'models.library.private')}</p>
        <pre className="models-wrap">hf download OWNER/REPO --local-dir /path/to/models/checkpoint</pre>
        {/* A form needs a submit control for Enter to submit it; the visible one is in the footer. */}
        {/* eslint-disable-next-line design-grammar/no-raw-controls -- a hidden, unfocusable submit control so Enter submits the form; it renders nothing and the visible submit is the footer's Button */}
        <button type="submit" hidden tabIndex={-1} aria-hidden="true" />
      </form>
    </Dialog>
  );
}
