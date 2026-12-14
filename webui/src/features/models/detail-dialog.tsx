// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useEffect, useRef, useState } from 'react';
import type { CatalogEntry, LoadProfile, WebUiSnapshot } from '../../api/types';
import { actionVerb, Badge, Button, Dialog, StatusBadge, useTabStrip } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { sourceLabel, taskLabel } from './labels';
import { stateLabel } from './state-label';
import { NextLoadProfile } from './next-load-profile';
import { bytes, canChat, canDelete, quantizationValue } from './policy';
import { RootsHelp, RootsList } from './roots';
import { RunStopPill } from './run-stop';
import { isDisabled } from '../../design-system/disabled';

export type ModelAction = 'load' | 'unload' | 'delete';
type DetailTab = 'overview' | 'capabilities' | 'advanced';

/** The detail dialog's test id, kept from the earlier side panel so specs and tooling did not change. */
export const DETAIL_TEST_ID = 'models-inspector-drawer';

type DetailProps = {
  entry: CatalogEntry;
  profile: LoadProfile;
  state: WebUiSnapshot;
  locale: Locale;
  busy: boolean;
  onAction: (kind: ModelAction, entry: CatalogEntry) => void;
  onChat: (entry: CatalogEntry) => void;
  onClose: () => void;
};

/**
 * The selected model in a sized dialog titled with its name, its sections in pill tabs:
 * Overview, Capabilities and Advanced. The footer holds the model's actions: Use in Chat, Delete
 * for a cache entry, and the Run / Stop pill. Everything that is an opaque identifier, a raw
 * server reason or an internal counter sits in Advanced, inside the closed Details disclosure,
 * and is not rendered at all until that is opened.
 */
export function ModelDetailDialog({ entry, profile, state, locale, busy, onAction, onChat, onClose }: DetailProps): React.JSX.Element {
  const [tab, setTab] = useState<DetailTab>('overview');
  const tabs = useTabStrip({
    tabs: [
      { id: 'overview', label: t(locale, 'models.library.overview') },
      { id: 'capabilities', label: t(locale, 'models.library.capabilities') },
      { id: 'advanced', label: t(locale, 'models.detail.advanced') },
    ],
    active: tab,
    onChange: (id) => setTab(id as DetailTab),
    label: t(locale, 'models.library.details'),
  });
  // A pill that the action it started disables (Run turns into a disabled Preparing) drops focus
  // to <body>, outside the open dialog. Put it back on the pill, or on the dialog's close button
  // while the pill is still disabled, so the keyboard stays in the dialog. Only the pill's own
  // loss is handled here: a confirmation opened from the footer returns focus itself.
  const lastFocused = useRef<string | null>(null);
  useEffect(() => {
    const active = document.activeElement;
    if ((active !== null && active !== document.body) || (lastFocused.current !== 'models-load' && lastFocused.current !== 'models-unload')) return;
    const dialog = document.querySelector<HTMLDialogElement>(`dialog[data-testid="${DETAIL_TEST_ID}"]`);
    if (!dialog?.open || document.querySelector(`dialog[open]:not([data-testid="${DETAIL_TEST_ID}"])`)) return;
    const pill = dialog.querySelector<HTMLButtonElement>('[data-testid="models-load"], [data-testid="models-unload"]');
    (pill && !isDisabled(pill) ? pill : dialog.querySelector<HTMLButtonElement>('[data-testid="dialog-close"]'))?.focus();
  });
  const footer = (
    // No box of its own (display: contents): it only notes which footer control last had focus.
    <span
      className="models-detail-actions"
      onFocusCapture={(event) => {
        lastFocused.current = event.target instanceof HTMLElement ? (event.target.dataset.testid ?? null) : null;
      }}
    >
      <Button data-testid="models-use-chat" disabled={busy || !canChat(state, entry)} onClick={() => onChat(entry)}>
        {t(locale, 'models.library.chat')}
      </Button>
      {entry.identity.source === 'cache' ? (
        <Button tone="danger" icon="trash" data-testid="models-delete" disabled={busy || !canDelete(state, entry)} onClick={() => onAction('delete', entry)}>
          {actionVerb(locale, 'delete')}
        </Button>
      ) : null}
      <RunStopPill
        entry={entry}
        state={state}
        locale={locale}
        busy={busy}
        runTestId="models-load"
        stopTestId="models-unload"
        onRun={() => onAction('load', entry)}
        onStop={() => onAction('unload', entry)}
      />
    </span>
  );
  return (
    <Dialog open title={entry.identity.display_name} size="medium" tabs={tabs} footer={footer} onClose={onClose} closeLabel={t(locale, 'common.close')} testId={DETAIL_TEST_ID}>
      <div className="models-detail">
        {tab === 'overview' ? <DetailOverview entry={entry} state={state} locale={locale} /> : null}
        {tab === 'capabilities' ? <DetailCapabilities entry={entry} locale={locale} /> : null}
        {tab === 'advanced' ? <DetailAdvanced key={entry.identity.id} entry={entry} profile={profile} state={state} locale={locale} /> : null}
      </div>
    </Dialog>
  );
}

function DetailOverview({ entry, state, locale }: { entry: CatalogEntry; state: WebUiSnapshot; locale: Locale }): React.JSX.Element {
  const m = entry.metadata;
  const runtime = state.runtimes.get(entry.identity.id);
  const context = runtime?.revision === entry.identity.revision ? runtime.settings.effective.ctx_size : null;
  const bool = (value: boolean): string => t(locale, value ? 'models.library.yes' : 'models.library.no');
  // A metadata file refused for its size leaves the files, or the model itself, unchecked.
  const tooLarge = m.support.metadata_too_large === true;
  // Detection gave up on the refused file when its message is also the overall reason.
  const undecided = tooLarge && m.support.reason === m.support.architecturally_supported_reason;
  const support = m.support.architecturally_supported ? 'models.library.supported' : undecided ? 'models.library.metadata_too_large' : 'models.library.unsupported';
  const files = entry.complete ? 'models.library.complete' : tooLarge ? 'models.library.metadata_too_large' : 'models.library.incomplete';
  const overview: [string, string][] = [
    [t(locale, 'models.library.source'), sourceLabel(locale, entry.identity.source)],
    [t(locale, 'models.library.architecture'), m.architecture ?? t(locale, 'models.library.unknown')],
    [t(locale, 'models.library.size'), bytes(m.disk_bytes, locale)],
    [t(locale, 'models.library.quantization'), quantizationValue(entry) ?? t(locale, 'models.library.unknown')],
    // A stopped model's runtime keeps its revision but reports ctx_size 0: no context, not zero.
    ...(typeof context === 'number' && context > 0 ? [[t(locale, 'models.library.context'), context.toLocaleString(locale)] as [string, string]] : []),
    ...(m.memory_estimate_bytes !== null ? [[t(locale, 'models.library.memory'), bytes(m.memory_estimate_bytes, locale)] as [string, string]] : []),
    [t(locale, 'models.library.support'), t(locale, support)],
    [t(locale, 'models.library.files'), t(locale, files)],
    [t(locale, 'models.library.backend'), bool(m.support.runnable_on_backend)],
  ];
  return (
    <>
      <StatusBadge state={entry.lifecycle.state}>{stateLabel(locale, entry.lifecycle.state)}</StatusBadge>
      <dl className="models-overview">
        {overview.map(([label, value]) => (
          <React.Fragment key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </React.Fragment>
        ))}
      </dl>
    </>
  );
}

function DetailCapabilities({ entry, locale }: { entry: CatalogEntry; locale: Locale }): React.JSX.Element {
  const tasks = [...new Map(entry.capabilities.map((cap) => [cap.task, cap])).values()];
  return (
    <ul className="models-capabilities">
      {tasks.map((cap) => (
        <li key={cap.task}>
          <Badge tone={cap.available ? 'neutral' : 'warning'}>{taskLabel(locale, cap.task)}</Badge>
        </li>
      ))}
    </ul>
  );
}

function DetailAdvanced({ entry, profile, state, locale }: { entry: CatalogEntry; profile: LoadProfile; state: WebUiSnapshot; locale: Locale }): React.JSX.Element {
  // Controlled so the content mounts only while open: ids and reasons are not in the document otherwise.
  const [open, setOpen] = useState(false);
  const m = entry.metadata;
  const bool = (value: boolean): string => t(locale, value ? 'models.library.yes' : 'models.library.no');
  const identity: [string, string][] = [
    [t(locale, 'models.library.model_id'), entry.identity.id],
    [t(locale, 'models.library.inference_id'), entry.identity.inference_id],
    [t(locale, 'models.library.catalog_revision'), String(entry.identity.revision)],
    [t(locale, 'models.library.active'), String(entry.lifecycle.active_requests)],
    [t(locale, 'models.library.worker'), bool(entry.lifecycle.worker_exit_observed)],
    [t(locale, 'models.library.tested'), bool(m.support.tested_checkpoint)],
    [t(locale, 'models.library.profile'), Object.keys(profile).length ? JSON.stringify(profile) : t(locale, 'models.library.defaults')],
  ];
  const reasons = [
    ...new Set(
      [
        m.support.reason,
        m.support.architecturally_supported_reason,
        m.support.runnable_on_backend_reason,
        m.support.complete_reason,
        m.support.tested_checkpoint_reason,
        ...Object.values(m.unknown_reasons),
        ...entry.capabilities.map((cap) => cap.reason),
      ].filter((reason): reason is string => !!reason),
    ),
  ];
  const unavailable = Object.entries(state.bootstrap?.actions ?? {}).filter(([, action]) => action.state !== 'enabled');
  return (
    <details className="models-details" data-testid="models-details" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>{t(locale, 'models.library.disclosure')}</summary>
      {open ? (
        <div className="models-details-body">
          <dl className="models-overview">
            {identity.map(([label, value]) => (
              <React.Fragment key={label}>
                <dt>{label}</dt>
                <dd>
                  <code className="models-wrap">{value}</code>
                </dd>
              </React.Fragment>
            ))}
          </dl>
          {entry.lifecycle.last_error ? (
            <p>
              {t(locale, 'models.library.last_error')}: <span className="models-wrap">{entry.lifecycle.last_error}</span>
            </p>
          ) : null}
          {Object.keys(profile).length ? <NextLoadProfile locale={locale} /> : null}
          {!canChat(state, entry) ? <p>{t(locale, 'models.library.chat_reason')}</p> : null}
          <h3>{t(locale, 'models.library.reasons')}</h3>
          <p>{t(locale, 'models.library.tested_help')}</p>
          <ul>
            {reasons.map((reason) => (
              <li key={reason} className="models-wrap">
                {reason}
              </li>
            ))}
          </ul>
          {!entry.removal.eligible && (entry.removal.reason || entry.removal.instructions) ? (
            <>
              <h3>{t(locale, 'models.library.removal')}</h3>
              <p className="models-wrap">
                {entry.removal.reason} {entry.removal.instructions}
              </p>
            </>
          ) : null}
          {unavailable.length ? (
            <>
              <h3>{t(locale, 'models.library.server_actions')}</h3>
              <ul>
                {unavailable.map(([name, action]) => (
                  <li key={name} className="models-wrap">
                    <code>{name}</code>: {action.reason} {action.instructions}
                  </li>
                ))}
              </ul>
            </>
          ) : null}
          <h3>{t(locale, 'models.library.roots')}</h3>
          <RootsList state={state} locale={locale} />
          <RootsHelp locale={locale} />
          <p>
            <a href="https://github.com/lablup/mlxcel/blob/main/docs/llama-server-compat.md" target="_blank" rel="noreferrer">
              {t(locale, 'models.library.api')}
            </a>
          </p>
        </div>
      ) : null}
    </details>
  );
}
