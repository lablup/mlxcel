// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The model library's columns: catalog entries and in-flight downloads share one table.
import React from 'react';
import type { CatalogEntry, Operation, WebUiSnapshot } from '../../api/types';
import {
  ActionMenu,
  actionVerb,
  Badge,
  Button,
  IconButton,
  ProgressBar,
  ROW_PRIMARY_CLASS,
  StatusBadge,
  type DataTableColumn,
  type MenuAction,
} from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import type { Confirmation } from './dialogs';
import type { ModelAction } from './detail-dialog';
import { downloadBadgeState, downloadStateLabel, isolate, taskLabel } from './labels';
import { stateLabel } from './state-label';
import {
  allowed,
  bytes,
  canChat,
  canDelete,
  canLoad,
  capacityFailed,
  compareEntries,
  current,
  entryTasks,
  quantizationValue,
  terminal,
  type InventorySort,
} from './policy';
import type { RegisterRowControl } from './row-focus';
import { RunStopPill } from './run-stop';

/** A library row: a catalog entry, or a download that has no entry yet (in flight, failed or cancelled). */
export type LibraryRow = { kind: 'model'; entry: CatalogEntry } | { kind: 'download'; op: Operation };

export function downloadRepo(op: Operation): string {
  return op.target.target_kind === 'download' ? op.target.repo_id : op.operation_id;
}

/** The page values and handlers the column renderers close over. */
export type LibraryColumnsContext = {
  state: WebUiSnapshot;
  locale: Locale;
  sort: InventorySort;
  busy: boolean;
  readOnly: boolean;
  downloadPending: boolean;
  register: RegisterRowControl;
  openChat: (entry: CatalogEntry) => void;
  openAction: (kind: ModelAction, entry: CatalogEntry, origin: 'row') => void;
  openCapacity: (entry: CatalogEntry) => void;
  inspect: (entry: CatalogEntry) => void;
  setConfirmation: (confirmation: Confirmation) => void;
  retryDownload: (op: Operation) => void;
};

// Row controls act on their own row only; the row-activation handler must not also open it.
const own = (run: () => void) => (event: React.MouseEvent<HTMLButtonElement>): void => {
  event.stopPropagation();
  run();
};

const ACTIONS_COLUMN_WIDTH = 184;

export function libraryColumns(context: LibraryColumnsContext): DataTableColumn<LibraryRow>[] {
  const {
    state,
    locale,
    sort,
    busy,
    readOnly,
    downloadPending,
    register,
    openChat,
    openAction,
    openCapacity,
    inspect,
    setConfirmation,
    retryDownload,
  } = context;
  const rowComparator = (a: LibraryRow, b: LibraryRow): number => {
    if (a.kind === 'download' || b.kind === 'download') return a.kind === b.kind ? 0 : a.kind === 'download' ? -1 : 1;
    return compareEntries(sort)(a.entry, b.entry);
  };
  // ui-common 0.2 (alpha.19 through alpha.21) sorts the page itself even in controlled mode, so every sortable column gets the
  // same pinned comparator the pagination used rather than a bare value accessor.
  const sortable: Pick<DataTableColumn<LibraryRow>, 'sortable' | 'sortComparator'> = { sortable: true, sortComparator: rowComparator };
  const modelActions = (entry: CatalogEntry): React.ReactNode => {
    // Isolated: a name holding bidi controls (U+202E) must not reorder the words around it.
    const name = isolate(entry.identity.display_name);
    // The row's one pill is Run / Preparing / Stop; everything else it can do is in its overflow
    // menu. Stop follows the lifecycle, not chat: a running embedding, rerank or transcription
    // model is stopped from its row too.
    const menu: MenuAction[] = [
      ...(canChat(state, entry)
        ? [{ id: 'chat', label: t(locale, 'models.library.chat'), disabled: busy, onSelect: () => openChat(entry), testId: 'models-row-chat' }]
        : []),
      ...(!readOnly && capacityFailed(state, entry.identity.id)
        ? [{ id: 'capacity', label: t(locale, 'models.library.load_evict'), disabled: busy || !canLoad(state, entry), onSelect: () => openCapacity(entry), testId: 'models-row-capacity' }]
        : []),
      ...(!readOnly && entry.identity.source === 'cache'
        ? [{ id: 'delete', label: actionVerb(locale, 'delete'), destructive: true, disabled: busy || !canDelete(state, entry), onSelect: () => openAction('delete', entry, 'row'), testId: 'models-row-delete' }]
        : []),
    ];
    return (
      <div className="models-row-actions">
        {readOnly ? null : (
          <RunStopPill
            entry={entry}
            state={state}
            locale={locale}
            busy={busy}
            named
            runTestId="models-row-load"
            stopTestId="models-row-unload"
            onRun={() => openAction('load', entry, 'row')}
            onStop={() => openAction('unload', entry, 'row')}
            onClick={own}
            register={(slot) => register(entry.identity.id, slot)}
          />
        )}
        <IconButton
          icon="info"
          label={t(locale, 'models.library.inspect', { name })}
          className={ROW_PRIMARY_CLASS}
          onClick={own(() => inspect(entry))}
          ref={register(entry.identity.id, 'inspect')}
        />
        <ActionMenu label={t(locale, 'models.library.more_named', { name })} actions={menu} testId="models-row-more" />
      </div>
    );
  };
  // A download row draws its state and progress in two places: its State and Size columns, and a
  // fallback under its name for when the narrowing list hides those columns (it has no detail dialog).
  const downloadBadge = (op: Operation): React.ReactNode => (
    <StatusBadge state={downloadBadgeState(op.state)}>{downloadStateLabel(locale, op.state)}</StatusBadge>
  );
  const downloadProgress = (op: Operation): React.ReactNode => (
    <ProgressBar
      label={t(locale, 'models.library.progress')}
      value={
        !op.progress.indeterminate && op.progress.total_bytes !== null && op.progress.total_bytes > 0
          ? (op.progress.completed_bytes / op.progress.total_bytes) * 100
          : undefined
      }
      detail={`${bytes(op.progress.completed_bytes, locale)} / ${bytes(op.progress.total_bytes, locale)}`}
    />
  );
  const downloadActions = (op: Operation): React.ReactNode => (
    <div className="models-row-actions">
      {!terminal(op) ? (
        <Button
          disabled={busy || !current(state) || !op.cancellable || op.state === 'cancelling'}
          onClick={() => setConfirmation({ kind: 'cancel', operation: op, instance: state.serverInstanceId })}
        >
          {t(locale, 'models.library.cancel_download')}
        </Button>
      ) : (
        <Button disabled={busy || downloadPending || !allowed(state, 'download')} onClick={() => retryDownload(op)}>
          {t(locale, 'models.library.retry_download')}
        </Button>
      )}
    </div>
  );
  const unknown = t(locale, 'models.library.unknown');
  return [
    {
      id: 'name',
      header: t(locale, 'models.library.name'),
      noResize: true,
      className: 'models-col-name',
      ...sortable,
      render: (row) => {
        if (row.kind === 'download') {
          const repo = downloadRepo(row.op);
          return (
            <span className="models-name" data-testid="models-operation">
              <span className="truncate" title={repo}>{repo}</span>
              {/* Shown only once the State and Size columns have given way to a narrow list. */}
              <span className="models-name-state">{downloadBadge(row.op)}</span>
              <span className="models-name-progress">{downloadProgress(row.op)}</span>
              {row.op.error ? <small className="models-row-note">{row.op.error.message}</small> : null}
            </span>
          );
        }
        const entry = row.entry;
        const flag = entry.metadata.support.metadata_too_large
          ? 'models.library.flag_metadata_too_large'
          : !entry.complete
            ? 'models.library.flag_incomplete'
            : !entry.supported || !entry.metadata.support.runnable_on_backend
              ? 'models.library.flag_unsupported'
              : null;
        // The id the API knows the model by, unless the name already is that id.
        const path = entry.identity.inference_id;
        return (
          <span className="models-name">
            <span className="truncate" title={entry.identity.display_name}>{entry.identity.display_name}</span>
            {path !== entry.identity.display_name ? <small className="models-path" title={path}>{path}</small> : null}
            {flag ? <Badge tone="warning">{t(locale, flag)}</Badge> : null}
            {/* Shown only once the State column has given way to a narrow list. */}
            <span className="models-name-state">
              <StatusBadge state={entry.lifecycle.state}>{stateLabel(locale, entry.lifecycle.state)}</StatusBadge>
            </span>
          </span>
        );
      },
    },
    {
      id: 'state',
      header: t(locale, 'models.library.status'),
      noResize: true,
      className: 'models-col-state',
      ...sortable,
      render: (row) =>
        row.kind === 'download' ? downloadBadge(row.op) : <StatusBadge state={row.entry.lifecycle.state}>{stateLabel(locale, row.entry.lifecycle.state)}</StatusBadge>,
    },
    {
      id: 'quantization',
      header: t(locale, 'models.library.format'),
      noResize: true,
      className: 'models-col-quantization',
      ...sortable,
      render: (row) =>
        row.kind === 'download' ? null : (
          <span className="models-tags">
            <Badge>{quantizationValue(row.entry) ?? unknown}</Badge>
            {entryTasks(row.entry).map((task) => (
              <Badge key={task}>{taskLabel(locale, task)}</Badge>
            ))}
          </span>
        ),
    },
    {
      id: 'size',
      header: t(locale, 'models.library.size'),
      noResize: true,
      className: 'models-col-size',
      ...sortable,
      render: (row) => (row.kind === 'download' ? downloadProgress(row.op) : bytes(row.entry.metadata.disk_bytes, locale)),
    },
    {
      id: 'actions',
      header: t(locale, 'models.library.actions'),
      noResize: true,
      // Wide enough for a row's pill (the longest is Korean Preparing), Inspect and the overflow
      // menu on one line; a longer set wraps inside the cell instead of truncating a label.
      fixedWidth: ACTIONS_COLUMN_WIDTH,
      className: 'models-col-actions',
      render: (row) => (row.kind === 'download' ? downloadActions(row.op) : modelActions(row.entry)),
    },
  ];
}
