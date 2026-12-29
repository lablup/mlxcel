// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { CatalogEntry, LoadProfile, Operation } from '../../api/types';
import {
  Button,
  DataTable,
  EmptyState,
  LoadingStatus,
  NoticeBanner,
  PageHeader,
  StatSummary,
  type SortDirection,
} from '../../design-system/primitives';
import { t, testId, type Locale } from '../../i18n/catalog';
import { useWebUi, useWebUiActions } from '../../state';
import { loadProfileFor, useLoadProfile } from '../settings/load-profiles';
import { libraryColumns, type LibraryRow } from './columns';
import { AddModel, ConfirmAction, type Confirmation } from './dialogs';
import { ModelDetailDialog, DETAIL_TEST_ID, type ModelAction } from './detail-dialog';
import { ModelsErrorBanner } from './error-banner';
import { consumeDetailRequest, useDetailRequest } from './detail-request';
import { setLibraryFilter, setLibrarySort, useLibraryView } from './library-view';
import { submitLoad } from './load-action';
import {
  allowed,
  bytes,
  canChat,
  canDelete,
  canLoad,
  canUnload,
  current,
  DEFAULT_SORT,
  errorMessage,
  evictionCandidates,
  inventory,
  terminal,
  visibleDownloads,
  type InventoryFilter,
  type SortColumn,
} from './policy';
import { RootsDialog } from './roots';
import { AFTER_LOAD, AFTER_UNLOAD, useRowFocus } from './row-focus';
import { LibraryToolbar } from './toolbar';
import { isDisabled } from '../../design-system/disabled';

const PAGE_SIZE = 25;
/** Where an action started, so focus can follow it once the lifecycle settles. */
type Origin = 'row' | 'detail';
/** The control in the detail dialog that opened a confirmation, so focus can return to it. */
const DETAIL_OPENERS: Readonly<Record<Exclude<ModelAction, 'load'>, string>> = { unload: 'models-unload', delete: 'models-delete' };

export function ModelsLibrary({ locale }: { locale: Locale }): React.JSX.Element {
  const state = useWebUi();
  const actions = useWebUiActions();
  const inspectRequest = useDetailRequest();
  // Search, filters and sort outlive this component: the router remounts it on every route change.
  const { filter, sort } = useLibraryView(state.serverInstanceId);
  const [page, setPage] = useState(0);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const confirmationOrigin = useRef<Origin>('detail');
  const [add, setAdd] = useState<{ repo: string; revision: string } | null>(null);
  const [rootsOpen, setRootsOpen] = useState(false);
  // The detail dialog opens on an explicit Inspect, a row activation or a request from the
  // status bar or palette, never merely because a selection is remembered.
  const [detailOpen, setDetailOpen] = useState(false);
  // The detail control that opened the pending confirmation, for focus on its return trip.
  const confirmationOpener = useRef<string | null>(null);
  const selected = state.catalog.find((entry) => entry.identity.id === state.selectedModelId);
  const { profile: selectedProfile } = useLoadProfile(selected?.identity.id ?? null);
  // Runtime and operation events re-render the page without touching the catalog; skip the re-sort.
  const rows = useMemo(() => inventory(state.catalog, filter, sort), [state.catalog, filter, sort]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const visiblePage = Math.min(page, pages - 1);
  const readOnly = state.bootstrap?.server.mode === 'single_model';
  const downloads = visibleDownloads(state);
  const downloadPending =
    [...state.operations.values()].some((op) => op.kind === 'download' && !terminal(op)) ||
    [...state.pendingReconciliations.values()].some((item) => item.kind === 'download');
  const rescanPending =
    [...state.operations.values()].some((op) => op.kind === 'catalog_refresh' && !terminal(op)) ||
    [...state.pendingReconciliations.values()].some((item) => item.kind === 'catalog-refresh');

  useEffect(() => {
    if (consumeDetailRequest()) setDetailOpen(true);
  }, [inspectRequest]);

  const { rowFocus, register } = useRowFocus({ rows, pageSize: PAGE_SIZE, visiblePage, setPage });

  const set = (patch: Partial<InventoryFilter>): void => {
    setLibraryFilter(state.serverInstanceId, { ...filter, ...patch });
    setPage(0);
  };
  const execute = async (run: () => Promise<void>, onFailure?: (failure: unknown) => void): Promise<boolean> => {
    if (busyRef.current || !current(state)) return false;
    busyRef.current = true;
    setBusy(true);
    setError(null);
    try {
      await run();
      return true;
    } catch (failure) {
      setError(errorMessage(failure, locale));
      onFailure?.(failure);
      return false;
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  };
  const load = (
    entry: CatalogEntry,
    evictionTarget?: { id: string; revision: number },
  ): void => {
    // The entry's own profile, read now: a row loads entries other than the selected one.
    const profile: LoadProfile = loadProfileFor(entry.identity.id);
    // A load that does not start or fails ends the row's focus intent: armed, it would pull
    // focus into that row whenever the row next became ready by any other path.
    const dropFocus = (): void => {
      rowFocus.current = null;
    };
    const returnFocus = (): void => {
      if (rowFocus.current) rowFocus.current = { id: rowFocus.current.id, want: ['load'], from: null, once: true };
    };
    if (!canLoad(state, entry)) {
      dropFocus();
      setError(t(locale, 'models.library.stale'));
      return;
    }
    if (
      evictionTarget &&
      !evictionCandidates(state, entry.identity.id).some(
        (candidate) => candidate.identity.id === evictionTarget.id && candidate.identity.revision === evictionTarget.revision,
      )
    ) {
      dropFocus();
      setError(t(locale, 'models.library.stale'));
      return;
    }
    void execute(() =>
      submitLoad(
        actions,
        state,
        entry,
        profile,
        () => setConfirmation({ kind: 'capacity', entry, instance: state.serverInstanceId }),
        evictionTarget,
      ),
      returnFocus,
    );
  };
  // The one path from a row or the detail dialog into a lifecycle action: Run starts at once (it
  // never evicts), Stop and Delete always go through their confirmation.
  const openAction = (kind: ModelAction, entry: CatalogEntry, origin: Origin): void => {
    confirmationOrigin.current = origin;
    confirmationOpener.current = origin === 'detail' && kind !== 'load' ? DETAIL_OPENERS[kind] : null;
    if (kind === 'load') {
      if (origin === 'row') rowFocus.current = { id: entry.identity.id, want: AFTER_LOAD, from: document.activeElement };
      load(entry);
    } else setConfirmation({ kind, entry, instance: state.serverInstanceId });
  };
  const openCapacity = (entry: CatalogEntry): void => {
    confirmationOrigin.current = 'row';
    confirmationOpener.current = null;
    if (canLoad(state, entry)) setConfirmation({ kind: 'capacity', entry, instance: state.serverInstanceId });
  };
  const confirm = (evictionTarget?: string, evictionRevision?: number): void => {
    const value = confirmation;
    if (!value || busyRef.current) return;
    if (value.instance !== state.serverInstanceId) {
      setError(t(locale, 'models.library.stale'));
      setConfirmation(null);
      return;
    }
    if (value.kind === 'cancel') {
      const op = state.operations.get(value.operation.operation_id);
      if (!op || !op.cancellable || terminal(op) || op.state === 'cancelling') {
        setConfirmation(null);
        return;
      }
      void execute(() => actions.cancelOperation(op.operation_id));
    } else {
      const entry = state.catalog.find((candidate) => candidate.identity.id === value.entry.identity.id);
      if (!entry || entry.identity.revision !== value.entry.identity.revision) {
        setError(t(locale, 'models.library.stale'));
        setConfirmation(null);
        return;
      }
      if (value.kind === 'capacity') {
        if (!evictionCandidates(state, entry.identity.id).some((candidate) => candidate.identity.id === evictionTarget && candidate.identity.revision === evictionRevision)) {
          setError(t(locale, 'models.library.stale'));
          return;
        }
        if (confirmationOrigin.current === 'row') rowFocus.current = { id: entry.identity.id, want: AFTER_LOAD, from: null };
        load(
          entry,
          evictionTarget && evictionRevision !== undefined
            ? { id: evictionTarget, revision: evictionRevision }
            : undefined,
        );
      } else if (value.kind === 'unload' && canUnload(state, entry)) {
        if (confirmationOrigin.current === 'row') rowFocus.current = { id: entry.identity.id, want: AFTER_UNLOAD, from: null };
        void execute(() =>
          actions.unloadModel({
            action: 'unload',
            model_id: entry.identity.id,
            expected_revision: entry.identity.revision,
            idempotency_key: crypto.randomUUID(),
          }),
          () => {
            if (rowFocus.current) rowFocus.current = { id: rowFocus.current.id, want: ['unload'], from: null, once: true };
          },
        );
      } else if (value.kind === 'delete' && canDelete(state, entry))
        void execute(() =>
          actions.removeModel({
            model_id: entry.identity.id,
            expected_revision: entry.identity.revision,
            idempotency_key: crypto.randomUUID(),
          }),
        );
      else setError(t(locale, 'models.library.stale'));
    }
    setConfirmation(null);
    returnToDetail();
  };
  // A confirmation opened from the detail dialog hands focus back to the control that opened
  // it, or to the dialog's close button when that control is now disabled (a confirmed Stop
  // disables the pill), never to the page behind the dialog. The shared Dialog leaves focus
  // alone while another dialog is open, so the return trip into this one is the screen's.
  const returnToDetail = (): void => {
    const opener = confirmationOpener.current;
    confirmationOpener.current = null;
    if (opener === null) return;
    window.setTimeout(() => {
      const detail = document.querySelector<HTMLDialogElement>(`dialog[data-testid="${DETAIL_TEST_ID}"]`);
      if (!detail?.open || detail.contains(document.activeElement)) return;
      const control = detail.querySelector<HTMLButtonElement>(`[data-testid="${opener}"]`);
      (control && !isDisabled(control) ? control : detail.querySelector<HTMLButtonElement>('[data-testid="dialog-close"]'))?.focus();
    }, 0);
  };
  const retryDownload = (op: Operation): void => {
    if (op.target.target_kind === 'download') setAdd({ repo: op.target.repo_id, revision: op.target.revision ?? '' });
  };
  const inspect = (entry: CatalogEntry): void => {
    // Re-selecting the already-open row is a no-op: selectModel always cancels the in-flight
    // observation and reschedules a sync tick, even for the same id. The observed model's
    // runtime history survives it (state/runtime.ts), so skipping it only saves the refetch.
    if (entry.identity.id !== state.selectedModelId) actions.selectModel(entry.identity.id);
    setDetailOpen(true);
  };
  const openChat = (entry: CatalogEntry): void => {
    if (!canChat(state, entry)) return;
    if (entry.identity.id !== state.selectedModelId) actions.selectModel(entry.identity.id);
    window.location.hash = 'chat';
  };
  const columns = libraryColumns({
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
  });
  const pageRows: LibraryRow[] = [
    ...downloads.map((op) => ({ kind: 'download' as const, op })),
    ...rows.slice(visiblePage * PAGE_SIZE, (visiblePage + 1) * PAGE_SIZE).map((entry) => ({ kind: 'model' as const, entry })),
  ];
  const catalogKnown = state.catalogSequence !== null;
  // While the library is empty its empty state owns the primary action (Add model), so the header
  // does not show it a second time. A download in flight is a row, so the list is not empty then.
  const empty = catalogKnown && state.catalog.length === 0 && downloads.length === 0;
  const addDisabled = busy || downloadPending || !allowed(state, 'download');
  const openAdd = (): void => setAdd({ repo: '', revision: '' });
  // Runtime and operation events re-render the page without touching the catalog; skip the re-sum.
  const totalSize = useMemo(() => {
    const sizes = rows.map((entry) => entry.metadata.disk_bytes).filter((value): value is number => value !== null);
    return sizes.length > 0 || rows.length === 0 ? sizes.reduce((sum, value) => sum + value, 0) : null;
  }, [rows]);
  const refreshAfterError = (): void => {
    setError(null);
    void actions.refresh();
  };
  return (
    <div className="screen-stack models-library" data-testid="models-library">
      <PageHeader
        title={t(locale, 'models.title')}
        titleTestId={testId('models.title')}
        actions={
          <>
            {empty ? null : (
              <Button tone="primary" onClick={openAdd} disabled={addDisabled} data-testid="models-add">
                {t(locale, 'models.library.add')}
              </Button>
            )}
            <Button
              disabled={busy || rescanPending || !current(state) || readOnly}
              onClick={() => {
                void execute(() => actions.refreshCatalog(crypto.randomUUID()));
              }}
              data-testid="models-rescan"
            >
              {t(locale, 'models.library.rescan')}
            </Button>
            <Button
              onClick={() => {
                void actions.refresh();
              }}
              disabled={busy}
            >
              {t(locale, 'models.library.refresh')}
            </Button>
          </>
        }
      />
      {/* The list page's top: the notices, then the search field and the filter chips. It
          stays in place over the scrolling list where the viewport has the height for it. */}
      <div className="models-top">
        {/* A stale snapshot takes precedence over a local action error: actions are refused until
            it is refreshed. The raw reason stays in the banner's Details disclosure. */}
        {!current(state) ? (
          <ModelsErrorBanner
            locale={locale}
            title={t(locale, 'models.library.stale')}
            body={t(locale, state.error ? 'models.library.recover' : 'models.library.waiting')}
            detail={state.error?.message}
            testId="connection-error-title"
            onRetry={refreshAfterError}
          />
        ) : error !== null ? (
          <ModelsErrorBanner
            locale={locale}
            title={t(locale, 'models.library.error')}
            body={t(locale, 'models.library.recover')}
            detail={error}
            testId="models-action-error"
            onRetry={refreshAfterError}
          />
        ) : null}
        {readOnly ? <NoticeBanner tone="info" title={t(locale, 'models.library.single')} body="mlxcel-server --webui" testId="models-read-only" /> : null}
        {empty ? null : <LibraryToolbar locale={locale} catalog={state.catalog} filter={filter} onChange={set} />}
        {state.pendingReconciliations.size ? (
          <NoticeBanner tone="info" title={t(locale, 'models.library.pending')} testId="models-pending" />
        ) : null}
      </div>
      <section className="models-list">
        <DataTable
          columns={columns}
          rows={pageRows}
          getRowKey={(row) => (row.kind === 'download' ? `op:${row.op.operation_id}` : row.entry.identity.id)}
          ariaLabel={t(locale, 'models.title')}
          testId="models-table"
          className={empty ? 'models-table models-table--empty' : 'models-table'}
          activateRowPrimary
          overflowRegionLabel={t(locale, 'models.title')}
          sortColumnId={sort.column}
          sortDirection={sort.direction}
          onSortChange={(column, direction) => {
            // The third header activation clears the sort (ui-common 0.2); the library always has
            // one, so a cleared sort returns to the default name order.
            setLibrarySort(state.serverInstanceId, column && direction ? { column: column as SortColumn, direction: direction as SortDirection } : DEFAULT_SORT);
            setPage(0);
          }}
          rowClassName={(row) =>
            row.kind === 'download' ? 'models-download-row' : row.entry.identity.id === state.selectedModelId ? 'models-selected' : undefined
          }
          loading={!catalogKnown}
          loadingState={<LoadingStatus label={t(locale, 'models.library.waiting')} rows={8} />}
          emptyState={
            <EmptyState
              title={t(locale, state.catalog.length === 0 ? 'models.empty.title' : 'models.library.filtered')}
              body={t(locale, state.catalog.length === 0 ? 'models.empty.run_body' : 'models.library.filtered_body')}
              testId="models-empty"
              action={
                state.catalog.length === 0 ? (
                  <>
                    <Button tone="primary" onClick={openAdd} disabled={addDisabled} data-testid="models-add">
                      {t(locale, 'models.library.add')}
                    </Button>
                    <Button onClick={() => setRootsOpen(true)} data-testid="models-roots">
                      {t(locale, 'models.library.roots')}
                    </Button>
                  </>
                ) : undefined
              }
            />
          }
        />
        {/* Under the list: how many models and how large they are, and the pager once there is a second page. */}
        {catalogKnown && !empty ? (
          <div className="models-foot">
            <StatSummary
              label={t(locale, 'models.summary.label')}
              testId="models-summary"
              items={[
                { value: rows.length.toLocaleString(locale), label: t(locale, rows.length === 1 ? 'models.summary.model' : 'models.summary.models') },
                { value: bytes(totalSize, locale), label: t(locale, 'models.summary.size') },
              ]}
            />
            {/* The live region is always there, so a search that leaves one page is announced too. */}
            <span className="sr-only" role="status">
              {t(locale, 'models.library.page', { page: String(visiblePage + 1), pages: String(pages), count: String(rows.length) })}
            </span>
            {pages > 1 ? (
              <nav className="models-pagination" aria-label={t(locale, 'models.title')}>
                <span aria-hidden="true">{t(locale, 'models.library.page_short', { page: String(visiblePage + 1), pages: String(pages) })}</span>
                <Button disabled={visiblePage === 0} onClick={() => setPage(visiblePage - 1)}>
                  {t(locale, 'models.library.previous')}
                </Button>
                <Button disabled={visiblePage >= pages - 1} onClick={() => setPage(visiblePage + 1)}>
                  {t(locale, 'models.library.next')}
                </Button>
              </nav>
            ) : null}
          </div>
        ) : null}
      </section>
      {selected && detailOpen ? (
        <ModelDetailDialog
          entry={selected}
          profile={selectedProfile}
          state={state}
          locale={locale}
          busy={busy}
          onAction={(kind, entry) => openAction(kind, entry, 'detail')}
          onChat={openChat}
          onClose={() => setDetailOpen(false)}
        />
      ) : null}
      {confirmation ? (
        <ConfirmAction
          key={confirmation.kind}
          value={confirmation}
          state={state}
          locale={locale}
          busy={busy}
          onClose={() => {
            // Cancelled: a capacity confirmation after a row Run conflict leaves nothing to follow.
            rowFocus.current = null;
            setConfirmation(null);
            returnToDetail();
          }}
          onConfirm={confirm}
        />
      ) : null}
      {rootsOpen ? <RootsDialog state={state} locale={locale} onClose={() => setRootsOpen(false)} /> : null}
      {add ? (
        <AddModel
          locale={locale}
          state={state}
          initial={add}
          error={error}
          busy={addDisabled}
          onClose={() => setAdd(null)}
          onDownload={(repo, revision) => {
            if (!allowed(state, 'download') || downloadPending) return;
            void execute(() =>
              actions.downloadModel({
                repo_id: repo,
                revision: revision || null,
                idempotency_key: crypto.randomUUID(),
              }),
            ).then((accepted) => {
              if (accepted) setAdd(null);
            });
          }}
        />
      ) : null}
    </div>
  );
}
