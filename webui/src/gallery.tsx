import React, { useState } from 'react';
import { ActionButton, Badge, Button, Card, CountBadge, DataTable, Dialog, EmptyState, ErrorBanner, Field, FilterChips, IconButton, List, ListRow, LoadingStatus, LoginView, NoticeBanner, PageHeader, ProgressBar, SchemaMismatchView, Select, StatCard, StatCardRow, StatSummary, StatusBadge, Tabs, Timestamp, Toggle, Tooltip, actionVerb, notify, useButtonFeedback, useConfirm, useTabStrip, type DataTableColumn, type DialogSize } from './design-system/primitives';
import { formatBytes, formatTokensPerSecond, splitUnit } from './design-system/format';
import type { Locale } from './i18n/catalog';
import { t, testId } from './i18n/catalog';

export function DesignGallery(props: { locale: Locale }): React.JSX.Element {
  const [dialogOpen, setDialogOpen] = useState(false);
  const [tab, setTab] = useState('controls');
  const [fieldValue, setFieldValue] = useState('mlx-community/Meta-Llama-3.1-8B-Instruct-4bit');
  const [selectValue, setSelectValue] = useState('ready');
  return (
    <div className="screen-stack gallery-screen">
      <PageHeader title={t(props.locale, 'gallery.title')} titleTestId={testId('gallery.title')} description={t(props.locale, 'gallery.subtitle')} descriptionTestId={testId('gallery.subtitle')} />
      <Tabs active={tab} onChange={setTab} label={t(props.locale, 'gallery.tab.sections')} tabs={[
        { id: 'controls', label: t(props.locale, 'gallery.tab.controls'), panel: <ControlPanel locale={props.locale} value={fieldValue} onValueChange={setFieldValue} selectValue={selectValue} onSelectChange={setSelectValue} onOpenDialog={() => setDialogOpen(true)} /> },
        { id: 'states', label: t(props.locale, 'gallery.tab.states'), panel: <StatePanel locale={props.locale} /> },
        { id: 'data', label: t(props.locale, 'gallery.tab.data'), panel: <DataPanel locale={props.locale} /> },
      ]} />
      <Dialog open={dialogOpen} title={t(props.locale, 'models.delete.confirm.title')} onClose={() => setDialogOpen(false)} testId="gallery-dialog" closeLabel={t(props.locale, 'common.close')} footer={<><Button onClick={() => setDialogOpen(false)}>{t(props.locale, 'common.cancel')}</Button><Button tone="danger">{t(props.locale, 'common.delete')}</Button></>}>
        <p data-testid={testId('models.delete.confirm.body')}>{t(props.locale, 'models.delete.confirm.body', { model: fieldValue })}</p>
        <Field label={t(props.locale, 'models.delete.confirm.token_label')} value="" placeholder={t(props.locale, 'gallery.delete_token')} />
      </Dialog>
    </div>
  );
}

const DIALOG_SIZES: ReadonlyArray<DialogSize> = ['small', 'medium', 'large', 'fullscreen'];
const SAMPLE_INSTANT = Date.UTC(2026, 10, 29, 9, 30, 0);

function ControlPanel(props: { locale: Locale; value: string; onValueChange: (value: string) => void; selectValue: string; onSelectChange: (value: string) => void; onOpenDialog: () => void }): React.JSX.Element {
  const { locale } = props;
  const saved = useButtonFeedback(() => new Promise((resolve) => window.setTimeout(resolve, 400)));
  const failed = useButtonFeedback(() => new Promise((_, reject) => window.setTimeout(() => reject(new Error('sample')), 400)));
  const confirmation = useConfirm();
  const [answer, setAnswer] = useState<'gallery.confirm.none' | 'gallery.confirm.confirmed' | 'gallery.confirm.cancelled'>('gallery.confirm.none');
  const [name, setName] = useState('');
  const [enabled, setEnabled] = useState(true);
  const [state, setState] = useState('ready');
  const [size, setSize] = useState<DialogSize | null>(null);
  const [section, setSection] = useState('overview');
  const [toasts, setToasts] = useState(0);
  const strip = useTabStrip({ tabs: [{ id: 'overview', label: t(locale, 'gallery.dialog.tab_overview') }, { id: 'details', label: t(locale, 'gallery.dialog.tab_details') }], active: section, onChange: setSection, label: t(locale, 'gallery.dialog.tabs') });
  const remove = async (): Promise<void> => {
    const confirmed = await confirmation.ask({ title: t(locale, 'gallery.confirm.title'), body: t(locale, 'gallery.confirm.body'), confirmLabel: actionVerb(locale, 'remove'), cancelLabel: actionVerb(locale, 'cancel'), closeLabel: t(locale, 'common.close'), testId: 'gallery-confirm' });
    setAnswer(confirmed ? 'gallery.confirm.confirmed' : 'gallery.confirm.cancelled');
  };
  const toast = (progress: boolean): void => {
    const index = toasts + 1;
    setToasts(index);
    notify({ key: `gallery-${index}`, title: t(locale, 'gallery.notices.toast_title', { index: String(index) }), body: t(locale, 'gallery.notices.info_body'), tone: progress ? 'info' : 'success', progress: progress ? 'indeterminate' : undefined, duration: progress ? null : 8 });
  };
  const sampleBody = <>
    <p data-testid="gallery-dialog-sample-body">{t(locale, 'gallery.dialog.body')}</p>
    {section === 'details' ? Array.from({ length: 24 }, (_, index) => <p key={index}>{t(locale, 'gallery.dialog.details', { index: String(index + 1) })}</p>) : null}
  </>;
  const sampleFooter = (close: () => void): React.JSX.Element => <><ActionButton verb="cancel" locale={locale} onClick={close} /><Button tone="primary" onClick={close}>{t(locale, 'gallery.buttons.feedback')}</Button></>;
  return (
    <div className="gallery-grid">
      <Card>
        <h2>{t(locale, 'gallery.controls.title')}</h2>
        <div className="control-row"><Button tone="primary">{t(locale, 'gallery.controls.primary')}</Button><Button>{t(locale, 'gallery.controls.secondary')}</Button><Button tone="danger">{t(locale, 'gallery.controls.danger')}</Button><Button busy>{t(locale, 'gallery.controls.busy')}</Button></div>
        <div className="control-row"><Button tone="ghost">{t(locale, 'gallery.buttons.ghost')}</Button><Button disabled>{t(locale, 'gallery.buttons.disabled')}</Button><Button feedback={saved.feedback} feedbackLabel={t(locale, 'feedback.success')} onClick={saved.run} data-testid="gallery-feedback-success">{t(locale, 'gallery.buttons.feedback')}</Button><Button feedback={failed.feedback} feedbackLabel={t(locale, 'feedback.error')} onClick={failed.run} data-testid="gallery-feedback-error">{t(locale, 'gallery.buttons.feedback_fail')}</Button><IconButton label={t(locale, 'header.more')} icon="more" /><IconButton label={t(locale, 'common.delete')} icon="trash" tone="danger" /><IconButton label={t(locale, 'common.send')} icon="send" tone="primary" /></div>
        <p className="sample-label">{t(locale, 'gallery.buttons.verbs')}</p>
        <div className="control-row"><ActionButton verb="stop" locale={locale} /><ActionButton verb="delete" locale={locale} /><ActionButton verb="remove" locale={locale} onClick={() => { void remove(); }} data-testid="gallery-confirm-open" /><ActionButton verb="disconnect" locale={locale} /><ActionButton verb="cancel" locale={locale} /></div>
        <p data-testid="gallery-confirm-result">{t(locale, 'gallery.confirm.result', { answer: t(locale, answer) })}</p>
        <Field label={t(locale, 'gallery.field.repo')} value={props.value} onChange={props.onValueChange} error={t(locale, 'gallery.field.repo_error')} hint={t(locale, 'gallery.field.repo_hint')} testId="gallery-field" />
        <Field label={t(locale, 'gallery.field.disabled')} value="mlx-community" disabled />
        <Toggle label={t(locale, 'gallery.toggle')} checked={enabled} onChange={setEnabled} />
        <FilterChips label={t(locale, 'gallery.data.status')} value={state} onChange={setState} chips={[{ value: 'ready', label: t(locale, 'models.status.ready'), count: '2' }, { value: 'unloaded', label: t(locale, 'models.status.unloaded'), count: '7' }]} testId="gallery-chips" />
        {/* Side by side, a field and a select share height, border and baseline (tests/look.spec.ts measures this row). */}
        <div className="gallery-field-row">
        <Field label={t(locale, 'gallery.field.empty')} value={name} onChange={setName} placeholder={t(locale, 'gallery.field.placeholder')} testId="gallery-field-plain" />
        <Select locale={locale} label={t(locale, 'gallery.select.native')} value={props.selectValue} onChange={props.onSelectChange} options={[{ value: 'ready', label: t(locale, 'models.status.ready') }, { value: 'unloaded', label: t(locale, 'models.status.unloaded') }]} />
        </div>
      </Card>
      <Card>
        <h2>{t(locale, 'gallery.overlays.title')}</h2>
        <p>{t(locale, 'gallery.long_cjk')}</p>
        <div className="control-row"><Tooltip content={t(locale, 'gallery.tooltip')}><Button>{t(locale, 'gallery.hover_focus')}</Button></Tooltip><Button tone="primary" onClick={props.onOpenDialog}>{t(locale, 'gallery.dialog.open')}</Button></div>
        <p className="sample-label">{t(locale, 'gallery.dialog.sizes')}</p>
        <div className="control-row">{DIALOG_SIZES.map((item) => <Button key={item} onClick={() => { setSection('overview'); setSize(item); }} data-testid={`gallery-dialog-${item}`}>{t(locale, `gallery.dialog.${item}`)}</Button>)}</div>
        <Dialog open={size !== null} size={size ?? 'medium'} title={t(locale, 'gallery.dialog.sample_title')} onClose={() => setSize(null)} testId="gallery-sized-dialog" closeLabel={t(locale, 'common.close')} tabs={strip} footer={sampleFooter(() => setSize(null))}>{sampleBody}</Dialog>
        <h2>{t(locale, 'gallery.notices.title')}</h2>
        <div className="gallery-notices">
          <NoticeBanner tone="info" title={t(locale, 'gallery.notices.info')} body={t(locale, 'gallery.notices.info_body')} action={<Button>{t(locale, 'common.reload')}</Button>} testId="gallery-notice-info" />
          <NoticeBanner tone="warning" title={t(locale, 'gallery.notices.warning')} body={t(locale, 'gallery.notices.warning_body')} testId="gallery-notice-warning" />
          <NoticeBanner tone="success" title={t(locale, 'gallery.notices.success')} body={t(locale, 'gallery.notices.success_body')} testId="gallery-notice-success" />
          <ErrorBanner title={t(locale, 'gallery.states.load_failed')} body={t(locale, 'gallery.states.load_failed_body')} action={<Button>{t(locale, 'common.retry')}</Button>} testId="gallery-inline-error" />
        </div>
        <div className="control-row"><Button onClick={() => toast(false)} data-testid="gallery-toast">{t(locale, 'gallery.notices.toast')}</Button><Button onClick={() => toast(true)} data-testid="gallery-toast-progress">{t(locale, 'gallery.notices.toast_progress')}</Button></div>
      </Card>
      {confirmation.dialog}
    </div>
  );
}

function StatePanel(props: { locale: Locale }): React.JSX.Element {
  return (
    <div className="gallery-grid">
      <LoginView sample title={t(props.locale, 'login.title')} tokenLabel={t(props.locale, 'login.token.label')} tokenHelp={t(props.locale, 'login.token.help')} showTokenLabel={t(props.locale, 'login.token.show')} hideTokenLabel={t(props.locale, 'login.token.hide')} submitLabel={t(props.locale, 'login.submit')} logoutLabel={t(props.locale, 'login.logout')} onSubmit={() => undefined} onLogout={() => undefined} testId="gallery-login" />
      <SchemaMismatchView title={t(props.locale, 'state.schema_mismatch.title')} body={t(props.locale, 'state.schema_mismatch.body')} actionLabel={t(props.locale, 'common.reload')} onRecover={() => undefined} />
      <EmptyState title={t(props.locale, 'models.empty.title')} body={t(props.locale, 'models.empty.body')} action={<Button tone="primary">{t(props.locale, 'common.add_model')}</Button>} testId="gallery-empty" />
      <ErrorBanner tone="warning" title={t(props.locale, 'gallery.states.load_failed')} body={t(props.locale, 'gallery.states.load_failed_body')} action={<Button>{t(props.locale, 'common.retry')}</Button>} />
      <div className="gallery-progress-samples">
      <ProgressBar label={t(props.locale, 'gallery.download')} detail={t(props.locale, 'activity.progress.indeterminate', { bytes: formatBytes(64 * 1024 * 1024, props.locale) })} />
      <ProgressBar label={t(props.locale, 'gallery.progress.measured')} value={37} />
      </div>
      <List label={t(props.locale, 'gallery.lifecycle.samples')}><ListRow label={<StatusBadge state="loading">{t(props.locale, 'models.status.loading')}</StatusBadge>} /><ListRow label={<StatusBadge state="draining">{t(props.locale, 'models.status.draining')}</StatusBadge>} /><ListRow label={<StatusBadge state="unloading">{t(props.locale, 'models.status.unloading')}</StatusBadge>} /></List>
      {/* A loading StatCard sizes its value and hint skeletons through CSSOM; the CSP spec checks them here. */}
      <StatCard label={t(props.locale, 'activity.runtime')} value="" hint=" " loading testId="gallery-stat-loading" />
      <LoadingStatus label={t(props.locale, 'activity.waiting')} rows={2} />
    </div>
  );
}

type RateRow = { name: string; state: 'ready' | 'unloaded'; rate: number | null };
type SampleRow = { id: string; name: string; state: 'ready' | 'unloaded'; updated: number };
const SAMPLE_ROWS: SampleRow[] = [
  { id: 'a', name: 'Meta-Llama-3.1-8B-Instruct-4bit', state: 'ready', updated: SAMPLE_INSTANT - 5 * 60_000 },
  { id: 'b', name: 'granite-4.0-h-tiny-4bit', state: 'unloaded', updated: SAMPLE_INSTANT - 26 * 3_600_000 },
];

function DataPanel(props: { locale: Locale }): React.JSX.Element {
  const { locale } = props;
  const columns: DataTableColumn<SampleRow>[] = [
    { id: 'name', header: t(locale, 'gallery.data.name'), render: (row) => <span className="truncate" title={row.name}>{row.name}</span> },
    { id: 'state', header: t(locale, 'gallery.data.status'), render: (row) => <StatusBadge state={row.state}>{t(locale, row.state === 'ready' ? 'models.status.ready' : 'models.status.unloaded')}</StatusBadge> },
    { id: 'updated', header: t(locale, 'gallery.figures.relative'), render: (row) => <Timestamp value={row.updated} now={SAMPLE_INSTANT} locale={locale} /> },
  ];
  const rateColumns: DataTableColumn<RateRow>[] = [
    { id: 'name', header: t(locale, 'gallery.data.name'), render: (row) => <span className="truncate" title={row.name}>{row.name}</span> },
    { id: 'state', header: t(locale, 'gallery.data.status'), render: (row) => <StatusBadge state={row.state}>{t(locale, row.state === 'ready' ? 'models.status.ready' : 'models.status.unloaded')}</StatusBadge> },
    { id: 'rate', header: t(locale, 'gallery.data.rate'), render: (row) => formatTokensPerSecond(row.rate, locale) },
  ];
  return (
    <div className="gallery-grid dense-gallery">
      <Card className="table-card" role="region" tabIndex={0} ariaLabel={t(locale, 'gallery.sample.caption')}>
        <h2>{t(locale, 'gallery.data.title')}</h2>
        <DataTable<RateRow> rows={[{ name: t(locale, 'models.long_name'), state: 'ready', rate: 39.4 }, { name: 'granite-4.0-h-tiny-4bit', state: 'unloaded', rate: null }]} columns={rateColumns} getRowKey={(row) => row.name} ariaLabel={t(locale, 'gallery.sample.caption')} />
      </Card>
      <Card><h2>{t(locale, 'gallery.sample.label')}</h2><p>{t(locale, 'models.unsupported.reason')}</p><StatusBadge state="failed">{t(locale, 'models.status.failed')}</StatusBadge><hr /><p>{t(locale, 'gallery.sample.reasoning_body')}</p><code>{t(locale, 'gallery.sample.tool_preview')}</code></Card>
      <Card className="gallery-figures">
        <h2>{t(locale, 'gallery.figures.title')}</h2>
        <StatSummary label={t(locale, 'gallery.figures.summary_label')} testId="gallery-stat-summary" items={[{ value: '12', label: t(locale, 'gallery.figures.summary_models') }, { value: '2', label: t(locale, 'gallery.figures.summary_running') }, { value: '1', label: t(locale, 'gallery.figures.summary_failed') }]} />
        <StatCardRow label={t(locale, 'gallery.figures.cards_label')} testId="gallery-stat-row">
          <StatCard label={t(locale, 'activity.metric.active_requests')} {...splitUnit(t(locale, 'activity.unit.requests', { value: '3' }))} hint={<Timestamp value={SAMPLE_INSTANT - 5 * 60_000} now={SAMPLE_INSTANT} locale={locale} />} />
          <StatCard label={t(locale, 'activity.metric.decode_rate')} {...splitUnit(formatTokensPerSecond(39.4, locale))} hint={<Timestamp value={SAMPLE_INSTANT} locale={locale} form="exact" />} />
        </StatCardRow>
        <p className="gallery-count">{t(locale, 'gallery.figures.count')} <CountBadge count={12} label={t(locale, 'gallery.figures.count_label', { count: '12' })} testId="gallery-count-inline" /> <CountBadge count={128} label={t(locale, 'gallery.figures.count_label', { count: '128' })} /> <CountBadge count={3} label={t(locale, 'gallery.figures.count_label', { count: '3' })}><IconButton label={t(locale, 'nav.chat')} icon="chat" /></CountBadge></p>
        <p className="gallery-badges"><Badge>{t(locale, 'gallery.data.status')}</Badge> <Badge tone="accent">{t(locale, 'gallery.data.rate')}</Badge> <Badge tone="warning">{t(locale, 'gallery.sample.label')}</Badge></p>
        <p>{t(locale, 'gallery.figures.relative')}: <Timestamp value={SAMPLE_INSTANT - 26 * 3_600_000} now={SAMPLE_INSTANT} locale={locale} testId="gallery-time-relative" /></p>
        <p>{t(locale, 'gallery.figures.exact')}: <Timestamp value={SAMPLE_INSTANT} locale={locale} form="exact" testId="gallery-time-exact" /></p>
      </Card>
      <Card className="gallery-typed-table">
        <h2>{t(locale, 'gallery.figures.rows')}</h2>
        <DataTable<SampleRow> rows={SAMPLE_ROWS} columns={columns} getRowKey={(row) => row.id} ariaLabel={t(locale, 'gallery.figures.rows')} testId="gallery-typed-table" />
      </Card>
    </div>
  );
}
