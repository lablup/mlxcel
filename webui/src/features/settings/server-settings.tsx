// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The Model and Server tabs. Model: the selection, the next-run profile, then the live values of
// a Ready model (draft and Apply). Server: read-only facts, one per row, with the restart note;
// the geometry, values under internal names and the read-only reasons sit one level in.
import { ContextCheck } from './context-check';
import React, { useEffect, useState } from 'react';
import { t, type Locale } from '../../i18n/catalog';
import { lifecycleLabel } from '../../provider-surfaces';
import { ErrorBanner, Select } from '../../design-system/primitives';
import { type ModelProps, type SettingSpec, type SettingsResponse } from '../../api/settings';
import { LiveSettings } from './live-settings';
import { ProfileSettings } from './profile-settings';
import { recordServerSettings } from './server-defaults';
import { HelpTip, startupLabel } from './setting-control';
import { useSettingsTarget, type SettingsTarget } from './settings-target';
import { LEVEL_TITLE } from './settings-index';
import { DrillRow, LevelHeader, rowAnchorId, SettingRow, SettingsSection, useSettingsLevel, type SettingsLevel } from './settings-layout';
import { formatNumber } from '../../design-system/format';
import { containsRecord, hasUnknownSpelling, plainValueText, settingNumberText, startupStringText, type ValuePath } from './value-text';

/** The app-wide model selection, scoped here to what Settings observes. Selecting never loads. */
function ModelSelector({ locale, target }: { locale: Locale; target: SettingsTarget }): React.JSX.Element {
  const { snapshot, actions } = target;
  return <Select locale={locale} label={t(locale, 'settings.server.model')} value={snapshot.selectedModelId ?? ''} options={[...(snapshot.selectedModelId === null ? [{ value: '', label: t(locale, 'settings.server.model.none') }] : []), ...snapshot.catalog.map((entry) => ({ value: entry.identity.id, label: `${entry.identity.display_name} · ${lifecycleLabel(locale, entry.lifecycle.state)}` }))]} onChange={(value) => actions.selectModel(value === '' ? null : value)} testId="settings-model-selector" />;
}

const unavailable = (locale: Locale): React.JSX.Element => <ErrorBanner tone="warning" title={t(locale, 'settings.server.unavailable.title')} body={t(locale, 'settings.server.unavailable.body')} />;
const noModel = (locale: Locale): React.JSX.Element => <ErrorBanner tone="info" title={t(locale, 'settings.server.no_model.title')} body={t(locale, 'settings.server.no_model.body')} />;
const liveDisabled = (locale: Locale): React.JSX.Element => <ErrorBanner tone="info" title={t(locale, 'settings.server.live_disabled.title')} body={t(locale, 'settings.server.live_disabled.body')} />;

/** Model tab: the selection, the next-run profile, then the live mutable values of a Ready model. */
export function ModelSettings({ locale }: { locale: Locale }): React.JSX.Element {
  const target = useSettingsTarget();
  const { level } = useSettingsLevel();
  const liveLevel: SettingsLevel | null = level !== null && level.startsWith('model.live.') ? level : null;
  if (!target.signedIn) return <div className="screen-stack settings-sections">{unavailable(locale)}</div>;
  const { selected, readyId, scope } = target;
  // Positions stay fixed whatever the connection does, so the selector and the profile survive a stale blip.
  return (
    <div className="screen-stack settings-sections">
      <LevelHeader locale={locale} parent={t(locale, 'settings.section.model')} title={liveLevel === null ? '' : t(locale, LEVEL_TITLE[liveLevel])} hidden={liveLevel === null} />
      <div className="settings-rows" hidden={liveLevel !== null}><SettingRow anchor="model.selector"><ModelSelector locale={locale} target={target} /></SettingRow></div>
      <div className="settings-level-host" hidden={liveLevel !== null}><ProfileSettings key={selected?.identity.id ?? 'reusable'} model={selected} locale={locale} single={target.single} /></div>
      {!target.connected ? unavailable(locale) : readyId === null ? noModel(locale) : target.liveEnabled ? <LiveSettings key={readyId} modelId={readyId} scope={scope} locale={locale} /> : liveDisabled(locale)}
    </div>
  );
}

const isRecord = (value: unknown): value is Readonly<Record<string, unknown>> => typeof value === 'object' && value !== null && !Array.isArray(value);
/** A value shown as sub-rows spanning the whole row: a record, or a list holding records. */
const isStructured = (value: unknown): boolean => isRecord(value) || Array.isArray(value) && value.some(isRecord);

/**
 * A startup value as display text (#2419): sub-rows for a record or a list holding records,
 * otherwise one line with yes or no for a boolean, the catalog label of an enum spelling, and a
 * plain list joined by commas (empty reads as unset).
 */
function nestedValue(locale: Locale, value: unknown, path: ValuePath): React.ReactNode {
  if (isRecord(value)) return <StartupSubValues locale={locale} value={value} path={path} />;
  if (Array.isArray(value) && value.some(containsRecord)) return value.map((item, index) => <React.Fragment key={index}>{nestedValue(locale, item, path)}</React.Fragment>);
  return plainValueText(locale, value, path);
}

/** A row's catalog label, or `null` (the row moves into the raw-name disclosure) when it has none or its value is a spelling the catalog has no label for. */
const rowLabel = (locale: Locale, path: readonly string[], value: unknown): string | null => hasUnknownSpelling(value, path) ? null : startupLabel(locale, path);

/**
 * Values the catalog has no label for (a field or sub-field newer than this UI), under their raw
 * names. Internal identifiers are not user copy, so they appear only inside this disclosure (#2334).
 */
function RawValues({ locale, rows }: { locale: Locale; rows: readonly (readonly [string, unknown, React.ReactNode])[] }): React.JSX.Element {
  return (
    <details className="settings-disclosure">
      <summary>{t(locale, 'settings.server.startup.other')}</summary>
      <RawList rows={rows} />
    </details>
  );
}
function RawList({ rows }: { rows: readonly (readonly [string, unknown, React.ReactNode])[] }): React.JSX.Element {
  return <dl className="settings-values settings-keys">{rows.map(([key, value, text]) => <div key={key} className={isStructured(value) ? 'settings-value-group' : undefined}><dt>{key}</dt><dd>{text}</dd></div>)}</dl>;
}

/** A structured startup value (tensor parallel, prompt cache, CORS, ...) as labelled sub-rows rather than a JSON string. */
function StartupSubValues({ locale, value, path }: { locale: Locale; value: Readonly<Record<string, unknown>>; path: ValuePath }): React.JSX.Element {
  const rows = Object.entries(value).map(([key, item]) => ({ key, item, label: path === null ? key : rowLabel(locale, [...path, key], item), childPath: path === null ? null : [...path, key] }));
  const labelled = rows.filter((row) => row.label !== null);
  const raw = rows.filter((row) => row.label === null);
  return (
    <>
      {labelled.length > 0 ? <dl className="settings-subvalues">{labelled.map(({ key, item, label, childPath }) => <div key={key} data-setting={key}><dt>{label}</dt><dd>{nestedValue(locale, item, childPath)}</dd></div>)}</dl> : null}
      {raw.length > 0 ? <RawValues locale={locale} rows={raw.map(({ key, item }) => [key, item, nestedValue(locale, item, null)] as const)} /> : null}
    </>
  );
}

/** Startup values as text, one per row: a disabled input per value would make the tab several screens tall. */
function StartupValues({ locale, specs, current, details }: { locale: Locale; specs: readonly SettingSpec[]; current: Readonly<Record<string, unknown>>; details: boolean }): React.JSX.Element {
  const reasons = new Map<string, string[]>();
  for (const spec of specs) {
    const reason = spec.reason ?? spec.help;
    const label = startupLabel(locale, [spec.name]);
    reasons.set(reason, [...reasons.get(reason) ?? [], label === null ? spec.name : `${label} (${spec.name})`]);
  }
  const valueOf = (spec: SettingSpec): unknown => Object.hasOwn(current, spec.name) ? current[spec.name] : spec.default;
  // A number has its own text (settingNumberText); every other value is display text,
  // never formatSettingValue's wire spelling, which prints `true` and lists as JSON.
  const text = (spec: SettingSpec, value: unknown, path: ValuePath): React.ReactNode => typeof value === 'number' ? settingNumberText(locale, spec, value) : nestedValue(locale, value, path);
  const rows = specs.map((spec) => { const value = valueOf(spec); return { spec, value, label: rowLabel(locale, [spec.name], value) }; });
  const raw = rows.filter((row) => row.label === null);
  return (
    <>
      <SettingsSection title={t(locale, 'settings.live.startup')} hidden={details}>
        <dl className="settings-values" data-testid="settings-startup-values">
          {rows.filter((row) => row.label !== null).map(({ spec, value, label }) => <div key={spec.name} id={rowAnchorId(`startup.${spec.name}`)} data-setting-row={`startup.${spec.name}`} data-setting={spec.name} className={isStructured(value) ? 'settings-value-group' : undefined}><dt>{label}</dt><dd>{text(spec, value, [spec.name])}</dd></div>)}
        </dl>
      </SettingsSection>
      {raw.length > 0 ? (
        <SettingsSection title={t(locale, 'settings.server.startup.other')} hidden={!details} testId="settings-startup-other">
          <SettingRow anchor="server.other" wide><RawList rows={raw.map(({ spec, value }) => [spec.name, value, text(spec, value, null)] as const)} /></SettingRow>
        </SettingsSection>
      ) : null}
      {/* Server reason strings are internal wording, kept one level in. */}
      <SettingsSection title={t(locale, 'settings.server.startup.reasons')} hidden={!details}>
        <SettingRow anchor="server.reasons" wide><dl className="settings-reasons">{[...reasons].map(([reason, names]) => <div key={reason}><dt>{reason}</dt><dd>{names.join(', ')}</dd></div>)}</dl></SettingRow>
      </SettingsSection>
    </>
  );
}

/** A read-only fact as a row: its name on the start side, its value on the end. */
function ValueRow({ anchor, label, children, testId }: { anchor: string; label: string; children: React.ReactNode; testId?: string }): React.JSX.Element {
  return <div id={rowAnchorId(anchor)} data-setting-row={anchor}><dt>{label}</dt><dd data-testid={testId}>{children}</dd></div>;
}

/** Server tab: read-only facts about the selected Ready model's server. */
export function ServerSettings({ locale }: { locale: Locale }): React.JSX.Element {
  const target = useSettingsTarget();
  const { actions, readyId, scope, selected, liveEnabled } = target;
  const [props, setProps] = useState<ModelProps | null>(null);
  const [propsFailed, setPropsFailed] = useState(false);
  const [startup, setStartup] = useState<SettingsResponse | null>(null);
  const [startupFailed, setStartupFailed] = useState(false);
  useEffect(() => {
    setProps(null); setPropsFailed(false);
    if (readyId === null) return;
    const controller = new AbortController();
    void actions.getModelProps(readyId, controller.signal).then((value) => { if (!controller.signal.aborted) setProps(value); }).catch(() => { if (!controller.signal.aborted) setPropsFailed(true); });
    return () => controller.abort();
  }, [actions, readyId, selected?.identity.revision]);
  useEffect(() => {
    setStartup(null); setStartupFailed(false);
    if (readyId === null || !liveEnabled) return;
    const controller = new AbortController();
    void actions.getSettings(readyId, controller.signal).then((value) => {
      if (controller.signal.aborted) return;
      setStartup(value);
      if (scope !== null) recordServerSettings(scope, value);
    }).catch(() => { if (!controller.signal.aborted) setStartupFailed(true); });
    return () => controller.abort();
  // The scope object is rebuilt on every render; its fields are the real dependency.
  }, [actions, readyId, scope?.instance, scope?.revision, liveEnabled]);
  const { level } = useSettingsLevel();
  const details = level === 'server.details';
  if (!target.signedIn) return <div className="screen-stack settings-sections">{unavailable(locale)}</div>;
  const unknown = t(locale, 'settings.server.unknown');
  // /props reports the same spelling as the kv_cache_mode startup value, so it reads from the same labels.
  const kvCacheMode = props?.kvCacheMode ?? null;
  const readOnly = startup?.schema.filter((spec) => !spec.mutable) ?? [];
  const detailsTitle = t(locale, LEVEL_TITLE['server.details']);
  return (
    <div className="screen-stack settings-sections">
      <LevelHeader locale={locale} parent={t(locale, 'settings.section.server')} title={detailsTitle} hidden={!details} />
      <div className="settings-rows" hidden={details}><SettingRow anchor="server.selector"><ModelSelector locale={locale} target={target} /></SettingRow></div>
      {!target.connected ? unavailable(locale) : readyId === null ? noModel(locale) : <>
        <SettingsSection title={t(locale, 'settings.server.context.title')} help={<HelpTip label={t(locale, 'settings.help.context')} content={t(locale, 'settings.server.context.n_ctx_hint')} />} status={propsFailed ? <ErrorBanner tone="info" title={t(locale, 'settings.server.props_unavailable.title')} body={t(locale, 'settings.server.props_unavailable.body')} testId="settings-props-unavailable" /> : null} hidden={details}>
          <dl className="settings-values" data-testid="settings-context-values">
            <ValueRow anchor="server.n_ctx" label={t(locale, 'settings.server.context.n_ctx')} testId="settings-context-n-ctx">{props?.nCtx == null ? unknown : formatNumber(props.nCtx, locale)}</ValueRow>
            <ValueRow anchor="server.slots" label={t(locale, 'settings.server.context.slots')}>{props?.totalSlots == null ? unknown : formatNumber(props.totalSlots, locale)}</ValueRow>
            <ValueRow anchor="server.kv_mode" label={t(locale, 'settings.server.context.kv_mode')}>{kvCacheMode === null ? unknown : startupStringText(locale, ['kv_cache_mode'], kvCacheMode) ?? kvCacheMode}</ValueRow>
          </dl>
          <SettingRow anchor="server.context_check" wide><ContextCheck key={readyId} modelId={readyId} nCtx={props?.nCtx ?? null} locale={locale} /></SettingRow>
        </SettingsSection>
        {!liveEnabled ? (details ? null : liveDisabled(locale)) : startupFailed ? (details ? null : <ErrorBanner tone="warning" title={t(locale, 'settings.server.startup.failed')} body={t(locale, 'settings.live.unavailable')} />) : startup === null ? null : <StartupValues locale={locale} specs={readOnly} current={startup.current} details={details} />}
        <div className="settings-rows" hidden={details}><DrillRow level="server.details" label={detailsTitle} description={t(locale, 'settings.level.server_details.description')} /></div>
        <SettingsSection title={t(locale, 'settings.server.context.geometry')} hidden={!details}>
          <SettingRow anchor="server.geometry" wide>
            <p className="settings-note">{t(locale, 'settings.server.context.source')}</p>
            <code className="settings-cli">{props === null || props.geometry === null ? t(locale, 'settings.server.context.geometry_unknown') : JSON.stringify(props.geometry)}</code>
          </SettingRow>
        </SettingsSection>
      </>}
    </div>
  );
}
