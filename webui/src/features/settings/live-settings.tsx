// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Live server values keep their draft, Apply and conflict-refresh flow (#3526 decision 9): they
// change shared server state another client may be editing, so choosing is not saving here.
// Sampling rows sit on the top level; DRY, Diffusion, Template and Other are one level in. The
// draft, its pending count, Apply and the result notice stay above the level switch, so a level
// shows what Apply will send from every group.
import React, { useEffect, useRef, useState } from 'react';
import { Button, ErrorBanner, useConfirm } from '../../design-system/primitives';
import { formatSettingValue, parseSettingInput, settingInput, type SettingSpec, type SettingsResponse } from '../../api/settings';
import { useWebUiActions } from '../../state';
import { t, type Locale } from '../../i18n/catalog';
import { recordServerSettings, type ServerDefaultsScope } from './server-defaults';
import { HelpTip, SettingControl } from './setting-control';
import { GROUP_LABEL, groupLiveSettings } from './live-settings-groups';
import { LIVE_GROUP_LEVEL } from './settings-index';
import { DrillRow, SettingRow, SettingsSection, useSettingsLevel } from './settings-layout';

export { groupLiveSettings, liveSettingGroup, type LiveSettingGroup } from './live-settings-groups';

/** Reset stages a startup default as display text when that text still reads back as the same value, else as exact JSON. */
export function stagedDefault(spec: SettingSpec): string {
  if (spec.default === null) return 'null';
  const shown = formatSettingValue(spec, spec.default);
  if (typeof spec.default !== 'number') return shown;
  return Math.fround(Number(shown)) === Math.fround(spec.default) ? shown : settingInput(spec, spec.default);
}

// Only the active Settings tab is mounted. An unapplied live draft survives a tab switch here, per worker and
// in memory only, so moving to the Server tab and back does not silently drop edits. It keeps the fingerprint
// it was written against: a draft restored after another client changed the settings gets the same conflict
// notice as a stale Apply, rather than a clean Apply that silently overwrites that change.
interface RetainedDraft { readonly values: Readonly<Record<string, string>>; readonly fingerprint: string | null }
// Bounded like the server-defaults record: one entry per worker left with an unapplied draft.
const MAX_RETAINED_DRAFTS = 32;
const retainedDrafts = new Map<string, RetainedDraft>();
const draftKey = (scope: ServerDefaultsScope): string => JSON.stringify([scope.instance, scope.modelId, scope.revision]);
function retainDraft(key: string, entry: RetainedDraft | null): void {
  retainedDrafts.delete(key);
  if (entry === null) return;
  retainedDrafts.set(key, entry);
  while (retainedDrafts.size > MAX_RETAINED_DRAFTS) {
    const oldest = retainedDrafts.keys().next();
    if (oldest.done) break;
    retainedDrafts.delete(oldest.value);
  }
}

/** True at most once, on the first successful read after a restore, when the settings moved since the draft was written. */
function restoredDraftConflicts(restoredFingerprint: { current: string | null }, value: SettingsResponse): boolean {
  const base = restoredFingerprint.current;
  restoredFingerprint.current = null;
  return base !== null && value.fingerprint !== base;
}

// `spec.name` is a server-provided schema key, so a name such as `__proto__` or `constructor` must not resolve
// through the prototype chain of a plain object literal. Both lookups below check `Object.hasOwn` first.
function currentValueFor(current: SettingsResponse | null, name: string): unknown {
  return current !== null && Object.hasOwn(current.current, name) ? current.current[name] ?? null : null;
}
function errorFor(errors: Readonly<Record<string, string>>, name: string): string | undefined {
  return Object.hasOwn(errors, name) ? errors[name] : undefined;
}

export function LiveSettings({ modelId, scope, locale }: { modelId: string; scope?: ServerDefaultsScope | null; locale: Locale }): React.JSX.Element {
  const actions = useWebUiActions();
  const [current, setCurrentState] = useState<SettingsResponse | null>(null);
  const retainKey = scope ? draftKey(scope) : null;
  const [restored] = useState(() => (retainKey === null ? undefined : retainedDrafts.get(retainKey)));
  const [draft, setDraft] = useState<Record<string, string>>(() => ({ ...restored?.values }));
  // The restored draft's fingerprint, until the first read compares it with the server's.
  const restoredFingerprint = useRef(restored?.fingerprint ?? null);
  const baseline = current?.fingerprint ?? restored?.fingerprint ?? null;
  useEffect(() => {
    if (retainKey === null) return;
    retainDraft(retainKey, Object.keys(draft).length > 0 ? { values: draft, fingerprint: baseline } : null);
  }, [draft, retainKey, baseline]);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const confirm = useConfirm();
  const { level } = useSettingsLevel();
  const request = useRef<AbortController | null>(null);
  const localeRef = useRef(locale); localeRef.current = locale;
  // Every read also refreshes the server defaults the Requests tab and the Chat hint resolve against.
  const setCurrent = (value: SettingsResponse): void => { setCurrentState(value); if (scope) recordServerSettings(scope, value); };
  const setCurrentRef = useRef(setCurrent); setCurrentRef.current = setCurrent;
  useEffect(() => { const controller = new AbortController(); request.current = controller; setBusy(true); void actions.getSettings(modelId, controller.signal).then((value) => {
    if (controller.signal.aborted) return;
    setCurrentRef.current(value);
    // A restored draft was written against older values when the fingerprint moved: reconfirm, as a stale Apply does.
    if (restoredDraftConflicts(restoredFingerprint, value)) setMessage(t(localeRef.current, 'settings.live.conflict'));
  }).catch(() => { if (!controller.signal.aborted) setMessage(t(localeRef.current, 'settings.live.unavailable')); }).finally(() => { if (!controller.signal.aborted) setBusy(false); }); return () => controller.abort(); }, [actions, modelId]);
  const refresh = async (): Promise<void> => {
    const controller = request.current;
    if (controller === null || controller.signal.aborted) return;
    setBusy(true);
    try { const response = await actions.getSettings(modelId, controller.signal); if (!controller.signal.aborted) { setCurrent(response); setMessage(t(localeRef.current, restoredDraftConflicts(restoredFingerprint, response) ? 'settings.live.conflict' : 'settings.live.refreshed')); } } catch { if (!controller.signal.aborted) setMessage(t(localeRef.current, 'settings.live.refresh_failed')); } finally { if (!controller.signal.aborted) setBusy(false); }
  };
  const apply = async (): Promise<void> => {
    const controller = request.current;
    if (controller === null || controller.signal.aborted) return;
    if (current === null) return;
    // Null-prototype records: a server name such as `__proto__` stays an own key of the PATCH body and of the error count.
    const values: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
    const invalid: Record<string, string> = Object.create(null) as Record<string, string>;
    for (const spec of current.schema) if (Object.hasOwn(draft, spec.name)) {
      try { values[spec.name] = parseSettingInput(spec, draft[spec.name]); } catch (error) { invalid[spec.name] = error instanceof Error ? error.message : t(locale, 'settings.live.invalid_value'); }
    }
    setErrors(invalid);
    // The invalid row may sit on a level that is not shown, so say why nothing was sent.
    const invalidCount = Object.keys(invalid).length;
    if (invalidCount > 0) { setMessage(t(localeRef.current, 'settings.live.invalid_draft', { count: String(invalidCount) })); return; }
    setBusy(true);
    try {
      const fresh = await actions.getSettings(modelId, controller.signal);
      if (controller.signal.aborted) return;
      if (fresh.fingerprint !== current.fingerprint) { setCurrent(fresh); setMessage(t(localeRef.current, 'settings.live.conflict')); return; }
      const result = await actions.patchSettings(modelId, values, controller.signal);
      if (controller.signal.aborted) return;
      setErrors(Object.fromEntries(result.rejected.map((entry) => [entry.name, entry.reason])));
      setDraft((old) => Object.fromEntries(Object.entries(old).filter(([name]) => !Object.hasOwn(result.applied, name))));
      setMessage(result.rejected.length > 0 ? t(localeRef.current, 'settings.live.partial', { applied: String(Object.keys(result.applied).length), rejected: String(result.rejected.length) }) : t(localeRef.current, 'settings.live.applied'));
      const effective = await actions.getSettings(modelId, controller.signal);
      if (!controller.signal.aborted) setCurrent(effective);
    } catch { if (!controller.signal.aborted) setMessage(t(localeRef.current, 'settings.live.unknown_outcome')); } finally { if (!controller.signal.aborted) setBusy(false); }
  };
  const edit = (name: string, value: string | undefined): void => setDraft((old) => value !== undefined ? { ...old, [name]: value } : Object.fromEntries(Object.entries(old).filter(([key]) => key !== name)));
  const mutable = current?.schema.filter((spec) => spec.mutable) ?? [];
  const pending = Object.keys(draft).length;
  const reset = async (): Promise<void> => {
    if (!await confirm.ask({ title: t(locale, 'settings.live.reset.title'), body: t(locale, 'settings.live.reset.body'), confirmLabel: t(locale, 'settings.live.reset.confirm'), cancelLabel: t(locale, 'common.cancel'), closeLabel: t(locale, 'common.close'), tone: 'primary', testId: 'settings-live-reset' })) return;
    if (current !== null) setDraft(Object.fromEntries(current.schema.filter((spec) => spec.mutable).map((spec) => [spec.name, stagedDefault(spec)])));
    setErrors({});
  };
  const row = (spec: SettingSpec, hidden: boolean): React.JSX.Element => (
    <SettingRow key={spec.name} anchor={`live.${spec.name}`} hidden={hidden} wide={/^(array|object)/.test(spec.type)}>
      <SettingControl spec={spec} value={currentValueFor(current, spec.name)} draft={Object.hasOwn(draft, spec.name) ? draft[spec.name] : undefined} onChange={(value) => edit(spec.name, value)} error={errorFor(errors, spec.name)} disabled={busy} locale={locale} />
    </SettingRow>
  );
  return (
    <SettingsSection
      className="settings-live"
      title={t(locale, 'settings.live.title')}
      help={<HelpTip label={t(locale, 'settings.help.live')} content={t(locale, 'settings.live.body')} />}
      actions={<><Button onClick={() => void refresh()} disabled={busy}>{t(locale, 'settings.live.refresh')}</Button><Button tone="primary" onClick={() => void apply()} disabled={busy || pending === 0}>{t(locale, 'settings.live.apply')}</Button><Button onClick={() => void reset()} disabled={busy || current === null}>{t(locale, 'settings.live.reset_open')}</Button></>}
      status={<>
        {pending > 0 ? <p className="settings-note" role="status" data-testid="settings-live-pending">{t(locale, 'settings.live.pending', { count: String(pending) })}</p> : null}
        {message ? <ErrorBanner tone="warning" title={t(locale, 'settings.live.result_title')} body={message} testId="settings-live-result" /> : null}
      </>}
    >
      {groupLiveSettings(mutable).map(({ group, specs }) => {
        if (group === 'sampling') return specs.map((spec) => row(spec, level !== null));
        const groupLevel = LIVE_GROUP_LEVEL[group];
        const changed = specs.filter((spec) => Object.hasOwn(draft, spec.name)).length;
        // A rejected or invalid value inside a closed level is named on the row that opens it.
        const invalid = specs.filter((spec) => errorFor(errors, spec.name) !== undefined).length;
        const description = [t(locale, 'settings.live.group.count', { count: String(specs.length) }), changed > 0 ? t(locale, 'settings.live.group.changed', { count: String(changed) }) : null, invalid > 0 ? t(locale, 'settings.live.group.invalid', { count: String(invalid) }) : null].filter(Boolean).join(' · ');
        return (
          <React.Fragment key={group}>
            <DrillRow level={groupLevel} label={t(locale, GROUP_LABEL[group])} description={description} hidden={level !== null} />
            {specs.map((spec) => row(spec, level !== groupLevel))}
          </React.Fragment>
        );
      })}
      {confirm.dialog}
    </SettingsSection>
  );
}
