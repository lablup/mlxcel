// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Browser-session request defaults: choosing is saving. Each field saves as soon as it holds a
// valid value (blank inherits); a value outside its range is not saved, keeps its text and says
// so, while the "Next request" hint keeps naming the value still in use.
import React, { useEffect, useState } from 'react';
import { Button, useConfirm } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { describeEffectiveParameter, INTEGER_GENERATION_FIELDS, resolveEffectiveParameter, validateGenerationDefaults, type GenerationField } from './generation-defaults';
import { useGenerationDefaults } from './generation-preferences';
import { recordServerSettings, useServerGenerationDefaults } from './server-defaults';
import { HelpTip, NumberField, settingLabel } from './setting-control';
import { LEVEL_TITLE, REQUEST_ADVANCED_FIELDS, REQUEST_MAIN_FIELDS } from './settings-index';
import { ActionRow, DrillRow, LevelHeader, SettingRow, SettingsSection, useSettingsLevel } from './settings-layout';
import { useSettingsTarget, type SettingsTarget } from './settings-target';

type ServerRead = 'idle' | 'loading' | 'ready' | 'failed';

/** Reads the selected ready model's /settings once per model revision, so each field can name its server default. */
function useServerDefaultsRead(target: SettingsTarget): { state: ServerRead; model: string | null; reason: 'offline' | 'none' | 'disabled' | null } {
  const { actions, readyId, scope, liveEnabled } = target;
  const [state, setState] = useState<ServerRead>('idle');
  useEffect(() => {
    if (readyId === null || scope === null || !liveEnabled) { setState('idle'); return undefined; }
    const controller = new AbortController();
    setState('loading');
    void actions.getSettings(readyId, controller.signal).then((response) => {
      if (controller.signal.aborted) return;
      recordServerSettings(scope, response);
      setState('ready');
    }).catch(() => { if (!controller.signal.aborted) setState('failed'); });
    return () => controller.abort();
  // The scope object is rebuilt on every render; its fields are the real dependency.
  }, [actions, readyId, scope?.instance, scope?.revision, liveEnabled]);
  const reason = !target.connected ? 'offline' : readyId === null ? 'none' : !liveEnabled ? 'disabled' : null;
  return { state, model: target.selected?.identity.display_name ?? null, reason };
}

const without = (record: Readonly<Record<string, string>>, name: string): Record<string, string> => Object.fromEntries(Object.entries(record).filter(([key]) => key !== name));

export function GenerationSettings({ locale }: { locale: Locale }): React.JSX.Element {
  const { defaults, setDefaults, reset } = useGenerationDefaults();
  const target = useSettingsTarget();
  const server = useServerGenerationDefaults(target.scope);
  const read = useServerDefaultsRead(target);
  const { level } = useSettingsLevel();
  const advanced = level === 'requests.advanced';
  const confirm = useConfirm();
  const [text, setText] = useState<Record<string, string>>(() => Object.fromEntries(Object.entries(defaults).map(([key, value]) => [key, String(value)])));
  const [errors, setErrors] = useState<Record<string, string>>({});
  const commit = (name: GenerationField, raw: string): void => {
    setText((old) => ({ ...old, [name]: raw }));
    const rest = Object.fromEntries(Object.entries(defaults).filter(([key]) => key !== name));
    try {
      setDefaults(validateGenerationDefaults(raw.trim() === '' ? rest : { ...rest, [name]: Number(raw) }));
      setErrors((old) => without(old, name));
    } catch { setErrors((old) => ({ ...old, [name]: t(locale, 'settings.requests.not_saved') })); }
  };
  const resetAll = async (): Promise<void> => {
    if (!await confirm.ask({ title: t(locale, 'settings.generation.reset.title'), body: t(locale, 'settings.generation.reset.body'), confirmLabel: t(locale, 'settings.generation.reset.confirm'), cancelLabel: t(locale, 'common.cancel'), closeLabel: t(locale, 'common.close'), tone: 'primary', testId: 'settings-generation-reset' })) return;
    reset(); setText({}); setErrors({});
  };
  const model = read.model ?? '';
  const status = read.reason === 'offline' ? t(locale, 'settings.requests.server_offline') : read.reason === 'none' ? t(locale, 'settings.requests.server_none') : read.reason === 'disabled' ? t(locale, 'settings.requests.server_disabled') : read.state === 'failed' ? t(locale, 'settings.requests.server_failed', { model }) : read.state === 'ready' ? t(locale, 'settings.requests.server_from', { model }) : t(locale, 'settings.requests.server_loading', { model });
  const row = (name: GenerationField, hidden: boolean): React.JSX.Element => {
    const resolved = resolveEffectiveParameter(name, undefined, defaults[name], server?.[name]);
    const { label } = settingLabel(locale, `default_${name}`);
    // While no server default can be read, the status line above says so once for every field.
    const next = resolved.source === 'unknown' && read.state !== 'ready' ? null : t(locale, 'settings.requests.effective', { value: describeEffectiveParameter(locale, resolved, name) });
    return (
      <SettingRow key={name} anchor={`requests.${name}`} hidden={hidden}>
        <NumberField label={label} value={text[name] ?? ''} step={INTEGER_GENERATION_FIELDS.has(name) ? '1' : 'any'} min={0} onChange={(value) => commit(name, value)} hint={next === null ? name : `${name} · ${next}`} error={errors[name]} testId={`settings-request-${name}`} />
      </SettingRow>
    );
  };
  const advancedTitle = t(locale, LEVEL_TITLE['requests.advanced']);
  return (
    <div className="screen-stack settings-sections">
      <LevelHeader locale={locale} parent={t(locale, 'settings.section.requests')} title={advancedTitle} hidden={!advanced} />
      <SettingsSection title={t(locale, 'settings.generation.title')} help={<HelpTip label={t(locale, 'settings.help.requests')} content={t(locale, 'settings.generation.body')} />} status={<p className="settings-note" role="status" data-testid="settings-requests-server">{status}</p>} hidden={advanced}>
        {REQUEST_MAIN_FIELDS.map((name) => row(name, false))}
        <DrillRow level="requests.advanced" label={advancedTitle} description={t(locale, 'settings.level.requests_advanced.description')} />
        <ActionRow anchor="requests.reset" description={t(locale, 'settings.generation.reset.body')}><Button onClick={() => void resetAll()}>{t(locale, 'settings.generation.reset_open')}</Button></ActionRow>
      </SettingsSection>
      <div className="settings-rows settings-level-rows" hidden={!advanced}>
        {REQUEST_ADVANCED_FIELDS.map((name) => row(name, false))}
      </div>
      {confirm.dialog}
    </div>
  );
}
