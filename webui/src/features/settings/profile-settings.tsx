// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The next-run profile is browser-local, so choosing is saving: each valid field is saved as it
// changes (a saved profile is pending, never active, until an explicit run). The CLI view and the
// import and export flow open in dialogs; Reset asks through the shared confirmation.
import React, { useEffect, useRef, useState } from 'react';
import { Button, Dialog, ErrorBanner, Select, useConfirm } from '../../design-system/primitives';
import type { CatalogEntry } from '../../api/types';
import { t, type Locale } from '../../i18n/catalog';
import { KV_MODES, profileCli, useLoadProfile, validateLoadProfile } from './load-profiles';
import { HelpTip, NumberField } from './setting-control';
import { ActionRow, SettingRow, SettingsSection } from './settings-layout';

type CopyState = 'idle' | 'copied' | 'failed';
type ProfileField = 'ctx_size' | 'n_parallel' | 'kv_cache_mode';

export function ProfileSettings({ model, locale, single }: { model: CatalogEntry | null; locale: Locale; single: boolean }): React.JSX.Element {
  const store = useLoadProfile(model?.identity.id ?? null);
  const [scope, setScope] = useState<'model' | 'reusable'>(model === null ? 'reusable' : 'model');
  const scopedProfile = scope === 'reusable' ? store.reusable : store.modelProfile;
  // The typed text of each number field, so an out-of-range value stays visible while it is not saved.
  const [text, setText] = useState<Partial<Record<ProfileField, string>>>({});
  const [errors, setErrors] = useState<Partial<Record<ProfileField, string>>>({});
  const [transfer, setTransfer] = useState('');
  const [transferMessage, setTransferMessage] = useState('');
  const [dialog, setDialog] = useState<'cli' | 'transfer' | null>(null);
  const [copy, setCopy] = useState<CopyState>('idle');
  const confirm = useConfirm();
  // A profile replaced from elsewhere (scope switch, import, reset) clears the typed text; this form's own
  // save does not, so a valid edit in one field keeps another field's unsaved text and its "Not saved".
  const ownSave = useRef(false);
  useEffect(() => { if (ownSave.current) { ownSave.current = false; return; } setText({}); setErrors({}); }, [scopedProfile]);
  const failure = (error: unknown): string => error instanceof Error ? error.message : t(locale, 'settings.profile.failed');
  const save = (field: ProfileField, value: number | string | undefined, raw?: string): void => {
    if (raw !== undefined) setText((old) => ({ ...old, [field]: raw }));
    try {
      if (typeof value === 'number' && !Number.isFinite(value)) throw new Error(t(locale, 'settings.profile.not_saved'));
      store.save(validateLoadProfile({ ...scopedProfile, [field]: value }), scope);
      ownSave.current = true;
      setErrors((old) => ({ ...old, [field]: undefined }));
    } catch (error) { setErrors((old) => ({ ...old, [field]: field === 'kv_cache_mode' ? failure(error) : t(locale, 'settings.profile.not_saved') })); }
  };
  const integer = (field: 'ctx_size' | 'n_parallel') => (raw: string): void => save(field, raw.trim() === '' ? undefined : Number(raw), raw);
  const numberText = (field: 'ctx_size' | 'n_parallel'): string => text[field] ?? scopedProfile[field]?.toString() ?? '';
  const cli = profileCli(scopedProfile);
  const copyCli = async (): Promise<void> => {
    // The Clipboard API exists only in a secure context; a LAN http origin falls back to selecting the text.
    try { if (!navigator.clipboard) throw new Error('Clipboard unavailable'); await navigator.clipboard.writeText(cli); setCopy('copied'); } catch { setCopy('failed'); }
  };
  const runTransfer = (action: () => void): void => { try { action(); setTransferMessage(t(locale, 'settings.profile.saved')); } catch (error) { setTransferMessage(failure(error)); } };
  const resetProfile = async (): Promise<void> => {
    if (!await confirm.ask({ title: t(locale, 'settings.profile.reset.title'), body: t(locale, 'settings.profile.reset.body'), confirmLabel: t(locale, 'settings.profile.reset.confirm'), cancelLabel: t(locale, 'common.cancel'), closeLabel: t(locale, 'common.close'), testId: 'settings-profile-reset' })) return;
    try { store.reset(scope); } catch (error) { setErrors({ kv_cache_mode: failure(error) }); }
  };
  const close = (): void => { setDialog(null); setCopy('idle'); };
  return (
    <SettingsSection title={t(locale, 'settings.profile.title')} help={<HelpTip label={t(locale, 'settings.help.profile')} content={t(locale, 'settings.profile.body')} />} status={single ? <ErrorBanner tone="info" title={t(locale, 'settings.profile.single.title')} body={t(locale, 'settings.profile.single.body')} /> : null}>
      <SettingRow anchor="profile.scope"><Select locale={locale} label={t(locale, 'settings.profile.scope')} value={scope} onChange={(value) => setScope(value as 'model' | 'reusable')} options={[{ value: 'reusable', label: t(locale, 'settings.profile.scope.reusable') }, ...(model === null ? [] : [{ value: 'model', label: model.identity.display_name }])]} /></SettingRow>
      <SettingRow anchor="profile.ctx_size"><NumberField label={t(locale, 'settings.profile.ctx_size')} value={numberText('ctx_size')} step="1" min={1} max={262144} onChange={integer('ctx_size')} hint={t(locale, 'settings.profile.ctx_hint')} error={errors.ctx_size} /></SettingRow>
      <SettingRow anchor="profile.n_parallel"><NumberField label={t(locale, 'settings.profile.n_parallel')} value={numberText('n_parallel')} step="1" min={1} max={32} onChange={integer('n_parallel')} hint={t(locale, 'settings.profile.parallel_hint')} error={errors.n_parallel} /></SettingRow>
      <SettingRow anchor="profile.kv_cache_mode"><Select locale={locale} label={t(locale, 'settings.profile.kv_cache_mode')} value={scopedProfile.kv_cache_mode ?? ''} onChange={(value) => save('kv_cache_mode', value === '' ? undefined : value)} options={[{ value: '', label: t(locale, 'settings.profile.inherit') }, ...KV_MODES.map((value) => ({ value, label: value }))]} error={errors.kv_cache_mode} /></SettingRow>
      <ActionRow anchor="profile.cli" description={t(locale, 'settings.profile.cli')}><Button onClick={() => setDialog('cli')}>{t(locale, 'settings.profile.show_cli')}</Button></ActionRow>
      <ActionRow anchor="profile.transfer" description={t(locale, 'settings.profile.transfer.label')}><Button onClick={() => { setTransferMessage(''); setDialog('transfer'); }}>{t(locale, 'settings.profile.transfer')}</Button></ActionRow>
      <ActionRow anchor="profile.reset" description={t(locale, 'settings.profile.reset.body')}><Button onClick={() => void resetProfile()}>{t(locale, 'settings.profile.reset_open')}</Button></ActionRow>
      <Dialog open={dialog === 'cli'} title={t(locale, 'settings.profile.show_cli')} closeLabel={t(locale, 'common.close')} onClose={close} testId="settings-profile-cli-dialog" footer={<><span role="status" className="settings-note">{copy === 'copied' ? t(locale, 'settings.profile.copied') : copy === 'failed' ? t(locale, 'settings.profile.copy_failed') : ''}</span><Button onClick={() => void copyCli()}>{t(locale, 'settings.profile.copy')}</Button></>}>
        <p>{t(locale, 'settings.profile.saved_pending')}: <code>{JSON.stringify(scopedProfile)}</code></p>
        <p>{t(locale, 'settings.profile.cli')}</p>
        <code className="settings-cli" data-testid="settings-profile-cli">{cli}</code>
      </Dialog>
      <Dialog open={dialog === 'transfer'} title={t(locale, 'settings.profile.transfer')} closeLabel={t(locale, 'common.close')} onClose={close} testId="settings-profile-transfer-dialog" footer={<><Button onClick={() => setTransfer(store.exportJson())}>{t(locale, 'settings.profile.transfer.export')}</Button><Button tone="primary" onClick={() => runTransfer(() => store.importJson(transfer))}>{t(locale, 'settings.profile.transfer.import')}</Button></>}>
        <label className="ds-field"><span>{t(locale, 'settings.profile.transfer.label')}</span><textarea value={transfer} onChange={(event) => setTransfer(event.currentTarget.value)} maxLength={65536} rows={6} /></label>
        {transferMessage ? <ErrorBanner tone="info" title={t(locale, 'settings.profile.result_title')} body={transferMessage} testId="settings-profile-result" /> : null}
      </Dialog>
      {confirm.dialog}
    </SettingsSection>
  );
}
