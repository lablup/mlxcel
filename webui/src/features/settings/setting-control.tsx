// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// One control per live-setting schema kind. The draft stays text, exactly what the
// person typed; parseSettingInput remains the only validator and runs on Apply.
import React, { useState } from 'react';
import { formatSettingValue, type SettingSpec } from '../../api/settings';
import { Field, IconButton, Select, TextAreaField, Toggle, Tooltip } from '../../design-system/primitives';
import { t, type Locale, type StringKey } from '../../i18n/catalog';
import { LIVE_SETTING_KEYS, STARTUP_SETTING_KEYS } from './strings';
import { settingValueText } from './value-text';

/** The catalog label for a live setting, with its raw key as secondary text; an uncatalogued name shows the raw key alone. */
export function settingLabel(locale: Locale, name: string): { label: string; key: string | null } {
  const catalogKey = `settings.live.${name}`;
  return LIVE_SETTING_KEYS.has(catalogKey) ? { label: t(locale, catalogKey as StringKey), key: name } : { label: name, key: null };
}

/**
 * The catalog label for a read-only startup value or one of its sub-fields, addressed by its path
 * (`['tensor_parallel']`, `['tensor_parallel', 'tp_size']`). `null` when the UI has no label: the
 * caller then shows the raw name only inside a disclosure, never as a visible label (#2334).
 */
export function startupLabel(locale: Locale, path: readonly string[]): string | null {
  // A name holding the separator would address another field's key (`a.b` reads as `a` > `b`).
  if (path.some((segment) => segment.includes('.'))) return null;
  const catalogKey = `settings.startup.${path.join('.')}`;
  return STARTUP_SETTING_KEYS.has(catalogKey) ? t(locale, catalogKey as StringKey) : null;
}

/** The UI's own help for a known setting; otherwise the server's help sentence, as the server wrote it. */
export function settingHelp(locale: Locale, spec: SettingSpec): string {
  const catalogKey = `settings.live.${spec.name}.help`;
  return LIVE_SETTING_KEYS.has(catalogKey) ? t(locale, catalogKey as StringKey) : spec.help;
}

/** A JSON textarea that reports a parse failure when it loses focus; Apply still validates through parseSettingInput. */
function JsonField(props: { label: string; value: string; onChange: (value: string) => void; hint?: string; error?: string; disabled?: boolean; aside?: React.ReactNode; locale: Locale; testId?: string }): React.JSX.Element {
  const [invalid, setInvalid] = useState(false);
  const validate = (text: string): void => {
    if (props.disabled) return;
    try { JSON.parse(text); setInvalid(false); } catch { setInvalid(true); }
  };
  return <TextAreaField label={props.label} aside={props.aside} hint={props.hint} error={props.error ?? (invalid ? t(props.locale, 'settings.control.invalid_json') : undefined)} rows={2} spellCheck={false} value={props.value} disabled={props.disabled} testId={props.testId} onChange={(value) => { setInvalid(false); props.onChange(value); }} onBlur={validate} />;
}

export interface SettingControlProps {
  readonly spec: SettingSpec;
  /** The server's current value. */
  readonly value: unknown;
  /** The pending text for this setting, or undefined when there is none. */
  readonly draft: string | undefined;
  /** New draft text, or undefined to discard the draft and show the current value again. */
  readonly onChange: (draft: string | undefined) => void;
  readonly error?: string;
  readonly disabled?: boolean;
  readonly locale: Locale;
}

/** Maps a schema kind to its control: bool Toggle, enum Select, text and number Field, JSON textarea, plus a null toggle for `_or_null` kinds. */
export function SettingControl({ spec, value, draft, onChange, error, disabled = false, locale }: SettingControlProps): React.JSX.Element {
  const { label, key } = settingLabel(locale, spec.name);
  const nullable = spec.type.endsWith('_or_null');
  const base = spec.type.replace('_or_null', '');
  // Only an `_or_null` kind has a null state: typed text `null` in any other kind is just a (possibly invalid) draft that stays editable.
  const isNull = nullable && (draft === undefined ? value === null : draft === 'null');
  const shown = draft ?? formatSettingValue(spec, value);
  // Display text (yes or no, a comma list); the input and the edited check keep the wire spelling.
  const serverText = settingValueText(locale, spec, value);
  const edited = draft !== undefined && draft !== formatSettingValue(spec, value) && !(draft === 'null' && value === null);
  // The raw key leads so a label never hides it.
  const hint = [key, settingHelp(locale, spec), edited ? t(locale, 'settings.control.server_value', { value: serverText }) : null].filter(Boolean).join(' · ') || undefined;
  const setNull = (on: boolean): void => {
    if (on) onChange('null');
    // Back to a value: restore the current one, or start empty when the server holds none.
    else onChange(value === null ? '' : undefined);
  };
  const unset = nullable ? <Toggle label={t(locale, 'settings.control.unset')} checked={isNull} onChange={setNull} disabled={disabled} testId={`setting-${spec.name}-unset`} /> : null;
  const text = isNull ? '' : shown;
  const innerDisabled = disabled || isNull;
  const testId = `setting-${spec.name}`;
  // A nullable setting is a named group, so "Leave unset" is announced with the setting it belongs to.
  const wrap = (children: React.ReactNode): React.JSX.Element => <div className="setting-control" data-kind={spec.type} role={nullable ? 'group' : undefined} aria-label={nullable ? label : undefined}>{children}</div>;
  // Number and JSON fields carry the unset toggle in their label row; a nullable string keeps it on
  // its own line below, as a Select, which takes no extra label content, does. A live number may be
  // negative, and the number keyboards of a touch screen have no minus sign, so none is asked for.
  if (base === 'int' || base === 'float') return wrap(<Field label={label} value={text} onChange={(next) => onChange(next)} disabled={innerDisabled} aside={unset} hint={hint} error={error} testId={testId} />);
  if (base === 'array' || base === 'object') return wrap(<JsonField label={label} value={text} onChange={(next) => onChange(next)} disabled={innerDisabled} aside={unset} hint={hint} error={error} locale={locale} testId={testId} />);
  let control: React.JSX.Element;
  if (base === 'bool') control = <Toggle label={label} checked={shown === 'true'} onChange={(checked) => onChange(String(checked))} disabled={innerDisabled} hint={hint} error={error} testId={testId} />;
  else if (spec.allowed !== null) {
    const options: { value: string; label: string; disabled?: boolean }[] = spec.allowed.map((option) => ({ value: option, label: option }));
    // A current value outside `allowed` stays visible, never silently replaced.
    if (text !== '' && !spec.allowed.includes(text)) options.push({ value: text, label: t(locale, 'settings.control.not_allowed', { value: text }), disabled: true });
    control = <Select locale={locale} label={label} value={text} options={options} onChange={(next) => onChange(next)} disabled={innerDisabled} hint={hint} error={error} testId={testId} />;
  } else control = <Field label={label} value={text} onChange={(next) => onChange(next)} disabled={innerDisabled} hint={hint} error={error} testId={testId} />;
  return wrap(<>{control}{unset}</>);
}

/** A help button whose tooltip carries a contract statement that used to be inline prose. */
export function HelpTip({ label, content }: { label: string; content: string }): React.JSX.Element {
  return <Tooltip content={content}><IconButton label={label} icon="help" className="ds-help settings-help" /></Tooltip>;
}
