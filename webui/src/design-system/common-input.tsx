// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Text fields over ui-common TextInput and PasswordInput, and the label, hint and error every product
// field has around its control. Part of the first bundle (the sign-in form), so it imports those two
// controls and nothing else from the package.
//
// The controls are Form.Item wrappers that take no label, description or message of their own. Form.Item
// links them only when its form store owns the value (docs/webui/ui-common.md), so FieldFrame renders
// them and the control names and describes itself by their ids, as Select does.
import React, { useId } from 'react';
import { TextInput } from '@lablup/ui-common/TextInput';
import { PasswordInput } from '@lablup/ui-common/components/PasswordInput';

export interface FieldText {
  readonly label: string;
  /** Keep the label for assistive technology only (a search field, a row being renamed). */
  readonly isLabelHidden?: boolean;
  /** A control beside the label (a setting's "Leave unset" switch). It stays in use while the field is disabled. */
  readonly aside?: React.ReactNode;
  readonly hint?: string;
  readonly error?: string;
}

export function FieldFrame(props: FieldText & { id: string; disabled?: boolean; className?: string; children: React.ReactNode }): React.JSX.Element {
  const label = <label id={`${props.id}-label`} htmlFor={props.id} className={props.isLabelHidden ? 'sr-only' : undefined}>{props.label}</label>;
  const disabled = props.disabled || undefined;
  return (
    <div className={`ds-field ${props.className ?? ''}`.trim()} data-disabled={props.aside ? undefined : disabled} data-inner-disabled={props.aside ? disabled : undefined}>
      {props.aside ? <div className="ds-field__label-row">{label}{props.aside}</div> : label}
      {props.children}
      {props.hint ? <small id={`${props.id}-hint`} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={`${props.id}-error`} data-tone="error">{props.error}</small> : null}
    </div>
  );
}

/** The ids of the texts FieldFrame shows, for the control that has its `id`. */
export function fieldAria(id: string, text: Pick<FieldText, 'hint' | 'error'>): { 'aria-labelledby': string; 'aria-describedby': string | undefined } {
  return { 'aria-labelledby': `${id}-label`, 'aria-describedby': [text.hint ? `${id}-hint` : null, text.error ? `${id}-error` : null].filter(Boolean).join(' ') || undefined };
}

export interface FieldProps extends FieldText {
  /** The accessible name where the visible label is short for the group it stands in; it contains that label. */
  readonly name?: string;
  readonly value: string;
  readonly onChange?: (value: string) => void;
  readonly type?: 'text' | 'search';
  /** The keyboard a touch screen shows for a number. The value stays the typed text, so its owner says what is wrong with it. */
  readonly inputMode?: 'numeric' | 'decimal';
  readonly placeholder?: string;
  readonly disabled?: boolean;
  readonly busy?: boolean;
  readonly testId?: string;
  readonly ref?: React.Ref<HTMLInputElement>;
  readonly autoComplete?: 'off';
  readonly spellCheck?: boolean;
  readonly maxLength?: number;
  readonly hasAutoFocus?: boolean;
  readonly className?: string;
  /** A glyph inside the box, before the text. */
  readonly icon?: React.ReactNode;
  readonly onKeyDown?: (event: React.KeyboardEvent<HTMLInputElement>) => void;
  readonly onKeyDownCapture?: (event: React.KeyboardEvent<HTMLInputElement>) => void;
  readonly onBlur?: () => void;
  readonly onCompositionStart?: () => void;
  readonly onCompositionEnd?: () => void;
  readonly 'aria-controls'?: string;
}

export function Field(props: FieldProps): React.JSX.Element {
  const id = useId();
  const aria = fieldAria(id, props);
  // Handlers TextInput does not declare reach the input with the rest of its props.
  const native = { 'data-testid': props.testId, 'aria-controls': props['aria-controls'], onKeyDownCapture: props.onKeyDownCapture, onBlur: props.onBlur, onCompositionStart: props.onCompositionStart, onCompositionEnd: props.onCompositionEnd };
  return (
    <FieldFrame id={id} label={props.label} isLabelHidden={props.isLabelHidden} aside={props.aside} hint={props.hint} error={props.error} disabled={props.disabled || props.busy} className={props.className}>
      <TextInput {...native} {...aria} {...(props.name === undefined ? {} : { 'aria-labelledby': undefined, 'aria-label': props.name })} id={id} ref={props.ref} type={props.type} inputMode={props.inputMode} maxLength={props.maxLength} value={props.value} placeholder={props.placeholder} disabled={props.disabled || props.busy} isLoading={props.busy} status={props.error ? 'error' : ''} autoComplete={props.autoComplete} hasSpellCheck={props.spellCheck} hasAutoFocus={props.hasAutoFocus} startIcon={props.icon} onKeyDown={props.onKeyDown} onChange={(value: string) => props.onChange?.(value)} />
    </FieldFrame>
  );
}

/** A secret field: never autofilled or spell-checked, masked again when its form submits, with a reveal toggle. */
export function SecretField(props: FieldText & { value: string; onChange: (value: string) => void; disabled?: boolean; showLabel: string; hideLabel: string }): React.JSX.Element {
  const id = useId();
  return (
    <FieldFrame id={id} label={props.label} hint={props.hint} error={props.error}>
      <PasswordInput {...fieldAria(id, props)} id={id} autoComplete="off" value={props.value} disabled={props.disabled} status={props.error ? 'error' : ''} showPasswordLabel={props.showLabel} hidePasswordLabel={props.hideLabel} onChange={(value: string) => props.onChange(value)} />
    </FieldFrame>
  );
}
