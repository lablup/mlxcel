// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Text fields over ui-common TextInput and PasswordInput. Part of the first bundle (the sign-in
// form), so it imports those two controls and nothing else from the package.
//
// The controls are Form.Item wrappers that take no label, description or message of their own.
// Form.Item would supply them, but it does not fit the first bundle (docs/webui/ui-common.md), so
// the adapter renders the product label, hint and error and names the input with them, as Select does.
import React, { useId } from 'react';
import { TextInput } from '@lablup/ui-common/TextInput';
import { PasswordInput } from '@lablup/ui-common/components/PasswordInput';

export interface FieldProps {
  readonly label: string;
  /** The accessible name where the visible label is short for the group it stands in; it contains that label. */
  readonly name?: string;
  /** Keep the label for assistive technology only (a search field, a row being renamed). */
  readonly isLabelHidden?: boolean;
  readonly value: string;
  readonly onChange?: (value: string) => void;
  readonly type?: 'text' | 'search';
  readonly placeholder?: string;
  readonly disabled?: boolean;
  readonly busy?: boolean;
  readonly error?: string;
  readonly hint?: string;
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
  const labelId = `${id}-label`;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  // TextInput has no maxLength prop, and Astryx's own is a visible counter that lets the text run over.
  const limit = React.useCallback((element: HTMLInputElement | null) => { if (element && props.maxLength !== undefined) element.maxLength = props.maxLength; }, [props.maxLength]);
  const forwarded = props.ref;
  const ref = React.useCallback((element: HTMLInputElement | null) => {
    limit(element);
    if (typeof forwarded === 'function') forwarded(element);
    else if (forwarded) forwarded.current = element;
  }, [limit, forwarded]);
  // Handlers TextInput does not declare reach the input with the rest of its props.
  const native = { 'data-testid': props.testId, 'aria-controls': props['aria-controls'], onKeyDownCapture: props.onKeyDownCapture, onBlur: props.onBlur, onCompositionStart: props.onCompositionStart, onCompositionEnd: props.onCompositionEnd };
  return (
    <div className={`ds-field ${props.className ?? ''}`.trim()} data-disabled={props.disabled || props.busy || undefined}>
      <label id={labelId} htmlFor={id} className={props.isLabelHidden ? 'sr-only' : undefined}>{props.label}</label>
      <TextInput {...native} id={id} ref={ref} type={props.type} aria-labelledby={props.name === undefined ? labelId : undefined} aria-label={props.name} value={props.value} placeholder={props.placeholder} disabled={props.disabled || props.busy} isLoading={props.busy} status={props.error ? 'error' : ''} aria-describedby={describedBy} autoComplete={props.autoComplete} hasSpellCheck={props.spellCheck} hasAutoFocus={props.hasAutoFocus} startIcon={props.icon} onKeyDown={props.onKeyDown} onChange={(value: string) => props.onChange?.(value)} />
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </div>
  );
}

/** A secret field: never autofilled or spell-checked, masked again when its form submits, with a reveal toggle. */
export function SecretField(props: { label: string; value: string; onChange: (value: string) => void; disabled?: boolean; invalid?: boolean; describedBy?: string; showLabel: string; hideLabel: string; children?: React.ReactNode }): React.JSX.Element {
  const id = useId();
  const labelId = `${id}-label`;
  return (
    <div className="ds-field">
      <label id={labelId} htmlFor={id}>{props.label}</label>
      <PasswordInput id={id} aria-labelledby={labelId} aria-describedby={props.describedBy} autoComplete="off" value={props.value} disabled={props.disabled} status={props.invalid ? 'error' : ''} showPasswordLabel={props.showLabel} hidePasswordLabel={props.hideLabel} onChange={(value: string) => props.onChange(value)} />
      {props.children}
    </div>
  );
}
