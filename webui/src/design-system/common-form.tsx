// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The form controls of the screens behind sign-in, over ui-common's: TextArea, Switch, Slider,
// FileInput and ToggleButtonGroup. Kept out of the first bundle. As in common-input.tsx, the
// product label, hint and error stand beside the control, which names and describes itself by them.
import React, { useId } from 'react';
import { TextArea } from '@lablup/ui-common/TextArea';
import { Switch } from '@lablup/ui-common/Switch';
import { Slider } from '@lablup/ui-common/Slider';
import { FileInput } from '@lablup/ui-common/FileInput';
import { ToggleButton, ToggleButtonGroup } from '@lablup/ui-common/ToggleButton';
import { FieldFrame, fieldAria, type FieldText } from './common-input';
import { Icon } from './icons';

export interface TextAreaFieldProps extends FieldText {
  readonly value: string;
  readonly onChange: (value: string) => void;
  readonly onBlur?: (value: string) => void;
  readonly rows?: number;
  readonly maxLength?: number;
  readonly spellCheck?: boolean;
  readonly disabled?: boolean;
  /** The id of a further description the caller shows itself (an alert under the field). */
  readonly describedBy?: string;
  readonly testId?: string;
}

export function TextAreaField(props: TextAreaFieldProps): React.JSX.Element {
  const id = useId();
  const aria = fieldAria(id, props);
  return (
    <FieldFrame id={id} label={props.label} aside={props.aside} hint={props.hint} error={props.error} disabled={props.disabled}>
      <TextArea {...aria} aria-describedby={[aria['aria-describedby'], props.describedBy].filter(Boolean).join(' ') || undefined} id={id} data-testid={props.testId} value={props.value} rows={props.rows} htmlMaxLength={props.maxLength} hasSpellCheck={props.spellCheck} disabled={props.disabled} status={props.error ? 'error' : ''} onBlur={(event: React.FocusEvent<HTMLTextAreaElement>) => props.onBlur?.(event.currentTarget.value)} onChange={(value: string) => props.onChange(value)} />
    </FieldFrame>
  );
}

/** A labelled switch. The label text alone is its accessible name; the hint and error describe it. */
export function Toggle(props: { label: string; checked: boolean; onChange: (checked: boolean) => void; ref?: React.Ref<HTMLInputElement>; disabled?: boolean; hint?: string; error?: string; testId?: string }): React.JSX.Element {
  const id = useId();
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [props.hint ? hintId : null, props.error ? errorId : null].filter(Boolean).join(' ') || undefined;
  const forwarded = props.ref;
  // Switch gives its rest props to the field around the input, so the test id is set on the input itself.
  const ref = React.useCallback((element: HTMLInputElement | null) => {
    if (element && props.testId !== undefined) element.dataset.testid = props.testId;
    if (typeof forwarded === 'function') forwarded(element);
    else if (forwarded) forwarded.current = element;
  }, [forwarded, props.testId]);
  return (
    <div className="toggle" data-disabled={props.disabled || undefined}>
      <Switch ref={ref} value={props.checked} disabled={props.disabled} status={props.error ? 'error' : ''} aria-describedby={describedBy} onChange={(checked: boolean) => props.onChange(checked)}>{props.label}</Switch>
      {props.hint ? <small id={hintId} data-tone="hint">{props.hint}</small> : null}
      {props.error ? <small id={errorId} data-tone="error">{props.error}</small> : null}
    </div>
  );
}

/** A labelled range from 0 to 100 whose current value shows beside its label. */
export function SliderField(props: { label: string; value: number; onChange: (value: number) => void; testId?: string }): React.JSX.Element {
  return (
    <div className="ds-field ds-slider">
      <span aria-hidden="true">{props.label}: {props.value}</span>
      <Slider aria-label={props.label} data-testid={props.testId} value={props.value} min={0} max={100} onChange={(value: number) => props.onChange(value)} />
    </div>
  );
}

/**
 * A file picker that hands the chosen file over and holds none itself, so the same file can be chosen again.
 * A file dropped on it is a chosen one. Left to the browser, the drop would open the file in place of the page.
 */
export function FileField(props: { label: string; accept: string; disabled?: boolean; onSelect: (file: File, trigger: HTMLElement) => void }): React.JSX.Element {
  const input = React.useRef<HTMLInputElement>(null);
  const handleDragOver = (event: React.DragEvent): void => {
    event.preventDefault();
    if (props.disabled) event.dataTransfer.dropEffect = 'none';
  };
  const handleDrop = (event: React.DragEvent): void => {
    event.preventDefault();
    if (props.disabled || !input.current || event.dataTransfer.files.length === 0) return;
    // Through the input, so that FileInput checks the type and says when it is refused.
    input.current.files = event.dataTransfer.files;
    input.current.dispatchEvent(new Event('change', { bubbles: true }));
  };
  return (
    <div className="ds-field ds-file" data-disabled={props.disabled || undefined} onDragOver={handleDragOver} onDrop={handleDrop}>
      <span aria-hidden="true">{props.label}</span>
      <FileInput ref={input} aria-label={props.label} accept={props.accept} disabled={props.disabled} value={null} onChange={(files: File | File[] | null) => {
        const file = Array.isArray(files) ? files[0] : files;
        // The visible button, not the hidden input, is what a caller returns focus to.
        const trigger = input.current?.closest('.ds-file')?.querySelector('button') ?? input.current;
        if (file && trigger) props.onSelect(file, trigger);
      }} />
    </div>
  );
}

export interface FilterChip {
  readonly value: string;
  readonly label: string;
  /** How many rows the chip leaves, already formatted for the locale. */
  readonly count: string;
}

export interface FilterChipsProps {
  /** The group's accessible name ("State"). */
  readonly label: string;
  readonly chips: ReadonlyArray<FilterChip>;
  /** The chosen chip, or '' for none. */
  readonly value: string;
  readonly onChange: (value: string) => void;
  readonly testId?: string;
}

/** One choice at most: choosing another chip replaces it, choosing the same one again clears it. */
export function FilterChips(props: FilterChipsProps): React.JSX.Element | null {
  if (props.chips.length === 0) return null;
  return (
    <ToggleButtonGroup label={props.label} value={props.value === '' ? null : props.value} onChange={(value: string | null) => props.onChange(value ?? '')} className="ds-chips" data-testid={props.testId}>
      {props.chips.map((chip) => (
        <ToggleButton key={chip.value} value={chip.value} label={`${chip.label} ${chip.count}`} className="ds-chip" data-value={chip.value} icon={props.value === chip.value ? <Icon name="check" /> : undefined}>
          <span>{chip.label}</span> <span className="ds-chip__count">{chip.count}</span>
        </ToggleButton>
      ))}
    </ToggleButtonGroup>
  );
}
