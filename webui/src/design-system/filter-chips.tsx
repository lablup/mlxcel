// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Filter chips: one named group of toggles over one dimension of a list, each with the number of
// rows it would leave. ui-common has no such component yet; it carries no product data, so it can
// move there.
import React from 'react';
import { Icon } from './icons';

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
    <div className="ds-chips" role="group" aria-label={props.label} data-testid={props.testId}>
      {props.chips.map((chip) => {
        const selected = chip.value === props.value;
        return (
          <button key={chip.value} type="button" className="ds-chip" aria-pressed={selected} data-value={chip.value} onClick={() => props.onChange(selected ? '' : chip.value)}>
            {selected ? <Icon name="check" /> : null}
            <span>{chip.label}</span> <span className="ds-chip__count">{chip.count}</span>
          </button>
        );
      })}
    </div>
  );
}
