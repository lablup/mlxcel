// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.

/** Matches a control that is disabled in either form; see isDisabled. */
export const DISABLED = ':disabled, [aria-disabled="true"]';

/**
 * Whether a control is disabled, in either form the WebUI renders. A disabled ui-common button
 * keeps its Tab stop, so it carries `aria-disabled` and its `disabled` property stays false;
 * native fields and the product's own row buttons still use `disabled`.
 */
export function isDisabled(control: Element): boolean {
  return control.matches(DISABLED);
}
