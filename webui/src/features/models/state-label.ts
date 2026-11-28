// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Kept apart from labels.ts, which the browser specs import: provider-surfaces pulls in modules a
// spec cannot load outside the bundler.
import type { LifecycleState } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { lifecycleLabel } from '../../provider-surfaces';

/**
 * A lifecycle state as Models shows it. A model the server is starting reads Preparing, the word
 * its Run / Stop pill and the status bar use (status.model.preparing); every other state keeps the
 * shared lifecycle label, which the shell, Chat and Settings share.
 */
export function stateLabel(locale: Locale, state: LifecycleState): string {
  return state === 'loading' ? t(locale, 'status.model.preparing') : lifecycleLabel(locale, state);
}
