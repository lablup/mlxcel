// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// Kept apart from labels.ts, which the browser specs import: provider-surfaces pulls in modules a
// spec cannot load outside the bundler.
import type { LifecycleState } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import { lifecycleLabel } from '../../provider-surfaces';

/**
 * A lifecycle state as Models shows it, in the Run / Stop words: a model the server is starting
 * reads Preparing (status.model.preparing, the word the pill and the status bar use), a serving one
 * Running, and a stopped or stopping one Stopped or Stopping. Draining and Failed keep the shared
 * lifecycle label, which the shell, Chat and Settings still use for every state.
 */
export function stateLabel(locale: Locale, state: LifecycleState): string {
  switch (state) {
    case 'loading':
      return t(locale, 'status.model.preparing');
    case 'ready':
      return t(locale, 'models.state.running');
    case 'unloaded':
      return t(locale, 'models.state.stopped');
    case 'unloading':
      return t(locale, 'models.state.stopping');
    default:
      return lifecycleLabel(locale, state);
  }
}
