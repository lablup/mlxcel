// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Which models can answer in Chat, and the one case where there is nothing to choose. Settings
// uses the same rule, so its model tabs never ask for a choice Chat would not ask for.
import { useEffect, useRef } from 'react';
import type { CatalogEntry, WebUiSnapshot } from '../../api/types';
import { useWebUi, useWebUiActions } from '../../state';
import { modelPending } from '../models/policy';

export const hasChat = (entry: CatalogEntry): boolean => entry.capabilities.some((cap) => cap.task === 'chat');
/** Loaded and confirmed by the provider for chat: the only models Send accepts. */
export const readyForChat = (entry: CatalogEntry): boolean => entry.lifecycle.state === 'ready' && entry.capabilities.some((cap) => cap.task === 'chat' && cap.phase === 'provider_ready' && cap.available);

/** The selection cannot answer, and nothing under way will change that. */
function cannotAnswer(snapshot: WebUiSnapshot, entry: CatalogEntry): boolean {
  const { state, busy } = entry.lifecycle;
  if (!hasChat(entry) || state === 'draining' || state === 'unloading') return true;
  return (state === 'unloaded' || state === 'failed') && !busy && !modelPending(snapshot, entry.identity.id);
}

/**
 * Selects the model while exactly one is ready to chat and nothing is selected. Selecting never
 * loads a model, and a selection made on the screen that calls this is never replaced, running or
 * not. With `onArrival`, one brought from elsewhere (a stopped model looked at in Models, one that
 * stopped since) also gives way when the screen opens, if it cannot answer.
 */
export function useOnlyReadyModel({ onArrival = false }: { onArrival?: boolean } = {}): void {
  const snapshot = useWebUi();
  const { selectModel } = useWebUiActions();
  const arriving = useRef(onArrival);
  const selected = snapshot.catalog.find((entry) => entry.identity.id === snapshot.selectedModelId);
  const open = snapshot.selectedModelId === null || (arriving.current && selected !== undefined && cannotAnswer(snapshot, selected));
  const ready = open ? snapshot.catalog.filter(readyForChat) : [];
  const onlyId = ready.length === 1 ? ready[0].identity.id : null;
  const select = useRef(selectModel); select.current = selectModel;
  const known = snapshot.catalog.length > 0;
  useEffect(() => {
    if (known) arriving.current = false;
    if (onlyId !== null) select.current(onlyId);
  }, [onlyId, known]);
}
