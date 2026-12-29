// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Chat state and request flow. Chat is a workspace: the conversation list and the
// conversation are two panes that scroll on their own, one at a time at 960 px and below.
// Every control sits with the scope it acts on: conversation tools (parameters, privacy) in
// the header, the per-turn input and model in the composer, per-message actions on each
// message and conversation navigation in the list. The list, message list, composer, model
// picker and dialogs are presentational; every guard stays here.
import React, { useEffect, useId, useRef, useState, useSyncExternalStore } from 'react';
import { isPrimaryModifier } from '../../design-system/keyboard';
import { Button, ConfirmDialog, ErrorBanner, IconButton, PageHeader, Toggle, Tooltip, useConfirm } from '../../design-system/primitives';
import { useWebUi, useWebUiActions } from '../../state';
import { t, testId, type Locale, type StringKey } from '../../i18n/catalog';
import type { ChatConversation, ChatTurn } from './history';
import { loadLocalImages, validateRequestImages } from './images';
import { appendFrame, buildMessages, completeTurn, MAX_PROMPT_CHARACTERS } from './stream';
import { consumeNewConversationRequest, newConversation, replaceConversations, setShowDenoising, updateConversation, useConversations, useNewConversationRequest, useShowDenoising, sessionGeneration } from './session';
import { MessageList, canRegenerate } from './message-list';
import { ConversationList, TITLE_LIMIT } from './conversation-list';
import { Composer } from './composer';
import { ModelPicker } from './model-picker';
import { ParametersDialog, PrivacyDialog } from './parameters-dialog';
import { HistoryControls } from './privacy';
import { clockTime, hasClockTime } from '../activity/format';
import { useGenerationDefaults } from '../settings/generation-preferences';
import { GENERATION_FIELDS } from '../settings/generation-defaults';
import { resolveTurnParameters, TurnParameters, type TurnParameterDraft } from './parameters';

// Untitled conversations are auto-titled from their first prompt in either locale.
const DEFAULT_TITLES = new Set((['en', 'ko'] as const).map((code) => t(code, 'chat.conversation.default_title')));
const CONVERSATION_LIMIT = 50;
// The workspace breakpoint (docs/webui/design-system.md#screen-kinds): at and below it one pane shows at a time.
const COMPACT_QUERY = '(max-width: 960px)';

function subscribeCompact(listener: () => void): () => void {
  if (typeof window.matchMedia !== 'function') return () => undefined;
  const query = window.matchMedia(COMPACT_QUERY);
  query.addEventListener('change', listener);
  return () => query.removeEventListener('change', listener);
}
function useCompact(): boolean {
  return useSyncExternalStore(subscribeCompact, () => typeof window.matchMedia === 'function' && window.matchMedia(COMPACT_QUERY).matches, () => false);
}

/** What one send carries: the composer's draft, or a stored turn's prompt for Regenerate and Retry. */
interface SendSource {
  readonly prompt: string;
  readonly images: ChatTurn['images'];
  readonly conversation: ChatConversation | null;
  /** The composer's draft and images are consumed on admission; Regenerate leaves them alone. */
  readonly fromComposer: boolean;
}

type Pane = 'list' | 'conversation';
/** How often a running turn is redrawn. Under reduced motion denoising snapshots, which rewrite text in place, come slower. */
const FLUSH_MS = 50;
const REDUCED_MOTION_PREVIEW_MS = 500;
/** Asked of the system, or in Settings (preferences.ts writes the attribute). */
const reducedMotion = (): boolean => document.documentElement.dataset.reduceMotion === 'true' || (typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
interface PendingTurn { readonly conversationId: string; readonly turnId: string; readonly index: number }

export function Chat({ locale }: { locale: Locale }): React.JSX.Element {
  const snapshot = useWebUi();
  const actions = useWebUiActions();
  const { defaults } = useGenerationDefaults();
  const [parameterDraft, setParameterDraft] = useState<TurnParameterDraft>({});
  const conversations = useConversations();
  const showDenoising = useShowDenoising();
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [draft, setDraft] = useState('');
  const [images, setImages] = useState<ChatTurn['images']>([]);
  const [error, setError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState('');
  const [busy, setBusy] = useState(false);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [imagesBusy, setImagesBusy] = useState(false);
  const [pendingEdit, setPendingEdit] = useState<PendingTurn | null>(null);
  const [pendingRegenerate, setPendingRegenerate] = useState<PendingTurn | null>(null);
  const [pendingDelete, setPendingDelete] = useState<{ id: string; title: string } | null>(null);
  const [pane, setPane] = useState<Pane>('conversation');
  const [parametersOpen, setParametersOpen] = useState(false);
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const [privacyChanged, setPrivacyChanged] = useState(false);
  const { ask, dialog: confirmation } = useConfirm();
  const compact = useCompact();
  const titleId = useId();
  const parametersDescriptionId = useId();
  const privacyDescriptionId = useId();
  // Async continuations and the unmount cleanup localize with the locale current when they run.
  const localeRef = useRef(locale); localeRef.current = locale;
  const localized = (key: StringKey, values?: Record<string, string>): string => t(localeRef.current, key, values);
  const composer = useRef<HTMLTextAreaElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listPaneRef = useRef<HTMLElement>(null);
  const conversationRef = useRef<HTMLElement>(null);
  const imageEpoch = useRef(0);
  const composing = useRef(false);
  const statusEpoch = useRef(0);
  const active = useRef<{ controller: AbortController; turn: ChatTurn; conversation: ChatConversation; flush: () => void } | null>(null);
  const current = conversations.find((entry) => entry.id === currentId) ?? null;
  const model = snapshot.catalog.find((entry) => entry.identity.id === snapshot.selectedModelId);
  const connected = ['ready', 'streaming', 'polling'].includes(snapshot.connection);
  const canChat = connected && model?.lifecycle.state === 'ready' && model.capabilities.some((cap) => cap.task === 'chat' && cap.phase === 'provider_ready' && cap.available);
  const canImage = canChat && snapshot.bootstrap !== null && Object.values(snapshot.bootstrap.media_limits).every((limit) => limit > 0) && model?.capabilities.some((cap) => cap.task === 'vision_input' && cap.phase === 'provider_ready' && cap.available);
  // Confirmed by the running provider: a MIR server in `ar` mode, for one, does not offer it.
  const canPreview = canChat && model.capabilities.some((cap) => cap.task === 'denoising_preview' && cap.phase === 'provider_ready' && cap.available);
  const locked = busy || historyBusy || imagesBusy;
  const atLimit = conversations.length >= CONVERSATION_LIMIT;
  const hasDraft = draft.trim() !== '' || images.length > 0;
  // A confirmation answers after an await; it re-checks against this render's state, not its own.
  const live = useRef({ locked, atLimit, hasDraft, conversations }); live.current = { locked, atLimit, hasDraft, conversations };

  useEffect(() => () => {
    imageEpoch.current++; statusEpoch.current++;
    const request = active.current;
    if (request !== null) {
      request.turn = { ...request.turn, status: 'interrupted', error: t(localeRef.current, 'chat.error.view_closed') };
      request.controller.abort();
      request.flush();
    }
  }, []);
  // Narrowing to one pane shows the pane that holds focus, so focus never lands on a hidden
  // control; a pane left over from an earlier narrow window does not win over it.
  useEffect(() => {
    if (!compact) return;
    const focused = document.activeElement;
    setPane(focused && listPaneRef.current?.contains(focused) ? 'list' : 'conversation');
  }, [compact]);

  // Each pane's focus target skips controls a running request disables, so focus never drops to <body>.
  const focusList = (): void => {
    (listRef.current?.querySelector<HTMLElement>('[aria-current="true"]:not(:disabled)') ?? listPaneRef.current?.querySelector<HTMLElement>('button:not(:disabled, [aria-disabled="true"])'))?.focus();
  };
  const focusConversation = (): void => {
    const field = composer.current;
    if (field && !field.disabled) { field.focus(); return; }
    const pane = conversationRef.current;
    (pane?.querySelector<HTMLElement>('.chat-composer-bar > button:not(:disabled, [aria-disabled="true"])') ?? pane?.querySelector<HTMLElement>('.chat-messages'))?.focus();
  };
  // At one pane a time, the pane switch moves focus into the pane that is now shown.
  const showPane = (next: Pane): void => {
    setPane(next);
    if (!compact) return;
    window.requestAnimationFrame(() => { if (next === 'list') focusList(); else focusConversation(); });
  };
  // Discarding a draft (its text or attached images) asks first; nothing to lose runs at once.
  const discardingDraft = (run: () => void): void => {
    if (!live.current.hasDraft) { run(); return; }
    void ask({ title: localized('chat.draft.discard.confirm.title'), body: localized('chat.draft.discard.confirm.body'), confirmLabel: localized('chat.draft.discard.confirm'), cancelLabel: localized('common.cancel'), closeLabel: localized('common.close'), testId: 'chat-discard-draft-dialog' }).then((confirmed) => { if (confirmed) run(); });
  };

  const create = (): void => {
    if (locked || atLimit) return;
    discardingDraft(() => {
      if (live.current.locked || live.current.atLimit) return;
      imageEpoch.current++;
      const next = newConversation(localized('chat.conversation.default_title'));
      updateConversation(next); setCurrentId(next.id); setDraft(''); setImages([]);
      showPane('conversation');
    });
  };
  // Cmd/Ctrl+N and the palette ask through session.ts; consume first, then act, so a
  // StrictMode re-run or a later mount finds nothing. create() keeps its own guards, so
  // a request refused by the busy state or the 50-conversation cap is simply dropped.
  const newConversationRequest = useNewConversationRequest();
  const createRef = useRef(create); createRef.current = create;
  useEffect(() => { if (consumeNewConversationRequest()) createRef.current(); }, [newConversationRequest]);
  // One click switches; the running request, a history operation or an image load blocks it.
  const select = (id: string): void => {
    if (locked) return;
    if (id === currentId) { showPane('conversation'); return; }
    discardingDraft(() => {
      if (live.current.locked) return;
      setCurrentId(id); setDraft(''); setImages([]);
      showPane('conversation');
    });
  };
  const rename = (id: string, title: string): void => {
    const item = conversations.find((entry) => entry.id === id);
    if (item === undefined || locked || !title.trim()) return;
    updateConversation({ ...item, title: title.slice(0, TITLE_LIMIT) });
  };
  // Re-check at answer time: the conversation must still exist and nothing may be running.
  const confirmDelete = (): void => {
    const pending = pendingDelete;
    setPendingDelete(null);
    if (pending === null || locked || !conversations.some((entry) => entry.id === pending.id)) return;
    replaceConversations(conversations.filter((entry) => entry.id !== pending.id));
    if (currentId === pending.id) setCurrentId(null);
    // The row and its Delete button are gone; continue from the list rather than <body>.
    window.setTimeout(() => {
      const focused = document.activeElement;
      if (focused === null || focused === document.body) focusList();
    }, 0);
  };
  const stop = (): void => {
    const request = active.current;
    if (request === null) return;
    request.turn = { ...request.turn, status: 'cancelled', error: null };
    request.controller.abort(); request.flush();
    const epoch = ++statusEpoch.current;
    setAnnouncement(localized('chat.announce.stopped'));
    void actions.refreshRuntime(request.turn.modelId).then((runtime) => {
      if (statusEpoch.current !== epoch) return;
      const measuredAt = runtime.measurements.active_requests?.measured_at ?? null;
      setAnnouncement(localized('chat.announce.aborted_observed', { time: hasClockTime(measuredAt) ? clockTime(measuredAt, localeRef.current) : localized('chat.announce.unknown_time') }));
    }).catch(() => { if (statusEpoch.current === epoch) setAnnouncement(localized('chat.announce.aborted_unobserved')); });
  };
  const send = async (source: SendSource = { prompt: draft, images, conversation: current, fromComposer: true }): Promise<void> => {
    const { prompt, fromComposer } = source;
    if (active.current !== null || historyBusy || imagesBusy || !canChat || model === undefined || !prompt.trim() || prompt.length > MAX_PROMPT_CHARACTERS) return;
    if ((source.images.length || source.conversation?.turns.some((turn) => turn.images.length)) && !canImage) { setError(localized('chat.error.vision_unsupported')); return; }
    if (source.conversation === null && conversations.length >= CONVERSATION_LIMIT) { setError(localized('chat.error.conversation_limit')); return; }
    let parameters: Record<string, number>;
    try { parameters = resolveTurnParameters(defaults, parameterDraft); }
    catch (cause) { setError(cause instanceof Error ? cause.message : localized('chat.error.invalid_parameters')); return; }
    let conversation = source.conversation ?? newConversation(localized('chat.conversation.default_title'));
    if (conversation.turns.length >= 100) { setError(localized('chat.error.turn_limit')); return; }
    setCurrentId(conversation.id);
    const controller = new AbortController();
    const started = performance.now();
    const turn: ChatTurn = { id: crypto.randomUUID(), modelId: model.identity.id, inferenceId: model.identity.inference_id, modelName: model.identity.display_name, modelRevision: model.identity.revision, prompt, content: '', reasoning: '', tools: [], status: 'streaming', finishReason: null, usage: null, ttftMs: null, elapsedMs: null, error: null, parameters, images: source.images.map((image) => ({ ...image })), startedAt: Date.now() };
    const denoising = canPreview && showDenoising;
    if (denoising) turn.preview = { content: '', reasoning: '' };
    conversation = { ...conversation, title: conversation.turns.length === 0 && DEFAULT_TITLES.has(conversation.title) ? prompt.slice(0, 80) : conversation.title, turns: [...conversation.turns, turn], updatedAt: Date.now() };
    try {
      if (!snapshot.bootstrap) throw new Error('Limits unavailable');
      validateRequestImages(conversation.turns.flatMap((item) => item.images), snapshot.bootstrap.media_limits);
    } catch { setError(localized('chat.error.images_exceed')); return; }
    const body = { ...turn.parameters, model: turn.inferenceId, stream: true, messages: buildMessages(conversation.systemPrompt, conversation.turns), stream_options: { include_usage: true }, ...(denoising ? { diffusing: true } : {}) };
    const bodyBudget = Math.min(snapshot.bootstrap?.media_limits.max_body_bytes ?? 0, 16 * 1024 * 1024);
    if (new TextEncoder().encode(JSON.stringify(body)).byteLength > bodyBudget) { setError(localized('chat.error.body_limit')); return; }
    if (!updateConversation(conversation)) { setError(localized('chat.error.memory_budget')); return; }
    let timer: ReturnType<typeof setTimeout> | null = null;
    const epoch = sessionGeneration();
    const request = { controller, turn, conversation, flush: (): void => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      if (sessionGeneration() !== epoch) return;
      const previous = request.conversation;
      request.conversation = { ...request.conversation, turns: request.conversation.turns.map((item) => item.id === turn.id ? request.turn : item), updatedAt: Date.now() };
      if (!updateConversation(request.conversation)) {
        controller.abort();
        request.conversation = previous;
        request.turn = { ...(previous.turns.find((item) => item.id === turn.id) ?? turn), status: 'error', error: null };
        request.conversation = { ...previous, turns: previous.turns.map((item) => item.id === turn.id ? request.turn : item) };
        updateConversation(request.conversation);
        setError(localized('chat.error.memory_budget_stream'));
      }
    } };
    setParameterDraft({});
    active.current = request; statusEpoch.current++; setBusy(true); setError(null);
    if (fromComposer) { setDraft(''); setImages([]); }
    request.flush(); setAnnouncement(localized(denoising ? 'chat.announce.denoising' : 'chat.announce.generating'));
    const previewMs = reducedMotion() ? REDUCED_MOTION_PREVIEW_MS : FLUSH_MS;
    try {
      await actions.streamChatCompletions(turn.modelId, body, {
        onFrame: (frame) => {
          if (controller.signal.aborted) return;
          request.turn = appendFrame(request.turn, frame.data, performance.now() - started);
          if (timer === null) timer = setTimeout(request.flush, request.turn.preview ? previewMs : FLUSH_MS);
        },
      }, controller.signal);
      if (!controller.signal.aborted) { request.turn = completeTurn(request.turn, performance.now() - started); setAnnouncement(localized('chat.announce.complete')); }
    } catch {
      if (!controller.signal.aborted) {
        controller.abort();
        // A draft is not an answer, so the messages for one do not promise that partial output is kept.
        const drafting = Boolean(request.turn.preview);
        request.turn = { ...request.turn, status: 'error', elapsedMs: performance.now() - started, error: localized(drafting ? 'chat.error.denoising_failed' : 'chat.error.generation_failed') };
        setAnnouncement(localized(drafting ? 'chat.announce.denoising_failed' : 'chat.announce.failed'));
      }
    } finally {
      request.flush();
      if (active.current === request) active.current = null;
      setBusy(false);
    }
  };
  // Regenerate (Retry on a last turn that did not finish) re-sends a turn's stored prompt and
  // images through the same request path, with the history before it, in place of that turn;
  // the slice only lands if the new request is admitted. The model and next-turn parameters
  // are the current ones, as for any new turn. A turn that is not the last discards the turns
  // after it, so it asks first, as Edit does.
  const rerun = (conversation: ChatConversation, index: number): void => {
    const turn = conversation.turns[index];
    void send({ prompt: turn.prompt, images: turn.images, conversation: { ...conversation, turns: conversation.turns.slice(0, index) }, fromComposer: false });
  };
  const regenerate = (turnId: string): void => {
    if (locked || current === null) return;
    const index = current.turns.findIndex((turn) => turn.id === turnId);
    const turn = current.turns[index];
    if (turn === undefined || !canRegenerate(turn)) return;
    if (index === current.turns.length - 1) rerun(current, index);
    else setPendingRegenerate({ conversationId: current.id, turnId, index });
  };
  // Answer-time checks drop a stale conversation, a stale turn at that index or a started request.
  const stalePending = (pending: PendingTurn | null): boolean => pending === null || locked || current === null || current.id !== pending.conversationId || current.turns[pending.index]?.id !== pending.turnId;
  const confirmRegenerate = (): void => {
    const pending = pendingRegenerate;
    setPendingRegenerate(null);
    if (pending === null || stalePending(pending) || current === null) return;
    rerun(current, pending.index);
  };
  const confirmEdit = (): void => {
    const pending = pendingEdit;
    setPendingEdit(null);
    if (pending === null || stalePending(pending) || current === null) return;
    const { index } = pending;
    setDraft(current.turns[index].prompt); setImages(current.turns[index].images);
    updateConversation({ ...current, turns: current.turns.slice(0, index) });
    // The edited turn's controls are gone; continue in the composer that now holds its prompt.
    window.setTimeout(() => composer.current?.focus(), 0);
  };
  // Reuse puts a sent prompt and its images back in the composer and keeps the transcript.
  const reuse = (index: number): void => {
    if (locked || current === null) return;
    const conversationId = current.id;
    const turnId = current.turns[index]?.id;
    discardingDraft(() => {
      const conversation = live.current.conversations.find((entry) => entry.id === conversationId);
      const turn = conversation?.turns[index];
      if (live.current.locked || turn === undefined || turn.id !== turnId) return;
      setDraft(turn.prompt); setImages(turn.images);
      window.setTimeout(() => composer.current?.focus(), 0);
    });
  };
  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>): void => {
    // Nothing fires mid-composition: the IME owns Enter and the modifiers until it commits.
    if (composing.current || event.nativeEvent.isComposing || event.keyCode === 229) return;
    // Cmd+N (Apple) / Ctrl+N (elsewhere) starts a conversation here too; the global handler
    // skips edit fields. Ctrl+N on Apple is the native "move down a line" caret binding, so
    // it is left untouched (no preventDefault, no create); a held key creates at most once.
    if (isPrimaryModifier(event) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === 'n') {
      event.preventDefault();
      if (!event.repeat) create();
      return;
    }
    // Enter and Cmd/Ctrl+Enter send regardless of platform; Ctrl+Enter has no native binding
    // to preserve, so this stays unconditional rather than gated by isPrimaryModifier.
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void send(); }
  };
  const addImages = (files: FileList): void => {
    if (!snapshot.bootstrap) return;
    const epoch = ++imageEpoch.current; setImagesBusy(true);
    void loadLocalImages(files, images.length, snapshot.bootstrap.media_limits, images).then((added) => { if (epoch === imageEpoch.current) setImages((previous) => [...previous, ...added]); }).catch(() => setError(localized('chat.error.images_invalid'))).finally(() => { if (epoch === imageEpoch.current) setImagesBusy(false); });
  };

  // The header tools show a dot while their value differs from the default; the dot's meaning
  // is the button's accessible description, so the name stays the same in every state.
  const overrides = GENERATION_FIELDS.filter((name) => (parameterDraft[name] ?? '').trim() !== '');
  const systemPromptSet = (current?.systemPrompt.trim() ?? '') !== '';
  const parametersChanges = [overrides.length ? t(locale, 'chat.overrides', { keys: overrides.join(', ') }) : null, systemPromptSet ? t(locale, 'chat.params.changed_system') : null, canPreview && !showDenoising ? t(locale, 'chat.denoising.hidden') : null].filter((part): part is string => part !== null);
  const parametersChanged = parametersChanges.length > 0;
  const headerActions = <>
    <span className="chat-scope-tool" data-changed={parametersChanged || undefined}>
      <IconButton label={t(locale, 'chat.settings.title')} icon="parameters" aria-haspopup="dialog" aria-expanded={parametersOpen} aria-describedby={parametersChanged ? parametersDescriptionId : undefined} onClick={() => setParametersOpen(true)} data-testid="chat-settings-open" />
      {parametersChanged ? <span id={parametersDescriptionId} className="sr-only" data-testid="chat-overrides">{parametersChanges.join(' · ')}</span> : null}
    </span>
    <span className="chat-scope-tool" data-changed={privacyChanged || undefined}>
      <IconButton label={t(locale, 'chat.privacy.summary')} icon="privacy" aria-haspopup="dialog" aria-expanded={privacyOpen} aria-describedby={privacyChanged ? privacyDescriptionId : undefined} onClick={() => setPrivacyOpen(true)} data-testid="chat-privacy-open" />
      {privacyChanged ? <span id={privacyDescriptionId} className="sr-only" data-testid="chat-privacy-changed">{t(locale, 'chat.privacy.changed')}</span> : null}
    </span>
  </>;
  const newButton = <Button icon="add" onClick={create} disabled={locked || atLimit} data-testid={testId('chat.new_conversation')}>{t(locale, 'chat.new_conversation')}</Button>;
  const editBody = t(locale, 'chat.transcript.edit.confirm.body') + (hasDraft ? ` ${t(locale, 'chat.draft.discard.note')}` : '');
  return <div className="chat-screen">
    <PageHeader title={t(locale, 'chat.title')} titleTestId={testId('chat.title')} description={t(locale, 'chat.intro')} actions={headerActions} />
    <div className="chat-panes" data-pane={pane}>
      <nav className="chat-list-pane" aria-label={t(locale, 'chat.list.label')} ref={listPaneRef}>
        <div className="chat-list-head">
          {/* A disabled button does not reliably get hover, so the list also says why it is disabled. */}
          {atLimit ? <Tooltip content={t(locale, 'chat.list.limit')}>{newButton}</Tooltip> : newButton}
          <IconButton className="chat-pane-toggle" label={t(locale, 'chat.list.back')} icon="chat" onClick={() => showPane('conversation')} data-testid="chat-list-back" />
        </div>
        <ConversationList locale={locale} conversations={conversations} currentId={currentId} disabled={locked} atLimit={atLimit} onSelect={select} onRename={rename} onDelete={(id) => { const item = conversations.find((entry) => entry.id === id); if (item && !locked) setPendingDelete({ id, title: item.title }); }} listRef={listRef} />
      </nav>
      <section className="chat-conversation" aria-labelledby={titleId} ref={conversationRef}>
        <header className="chat-conversation-header">
          <IconButton className="chat-pane-toggle" label={t(locale, 'chat.list.open')} icon="list" onClick={() => showPane('list')} data-testid="chat-list-open" />
          <h2 className="chat-conversation-title" id={titleId}>{current?.title ?? t(locale, 'chat.conversation.default_title')}</h2>
        </header>
        <MessageList turns={current?.turns ?? []} onEdit={(index) => {
          if (locked || current === null) return;
          const turn = current.turns[index];
          if (!turn) return;
          setPendingEdit({ conversationId: current.id, turnId: turn.id, index });
        }} onReuse={reuse} onRegenerate={regenerate} busy={locked} canSend={canChat} locale={locale} />
        <div className="chat-footer">
          {error ? <ErrorBanner title={t(locale, 'chat.error.title')} body={error} /> : null}
          <Composer locale={locale} textareaRef={composer} draft={draft} onDraftChange={setDraft} images={images} onRemoveImage={(index) => setImages(images.filter((_, position) => index !== position))} canImage={Boolean(canImage)} onAddImages={addImages} picker={<ModelPicker locale={locale} />} disabled={locked} running={busy} canSend={canChat && !locked && draft.trim() !== ''} onSend={() => { void send(); }} onStop={stop} onKeyDown={handleKeyDown} onCompositionStart={() => { composing.current = true; }} onCompositionEnd={() => { composing.current = false; }} />
          <p className="chat-announcement" role="status" aria-live="polite" aria-atomic="true">{announcement}</p>
        </div>
      </section>
    </div>
    <ParametersDialog open={parametersOpen} onClose={() => setParametersOpen(false)} locale={locale} conversation={current} disabled={locked} onConversationChange={updateConversation}
      denoising={canPreview ? <Toggle label={t(locale, 'chat.denoising.show')} hint={t(locale, 'chat.denoising.hint')} checked={showDenoising} onChange={setShowDenoising} testId="chat-show-denoising" /> : null}
      parameters={<TurnParameters defaults={defaults} draft={parameterDraft} onChange={setParameterDraft} locale={locale} />} />
    <PrivacyDialog open={privacyOpen} onClose={() => setPrivacyOpen(false)} locale={locale}>
      <HistoryControls conversations={conversations} busy={busy || imagesBusy} onPending={setHistoryBusy} limits={snapshot.bootstrap?.media_limits} onReplace={(next) => { replaceConversations(next); setCurrentId(null); }} onChanged={setPrivacyChanged} locale={locale} />
    </PrivacyDialog>
    {pendingEdit !== null ? <ConfirmDialog open title={t(locale, 'chat.transcript.edit.confirm.title')} body={editBody} confirmLabel={t(locale, 'chat.transcript.edit.confirm')} cancelLabel={t(locale, 'common.cancel')} closeLabel={t(locale, 'common.close')} tone="danger" testId="chat-edit-dialog" onConfirm={confirmEdit} onClose={() => setPendingEdit(null)} /> : null}
    {pendingRegenerate !== null ? <ConfirmDialog open title={t(locale, 'chat.message.regenerate.confirm.title')} body={t(locale, 'chat.message.regenerate.confirm.body')} confirmLabel={t(locale, 'chat.message.regenerate.confirm')} cancelLabel={t(locale, 'common.cancel')} closeLabel={t(locale, 'common.close')} tone="danger" testId="chat-regenerate-dialog" onConfirm={confirmRegenerate} onClose={() => setPendingRegenerate(null)} /> : null}
    {pendingDelete !== null ? <ConfirmDialog open title={t(locale, 'chat.list.delete.confirm.title', { title: pendingDelete.title })} body={t(locale, 'chat.list.delete.confirm.body')} confirmLabel={t(locale, 'chat.list.delete.confirm')} cancelLabel={t(locale, 'common.cancel')} closeLabel={t(locale, 'common.close')} tone="danger" testId="chat-delete-conversation-dialog" onConfirm={confirmDelete} onClose={() => setPendingDelete(null)} /> : null}
    {confirmation}
  </div>;
}
