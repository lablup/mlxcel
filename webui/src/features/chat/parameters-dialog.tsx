// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// The conversation-scoped dialogs behind the two header tools: Parameters (the current
// conversation's system prompt and the next-turn overrides) and Local history and privacy.
// Both are the shared Dialog primitive, which keeps its body mounted while closed, so the
// local-history persistence inside the privacy dialog keeps running.
import React, { useId } from 'react';
import { Dialog, Link, TextAreaField } from '../../design-system/primitives';
import { t, type Locale } from '../../i18n/catalog';
import type { ChatConversation } from './history';
import { MAX_PROMPT_CHARACTERS } from './stream';

export interface ParametersDialogProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly locale: Locale;
  /** The current conversation, or the blank one its first edit stores. */
  readonly conversation: ChatConversation;
  readonly disabled: boolean;
  readonly onConversationChange: (next: ChatConversation) => void;
  /** Why the last edit of the system prompt was not kept, or null. */
  readonly problem: string | null;
  /** The Show denoising control; null while the selected model has no previews. */
  readonly denoising: React.ReactNode;
  /** The next-turn overrides (TurnParameters). */
  readonly parameters: React.ReactNode;
}

export function ParametersDialog(props: ParametersDialogProps): React.JSX.Element {
  const { locale, conversation } = props;
  const conversationId = useId();
  const parametersId = useId();
  const problemId = useId();
  const [samplingBefore, samplingAfter = ''] = t(locale, 'chat.settings.sampling').split('{link}');
  return <Dialog open={props.open} onClose={props.onClose} title={t(locale, 'chat.settings.title')} closeLabel={t(locale, 'common.close')} testId="chat-settings-drawer" size="medium">
    <div className="chat-settings">
      <section className="chat-settings-section" aria-labelledby={conversationId}>
        <h3 id={conversationId}>{t(locale, 'chat.settings.summary')}</h3>
        <TextAreaField label={t(locale, 'chat.settings.system_prompt')} value={conversation.systemPrompt} maxLength={MAX_PROMPT_CHARACTERS} disabled={props.disabled} describedBy={props.problem === null ? undefined : problemId} onChange={(systemPrompt) => props.onConversationChange({ ...conversation, systemPrompt })} />
        {props.problem === null ? null : <p id={problemId} className="chat-settings-problem" role="alert">{props.problem}</p>}
        {props.denoising}
        <p>{samplingBefore}<Link href="#settings/requests">{t(locale, 'nav.settings')}</Link>{samplingAfter}</p>
      </section>
      <section className="chat-settings-section" aria-labelledby={parametersId}>
        <h3 id={parametersId}>{t(locale, 'chat.params.summary')}</h3>
        {props.parameters}
      </section>
    </div>
  </Dialog>;
}

export function PrivacyDialog({ open, onClose, locale, children }: { open: boolean; onClose: () => void; locale: Locale; children: React.ReactNode }): React.JSX.Element {
  return <Dialog open={open} onClose={onClose} title={t(locale, 'chat.privacy.summary')} closeLabel={t(locale, 'common.close')} testId="chat-privacy-dialog" size="medium">{children}</Dialog>;
}
