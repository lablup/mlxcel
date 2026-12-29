// Copyright 2026 Lablup Inc. Licensed under Apache-2.0.
// Turns that asked for denoising previews (`diffusing: true`): every chunk replaces the text.
import { describe, expect, it } from 'vitest';
import { exportConversations, importConversations, type ChatTurn } from './history';
import { appendFrame, buildMessages, completeTurn, MAX_TURN_CHARACTERS } from './stream';

const turn = (patch: Partial<ChatTurn> = {}): ChatTurn => ({ id: 'turn', modelId: 'opaque', inferenceId: 'model', modelRevision: 1, modelName: 'Model', prompt: 'Hi', content: '', reasoning: '', tools: [], status: 'streaming', finishReason: null, usage: null, ttftMs: null, elapsedMs: null, error: null, parameters: {}, images: [], startedAt: 0, preview: { content: '', reasoning: '' }, ...patch });
const frame = (delta: unknown, finish_reason: string | null = null): string => JSON.stringify({ choices: [{ index: 0, delta, finish_reason }] });
// The server sends both channels in every preview, with the `reasoning` alias.
const snapshot = (content: string, reasoning = '', finish: string | null = null): string => frame({ content, reasoning_content: reasoning, reasoning }, finish);
const usage = JSON.stringify({ choices: [], usage: { prompt_tokens: 2, completion_tokens: 4, total_tokens: 6 } });
const play = (frames: readonly string[], start = turn()): ChatTurn => frames.reduce((value, data, index) => appendFrame(value, data, 10 * (index + 1)), start);

describe('denoising previews', () => {
  it('replaces the text with each snapshot, including one that shrinks', () => {
    expect(play([snapshot('The cat sat')]).preview).toEqual({ content: 'The cat sat', reasoning: '' });
    expect(play([snapshot('The cat sat'), snapshot('A dog')]).preview).toEqual({ content: 'A dog', reasoning: '' });
    expect(play([snapshot('The cat sat'), snapshot('')]).preview).toEqual({ content: '', reasoning: '' });
  });
  it('moves text between reasoning and answer in both directions', () => {
    const thinking = play([snapshot('', 'Let me think')]);
    expect(thinking.preview).toEqual({ content: '', reasoning: 'Let me think' });
    const answering = appendFrame(thinking, snapshot('Let me think'), 20);
    expect(answering.preview).toEqual({ content: 'Let me think', reasoning: '' });
    expect(appendFrame(answering, snapshot('', 'Let me think'), 30).preview).toEqual({ content: '', reasoning: 'Let me think' });
  });
  it('takes the answer only from the chunk with a finish reason, and keeps it after the usage chunk', () => {
    const drafts = play([frame({ role: 'assistant' }), snapshot('Draft', 'maybe')]);
    expect(drafts).toMatchObject({ content: '', reasoning: '', finishReason: null, ttftMs: 20 });
    const value = completeTurn(play([snapshot('Final answer', 'sure', 'stop'), usage], drafts), 100);
    expect(value).toMatchObject({ content: 'Final answer', reasoning: 'sure', preview: null, finishReason: 'stop', status: 'complete' });
    expect(value.usage).toEqual({ prompt_tokens: 2, completion_tokens: 4, total_tokens: 6 });
    // Nothing after the committed result replaces it.
    expect(appendFrame(value, snapshot('late'), 110)).toMatchObject({ content: 'Final answer', preview: null });
  });
  it('keeps the snapshot through chunks without text', () => {
    const drafts = play([snapshot('Draft', 'maybe')]);
    for (const data of [usage, frame({}), frame({ role: 'assistant' }), frame({ content: null, reasoning_content: null })]) expect(appendFrame(drafts, data, 20).preview).toEqual({ content: 'Draft', reasoning: 'maybe' });
  });
  it('appends tool calls, which are not part of a snapshot', () => {
    const value = play([snapshot('Looking'), frame({ tool_calls: [{ index: 0, id: 'call', function: { name: 'get', arguments: '{"a":' } }] }), frame({ tool_calls: [{ index: 0, function: { arguments: '1}' } }] }), snapshot('Looking it up.', '', 'tool_calls')]);
    expect(value).toMatchObject({ content: 'Looking it up.', tools: [{ index: 0, id: 'call', name: 'get', arguments: '{"a":1}' }] });
  });
  it('fails rather than completing on a stream that ends without a committed answer', () => {
    const drafts = play([snapshot('Draft')]);
    expect(() => completeTurn(drafts, 20)).toThrow();
    // An append-only stream's finish chunk has no text: the draft must not pass for an answer.
    expect(() => completeTurn(appendFrame(drafts, frame({}, 'stop'), 20), 30)).toThrow();
    expect(() => appendFrame(drafts, JSON.stringify({ error: { message: 'x' } }), 20)).toThrow();
    expect(() => appendFrame(drafts, frame({ content: 3 }), 20)).toThrow();
  });
  it('bounds the shown text, not the repeated and escaped frame around it', () => {
    const half = '\n'.repeat(MAX_TURN_CHARACTERS / 2 - 10);
    expect(play([snapshot(half, half)]).preview?.reasoning).toHaveLength(half.length);
    expect(() => play([snapshot(half, `${half}${'x'.repeat(100)}`)])).toThrow('display limit');
    expect(() => play([snapshot(half, half)], turn({ preview: undefined }))).toThrow('display limit');
  });
  it('sends, saves and exports committed text only', () => {
    const stopped = { ...play([snapshot('Draft', 'maybe')]), status: 'cancelled' as const };
    const done = { ...completeTurn(play([snapshot('Draft'), snapshot('Final', '', 'stop')]), 50), id: 'done' };
    expect(buildMessages('', [stopped, done])).toEqual([{ role: 'user', content: 'Hi' }, { role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Final' }]);
    const json = exportConversations([{ id: 'c', title: 'T', systemPrompt: '', turns: [stopped, done], updatedAt: 1 }]);
    expect(json).not.toMatch(/Draft|maybe|preview/);
    expect(importConversations(json)[0].turns.map((item) => [item.status, item.content])).toEqual([['cancelled', ''], ['complete', 'Final']]);
  });
});
