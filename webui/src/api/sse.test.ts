import { describe, expect, it } from 'vitest';
import { SseParser, splitUtf8, type SseMessage } from './sse';

function parse(text: string, chunks: readonly number[]): { messages: SseMessage[]; done: boolean } {
  const messages: SseMessage[] = [];
  let done = false;
  const parser = new SseParser({ onMessage: (message) => messages.push(message), onDone: () => { done = true; }, maxFrameBytes: 128 });
  for (const chunk of splitUtf8(text, chunks)) parser.push(chunk);
  parser.close();
  return { messages, done };
}

describe('fetch SSE parser', () => {
  it('decodes byte-split multibyte CJK and CRLF frames', () => {
    const result = parse('id: 1\r\nevent: reasoning\r\ndata: {"delta":"안녕"}\r\n\r\n', [1, 2, 3]);
    expect(result.messages).toEqual([{ event: 'reasoning', data: '{"delta":"안녕"}', id: '1', retry: null }]);
  });

  it('preserves distinct content, reasoning, tool and usage event frames', () => {
    const result = parse('event: reasoning\ndata: r\n\nevent: content\ndata: c\n\nevent: tool\ndata: t\n\nevent: usage\ndata: u\n\n', [5]);
    expect(result.messages.map((message) => `${message.event}:${message.data}`)).toEqual(['reasoning:r', 'content:c', 'tool:t', 'usage:u']);
  });

  it('ignores keepalive comments and honors DONE without emitting a fake message', () => {
    const result = parse(': keepalive\n\ndata: [DONE]\n\n', [4]);
    expect(result.messages).toHaveLength(0);
    expect(result.done).toBe(true);
  });

  it('joins multiline data and reports retry', () => {
    const result = parse('retry: 250\ndata: one\ndata: two\n\n', [2]);
    expect(result.messages[0]).toEqual({ event: 'message', data: 'one\ntwo', id: null, retry: 250 });
  });

  it('rejects oversized frames before dispatch', () => {
    const parser = new SseParser({ maxFrameBytes: 8, onMessage: () => undefined });
    expect(() => parser.push(new TextEncoder().encode('data: too long\n\n'))).toThrow(/byte limit/);
  });

  it('counts the limit per frame, not per chunk', () => {
    // Safari hands over everything that arrived while the page was busy as one chunk.
    const frame = 'data: 12345678\n\n';
    const messages: SseMessage[] = [];
    const parser = new SseParser({ maxFrameBytes: frame.length, onMessage: (message) => messages.push(message) });
    parser.push(new TextEncoder().encode(frame.repeat(20)));
    expect(messages).toHaveLength(20);
    expect(() => parser.push(new TextEncoder().encode(`${frame}data: 1234567890\n\n`))).toThrow(/byte limit/);
    expect(messages).toHaveLength(21);
  });

  it('reads the same frames however lines, characters and chunks fall', () => {
    const text = '\uFEFFid: 7\r\ndata: 안녕 👋\r\ndata:\r\n\r\n: ping\r\rdata: a\rdata: b\n\nevent: x\ndata: \uFEFFc\r\n\n\ndata: tail';
    const whole = parse(text, [1024]).messages;
    expect(whole.map((message) => [message.event, message.data])).toEqual([['message', '안녕 👋\n'], ['message', 'a\nb'], ['x', '\uFEFFc'], ['message', 'tail']]);
    for (let size = 1; size < 12; size++) expect(parse(text, [size]).messages).toEqual(whole);
  });

  it('stops at DONE inside a chunk', () => {
    const result = parse('data: 1\n\ndata: [DONE]\n\ndata: late\n\n', [1024]);
    expect(result.done).toBe(true);
    expect(result.messages.map((message) => message.data)).toEqual(['1']);
  });

  it('searches each part of a stream once, however it is cut', () => {
    // A long preview that arrives in small chunks, then many short lines in one chunk.
    const bytes = new TextEncoder().encode(`data: ${'x'.repeat(500_000)}\n\n${'data: 1\n\n'.repeat(5_000)}`);
    const lengths: number[] = [];
    const parser = new SseParser({ onMessage: (message) => { lengths.push(message.data.length); } });
    let searched = 0;
    const patched = [String.prototype, Object.getPrototypeOf(Uint8Array.prototype) as object].map((prototype) => {
      const real = Reflect.get(prototype, 'indexOf') as (this: ArrayLike<unknown>, value: unknown, from?: number) => number;
      Reflect.set(prototype, 'indexOf', function (this: ArrayLike<unknown>, value: unknown, from = 0): number {
        const at = real.call(this, value, from);
        searched += (at === -1 ? this.length : at + 1) - from;
        return at;
      });
      return () => Reflect.set(prototype, 'indexOf', real);
    });
    try {
      for (let start = 0; start < 500_000; start += 1_000) parser.push(bytes.subarray(start, start + 1_000));
      parser.push(bytes.subarray(500_000));
    } finally { patched.forEach((restore) => restore()); }
    expect([lengths.length, lengths[0]]).toEqual([5_001, 500_000]);
    // Once for each kind of line end, and the field name of each line.
    expect(searched).toBeLessThan(3 * bytes.length);
  });

  it('emits buffered data on midstream close', () => {
    const messages: SseMessage[] = [];
    const parser = new SseParser({ onMessage: (message) => messages.push(message) });
    parser.push(new TextEncoder().encode('event: content\ndata: tail'));
    parser.close();
    expect(messages).toEqual([{ event: 'content', data: 'tail', id: null, retry: null }]);
  });
});
