// Copyright 2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

export interface SseMessage {
  readonly event: string;
  readonly data: string;
  readonly id: string | null;
  readonly retry: number | null;
}

export interface SseParserOptions {
  readonly maxFrameBytes?: number;
  readonly onMessage: (message: SseMessage) => void;
  readonly onDone?: () => void;
}

const DEFAULT_MAX_FRAME_BYTES = 1024 * 1024;
const LF = 10;
const CR = 13;

export class SseParser {
  private readonly decoder = new TextDecoder('utf-8');
  private readonly maxFrameBytes: number;
  private readonly onMessage: (message: SseMessage) => void;
  private readonly onDone?: () => void;
  /** The text of the line that is still open. */
  private buffered = '';
  private eventName = '';
  private dataLines: string[] = [];
  private id: string | null = null;
  private retry: number | null = null;
  private frameBytes = 0;
  /** The last chunk ended in a carriage return, so a line feed that opens the next one ends no line. */
  private afterReturn = false;
  private ended = false;

  get done(): boolean {
    return this.ended;
  }

  constructor(options: SseParserOptions) {
    this.maxFrameBytes = options.maxFrameBytes ?? DEFAULT_MAX_FRAME_BYTES;
    this.onMessage = options.onMessage;
    this.onDone = options.onDone;
  }

  /**
   * Each byte is searched and decoded once, however the lines fall on the chunks, and counts toward
   * the frame it belongs to: a browser that was busy can hand over many frames in one chunk.
   */
  push(chunk: Uint8Array): void {
    if (this.ended || chunk.length === 0) return;
    let start = this.afterReturn && chunk[0] === LF ? 1 : 0;
    this.afterReturn = false;
    let lf = chunk.indexOf(LF, start);
    let cr = chunk.indexOf(CR, start);
    while (!this.ended && (lf !== -1 || cr !== -1)) {
      const end = lf === -1 || (cr !== -1 && cr < lf) ? cr : lf;
      this.take(chunk.subarray(start, end + 1));
      const line = this.buffered.slice(0, -1);
      this.buffered = '';
      start = end + 1;
      if (end === cr && start === chunk.length) this.afterReturn = true;
      if (end === cr && chunk[start] === LF) start++;
      if (lf !== -1 && lf < start) lf = chunk.indexOf(LF, start);
      if (cr !== -1 && cr < start) cr = chunk.indexOf(CR, start);
      this.consumeLine(line);
    }
    if (!this.ended) this.take(chunk.subarray(start));
  }

  close(): void {
    if (this.ended) return;
    this.buffered += this.decoder.decode();
    if (this.buffered.length > 0) {
      this.consumeLine(this.buffered);
      this.buffered = '';
    }
    this.dispatch();
  }

  private take(bytes: Uint8Array): void {
    this.frameBytes += bytes.byteLength;
    if (this.frameBytes > this.maxFrameBytes) throw new Error('SSE frame exceeded the configured byte limit.');
    this.buffered += this.decoder.decode(bytes, { stream: true });
  }

  private consumeLine(line: string): void {
    if (line.length === 0) {
      this.dispatch();
      return;
    }
    if (line.startsWith(':')) return;
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    const raw = colon === -1 ? '' : line.slice(colon + 1);
    const value = raw.startsWith(' ') ? raw.slice(1) : raw;
    if (field === 'event') this.eventName = value;
    else if (field === 'data') this.dataLines.push(value);
    else if (field === 'id') this.id = value;
    else if (field === 'retry' && /^\d+$/.test(value)) this.retry = Number(value);
  }

  private dispatch(): void {
    if (this.dataLines.length === 0) {
      this.eventName = '';
      this.retry = null;
      this.frameBytes = 0;
      return;
    }
    const data = this.dataLines.join('\n');
    const event = this.eventName.length === 0 ? 'message' : this.eventName;
    this.eventName = '';
    this.dataLines = [];
    this.frameBytes = 0;
    if (data === '[DONE]') {
      this.ended = true;
      this.onDone?.();
      return;
    }
    this.onMessage({ event, data, id: this.id, retry: this.retry });
    this.retry = null;
  }
}

export function splitUtf8(text: string, chunkSizes: readonly number[]): Uint8Array[] {
  const bytes = new TextEncoder().encode(text);
  const chunks: Uint8Array[] = [];
  let offset = 0;
  let index = 0;
  while (offset < bytes.length) {
    const requested = chunkSizes[index % chunkSizes.length] ?? bytes.length;
    const size = Math.max(1, Math.min(requested, bytes.length - offset));
    chunks.push(bytes.slice(offset, offset + size));
    offset += size;
    index += 1;
  }
  return chunks;
}
