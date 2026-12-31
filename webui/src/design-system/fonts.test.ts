// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
// The bundled fonts are unmodified upstream files: the manifest pins each one by hash, the
// stylesheet names every one of them and nothing else, and each file covers its own characters.
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const directory = join(process.cwd(), 'src/design-system/fonts');
const css = readFileSync(join(directory, 'fonts.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
type Font = { name: string; version: string; license: string; release: string; releaseSha256: string; files: { file: string; bytes: number; sha256: string }[] };
const manifest = JSON.parse(readFileSync(join(directory, 'fonts.json'), 'utf8')) as Font[];
const pinned = manifest.flatMap((font) => font.files);

describe('bundled fonts', () => {
  it('match the pinned upstream files byte for byte', () => {
    expect(pinned.length).toBeGreaterThan(0);
    for (const { file, bytes, sha256 } of pinned) {
      const content = readFileSync(join(directory, file));
      expect(content.length, file).toBe(bytes);
      expect(createHash('sha256').update(content).digest('hex'), file).toBe(sha256);
    }
    expect(readdirSync(directory).filter((file) => file.endsWith('.woff2')).sort()).toEqual(pinned.map((item) => item.file).sort());
  });

  it('are each loaded by one @font-face, swapped in, and limited to the characters they cover', () => {
    const faces = Array.from(css.matchAll(/@font-face\s*\{([^}]*)\}/g)).map((match) => match[1]);
    const bundled = faces.filter((face) => face.includes('url('));
    const files = bundled.map((face) => /url\("?\.\/([^")]+)"?\)/.exec(face)?.[1] ?? '');
    expect([...files].sort()).toEqual(pinned.map((item) => item.file).sort());
    for (const face of bundled) {
      expect(face).toMatch(/font-display:\s*swap/);
      expect(face).toMatch(/unicode-range:\s*U\+/i);
    }
    // Korean glyphs sit in files a page without Korean text never requests.
    const korean = bundled.filter((_, index) => files[index].includes('korean'));
    expect(korean.length).toBeGreaterThan(0);
    for (const face of korean) expect(face).not.toMatch(/U\+00(00|20)/i);
  });
});
