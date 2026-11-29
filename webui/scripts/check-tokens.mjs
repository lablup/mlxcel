#!/usr/bin/env node
// Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
/* global process, console, URL */
/**
 * Design-token gate (#3525). Fails when a WebUI stylesheet steps outside the
 * token grammar of docs/webui/design-system.md:
 *
 *   unresolved-token   a var(--x) read that some theme family (`mlxcel`,
 *                      `glass`) or color scheme (`light`, `dark`) leaves
 *                      undefined, so that combination renders the property's
 *                      initial value instead of the design;
 *   padding-in-gap     a padding-ladder token (--mx-padding-*) in a gap,
 *                      margin or inset declaration;
 *   gap-in-padding     a gap-ladder token (--mx-gap-*) in a padding
 *                      declaration ("Spacing": padding reads the padding
 *                      ladder; gap, margin and inset read the gap ladder);
 *   raw-hex            a hex color in product CSS outside the token
 *                      definition layer;
 *   raw-font-size      a literal font size (a length, a percentage or a
 *                      size keyword) in product CSS, where the type scale
 *                      tokens belong;
 *   allow-without-reason  a design-token-allow marker with no reason.
 *
 * Resolution. A token resolves for a (family, scheme) cell when some
 * declaration that applies in that cell defines it. Definitions come from the
 * stylesheets the app actually loads: the import chain of the three entries
 * (src/ui-common-entry.css with the ui-common and Astryx package CSS it
 * imports, src/design-system/themes/index.css with the built Astryx themes,
 * and src/app.css), plus every product stylesheet under src/. A declaration
 * covers the cells its context allows: `@scope ([data-astryx-theme="..."])`
 * (the built themes) and `[data-theme-family]`, `[data-astryx-theme]` and
 * `[data-theme]` attribute selectors narrow it (a selector list covers the
 * union of its selectors, nesting intersects, a selector inside :not() does
 * not narrow); `@property` with an initial value covers every cell. No other
 * condition is a dimension of this check: an @media or @supports block, a
 * class, or another attribute (data-glass-intensity, data-high-contrast) is
 * assumed to match, since the gate is about theme coverage, not about which
 * component is on screen. A read needs the cells of its own rule's context,
 * so a glass-only token may be read inside a glass-only rule.
 *
 * A fallback counts: var(--a, <fallback>) resolves in a cell when --a does or
 * the fallback does. A fallback without var() always resolves; one with var()
 * resolves where each of its own reads does, recursively.
 *
 * Scope of the literal rules. Product CSS is every stylesheet under src/
 * except the generated themes/built/. Hex colors are allowed only in custom
 * property declarations of the token definition layer, the product theme
 * files src/design-system/themes/*.css; everywhere else a color is a token.
 * The ladder and font-size rules apply to all product CSS. Reads in TypeScript
 * sources (a 'var(--x)' string) are checked for resolution too.
 *
 * Escape hatch: a written reason on the same line, or alone on the line
 * before it (a line that holds nothing but the comment),
 *
 *     design-token-allow: the root font size defines the rem scale
 *
 * inside a comment. The reason is mandatory, so an exemption is a sentence
 * someone defends in review rather than a silent bypass.
 *
 * Usage:
 *   pnpm --dir webui run check:tokens
 *
 * Exit code 1 on any violation; under CI each violation is also printed as a
 * GitHub ::error annotation on the offending line.
 */

import { existsSync, readdirSync, readFileSync, lstatSync, realpathSync } from 'node:fs';
import { dirname, extname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import { ASTRYX_THEME_NAMES, COLOR_SCHEMES, THEME_FAMILIES } from '../src/design-system/theme.ts';
import { attributeMatches } from './check-theme-selectors.mjs';

const ENTRY_STYLESHEETS = ['src/ui-common-entry.css', 'src/design-system/themes/index.css', 'src/app.css'];
const BUILT_THEMES_DIR = 'src/design-system/themes/built/';
const THEME_DEFINITION_DIR = 'src/design-system/themes/';
const SCRIPT_EXTENSIONS = new Set(['.ts', '.tsx']);
const ALLOW_MARKER = 'design-token-allow';
/** A reason must start with something other than a comment delimiter, so a bare marker does not read its own closing delimiter. */
const ALLOW_RE = /design-token-allow:\s*([^\s*/][^*\n]*)/;
const PADDING_PROPERTY = /^(?:scroll-)?padding(?:-[a-z-]+)?$/;
const GAP_PROPERTY = /^(?:(?:row-|column-)?gap|(?:scroll-)?margin(?:-[a-z-]+)?|inset(?:-[a-z-]+)?)$/;
const HEX_RE = /#[0-9a-fA-F]{3,8}\b/;
const LENGTH_RE = /(?:^|[\s(,/])[-+]?(?:\d+\.?\d*|\.\d+)(?:px|r?em|%|pt|pc|cm|mm|in|q|vw|vh|vmin|vmax|vi|vb|[sld]vh|[sld]vw|ch|ex|cap|ic|r?lh|cq[whib]|cqmin|cqmax)(?![\w-])/i;
const SIZE_KEYWORD_RE = /(?:^|\s)(?:xx-small|x-small|small|medium|large|x-large|xx-large|xxx-large|smaller|larger|math)(?:$|\s)/i;

/** Every (family, scheme) cell the app can be in. */
export function allCells(families = THEME_FAMILIES, schemes = COLOR_SCHEMES) {
  return families.flatMap((family) => schemes.map((scheme) => `${family}/${scheme}`));
}

/** Byte offset to 1-indexed line, via binary search over precomputed starts. */
function lineIndex(source) {
  const starts = [0];
  for (let index = 0; index < source.length; index += 1) if (source[index] === '\n') starts.push(index + 1);
  return (offset) => {
    let low = 0;
    let high = starts.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (starts[middle] <= offset) low = middle;
      else high = middle - 1;
    }
    return low + 1;
  };
}

/** Replaces comments (and string contents) with spaces, keeping newlines, so offsets and lines hold. */
function blankComments(css) {
  let out = '';
  let index = 0;
  while (index < css.length) {
    if (css[index] === '/' && css[index + 1] === '*') {
      const end = css.indexOf('*/', index + 2);
      const stop = end === -1 ? css.length : end + 2;
      out += css.slice(index, stop).replace(/[^\n]/g, ' ');
      index = stop;
    } else {
      out += css[index];
      index += 1;
    }
  }
  return out;
}

/** The index just past the parenthesis that closes the one opened at `open`. */
function closeParen(text, open) {
  let depth = 0;
  for (let index = open; index < text.length; index += 1) {
    if (text[index] === '(') depth += 1;
    else if (text[index] === ')') {
      depth -= 1;
      if (depth === 0) return index + 1;
    }
  }
  return text.length;
}

/** Top-level var() reads in a value: [{ name, fallback, offset }]; a fallback keeps its own nested reads. */
export function varReads(value) {
  const reads = [];
  const re = /var\(\s*(--[A-Za-z0-9_-]+)\s*/g;
  let match;
  while ((match = re.exec(value)) !== null) {
    const open = match.index + 3;
    const end = closeParen(value, open);
    const inner = value.slice(open + 1, end - 1);
    const comma = inner.indexOf(',');
    reads.push({ name: match[1], fallback: comma === -1 ? undefined : inner.slice(comma + 1), offset: match.index });
    re.lastIndex = end;
  }
  return reads;
}

function stripVars(value) {
  let out = value;
  for (;;) {
    const start = out.indexOf('var(');
    if (start === -1) return out;
    out = `${out.slice(0, start)} ${out.slice(closeParen(out, start + 3))}`;
  }
}

/** Removes the argument of every :not(), :is()-free: a selector negated is not a condition the rule needs. */
function stripNegations(selector) {
  let out = selector;
  for (;;) {
    const start = out.indexOf(':not(');
    if (start === -1) return out;
    out = `${out.slice(0, start)}${out.slice(closeParen(out, start + 4))}`;
  }
}

function splitTopLevel(text, separator) {
  const parts = [];
  let depth = 0;
  let start = 0;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '(' || char === '[') depth += 1;
    else if (char === ')' || char === ']') depth -= 1;
    else if (char === separator && depth === 0) {
      parts.push(text.slice(start, index));
      start = index + 1;
    }
  }
  parts.push(text.slice(start));
  return parts;
}

const THEME_ATTRIBUTE_RE = /\[\s*(data-theme-family|data-astryx-theme|data-theme)\s*([~|^$*]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\s\]"']+))\s*([iIsS])?\s*\]/g;

/** The cells one selector can match, given the cells around it. */
function selectorCells(selector, cells, world) {
  let out = cells;
  for (const match of stripNegations(selector).matchAll(THEME_ATTRIBUTE_RE)) {
    const value = match[3] ?? match[4] ?? match[5] ?? '';
    const caseInsensitive = match[6] === 'i' || match[6] === 'I';
    const ok = (candidate) => attributeMatches(match[2], value, caseInsensitive, candidate);
    out = out.filter((cell) => {
      const [family, scheme] = cell.split('/');
      if (match[1] === 'data-theme') return ok(scheme);
      if (match[1] === 'data-theme-family') return ok(family);
      return ok(world.astryxThemes[family]);
    });
  }
  return out;
}

function preludeCells(prelude, cells, world) {
  const union = new Set();
  for (const selector of splitTopLevel(prelude, ',')) for (const cell of selectorCells(selector, cells, world)) union.add(cell);
  return [...union];
}

/**
 * Walks one stylesheet: every declaration with its offset and the cells its
 * context allows, the @import specifiers, and the names @property registers.
 */
export function parseStylesheet(source, world) {
  const css = blankComments(source);
  const declarations = [];
  const imports = [];
  const properties = [];
  const walk = (start, end, cells, keyframe = false) => {
    let index = start;
    let segment = start;
    while (index < end) {
      const char = css[index];
      if (char === '(') {
        index = closeParen(css, index);
        continue;
      }
      if (char === '"' || char === "'") {
        const close = css.indexOf(char, index + 1);
        index = close === -1 ? end : close + 1;
        continue;
      }
      if (char === ';' || char === '}') {
        const text = css.slice(segment, index);
        const trimmed = text.trim();
        if (trimmed.startsWith('@import')) {
          const match = /@import\s+(?:url\(\s*)?(['"]?)([^'")\s;]+)\1/.exec(trimmed);
          if (match) imports.push(match[2]);
        } else if (trimmed && !trimmed.startsWith('@')) {
          const colon = text.indexOf(':');
          if (colon !== -1) {
            const property = text.slice(0, colon).trim().toLowerCase();
            const offset = segment + text.indexOf(text.trimStart()[0] ?? '');
            declarations.push({ property, value: text.slice(colon + 1).replace(/!important\s*$/i, '').trim(), offset, valueOffset: segment + colon + 1, cells, keyframe });
          }
        }
        index += 1;
        segment = index;
        continue;
      }
      if (char === '{') {
        const prelude = css.slice(segment, index).trim();
        let depth = 1;
        let close = index + 1;
        while (close < end && depth > 0) {
          if (css[close] === '{') depth += 1;
          else if (css[close] === '}') depth -= 1;
          close += 1;
        }
        let inner = cells;
        if (prelude.startsWith('@scope')) {
          const open = prelude.indexOf('(');
          if (open !== -1) inner = preludeCells(prelude.slice(open + 1, closeParen(prelude, open) - 1), cells, world);
        } else if (prelude.startsWith('@property')) {
          const name = prelude.slice('@property'.length).trim();
          if (/initial-value\s*:/.test(css.slice(index, close))) properties.push(name);
        } else if (!prelude.startsWith('@')) {
          inner = preludeCells(prelude, cells, world);
        }
        // A keyframe's reads are checked like any other; its custom properties animate a value and define nothing.
        if (!prelude.startsWith('@property')) walk(index + 1, close - 1, inner, keyframe || /^@(?:-[a-z]+-)?keyframes\b/.test(prelude));
        index = close;
        segment = index;
        continue;
      }
      index += 1;
    }
    const text = css.slice(segment, end);
    const colon = text.indexOf(':');
    if (text.trim() && colon !== -1 && !text.trim().startsWith('@')) {
      declarations.push({ property: text.slice(0, colon).trim().toLowerCase(), value: text.slice(colon + 1).trim(), offset: segment + text.indexOf(text.trimStart()[0]), valueOffset: segment + colon + 1, cells, keyframe });
    }
  };
  walk(0, css.length, world.cells);
  return { declarations, imports, properties };
}

/** Resolves a bare package specifier the way the bundler does: up the tree to node_modules, then the exports map. */
function resolvePackageSpecifier(fromFile, specifier) {
  const parts = specifier.split('/');
  const nameLength = specifier.startsWith('@') ? 2 : 1;
  const name = parts.slice(0, nameLength).join('/');
  const subpath = parts.length > nameLength ? `./${parts.slice(nameLength).join('/')}` : '.';
  let directory = dirname(fromFile);
  for (;;) {
    const candidate = join(directory, 'node_modules', name);
    if (existsSync(join(candidate, 'package.json'))) {
      const root = realpathSync(candidate);
      const manifest = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
      const pick = (entry) => (typeof entry === 'string' ? entry : entry && typeof entry === 'object' ? pick(entry.style ?? entry.import ?? entry.browser ?? entry.default ?? entry.require) : undefined);
      const exportsMap = manifest.exports && typeof manifest.exports === 'object' ? manifest.exports : {};
      let target = pick(exportsMap[subpath]);
      if (target === undefined) {
        for (const [key, entry] of Object.entries(exportsMap)) {
          const star = key.indexOf('*');
          if (star === -1 || !subpath.startsWith(key.slice(0, star)) || !subpath.endsWith(key.slice(star + 1))) continue;
          const filled = subpath.slice(star, subpath.length - (key.length - star - 1));
          target = pick(entry)?.replace('*', filled);
          if (target !== undefined) break;
        }
      }
      return join(root, target ?? subpath);
    }
    const parent = dirname(directory);
    if (parent === directory) return undefined;
    directory = parent;
  }
}

/** Reads every stylesheet the entries load, following @import across packages; paths are absolute. */
export function collectLoadedStylesheets(webuiRoot, entries = ENTRY_STYLESHEETS) {
  const seen = new Map();
  const visit = (file) => {
    if (seen.has(file) || !existsSync(file)) return;
    const source = readFileSync(file, 'utf8');
    seen.set(file, source);
    for (const match of blankComments(source).matchAll(/@import\s+(?:url\(\s*)?(['"])([^'"]+)\1/g)) {
      const specifier = match[2];
      const target = specifier.startsWith('.') || specifier.startsWith('/') ? resolve(dirname(file), specifier) : resolvePackageSpecifier(file, specifier);
      if (target) visit(target);
    }
  };
  for (const entry of entries) visit(join(webuiRoot, entry));
  return seen;
}

/** True when the line holds nothing but comments (CSS, line or JSX comments). */
function isCommentOnly(line) {
  return line.replace(/\/\*.*?\*\//g, '').replace(/\/\/.*$/, '').replace(/[{}]/g, '').trim() === '' && /\/\*|\/\//.test(line);
}

function makeWorld(options) {
  const families = options.families ?? THEME_FAMILIES;
  const schemes = options.schemes ?? COLOR_SCHEMES;
  return { cells: allCells(families, schemes), astryxThemes: options.astryxThemes ?? ASTRYX_THEME_NAMES };
}

/**
 * Finds every violation. `sources` are the WebUI's own files ({ path, source },
 * paths relative to webui/ with forward slashes); `loaded` are the extra
 * stylesheets the entries pull in from packages, which only define tokens.
 * Exported so the spec can drive it without touching the filesystem.
 */
export function findTokenViolations(sources, loaded = [], options = {}) {
  const world = makeWorld(options);
  const coverage = new Map();
  const cover = (name, cells) => {
    const set = coverage.get(name) ?? new Set();
    for (const cell of cells) set.add(cell);
    coverage.set(name, set);
  };
  const parsed = new Map();
  for (const file of [...loaded, ...sources.filter((source) => source.path.endsWith('.css'))]) {
    const sheet = parseStylesheet(file.source, world);
    parsed.set(file, sheet);
    for (const declaration of sheet.declarations) if (declaration.property.startsWith('--') && !declaration.keyframe) cover(declaration.property, declaration.cells);
    for (const name of sheet.properties) cover(name, world.cells);
  }
  const resolvedCells = (name, fallback, cells, depth = 0) => {
    const own = coverage.get(name) ?? new Set();
    let out = cells.filter((cell) => own.has(cell));
    if (fallback !== undefined && depth < 16) {
      const nested = varReads(fallback);
      let fromFallback = cells;
      for (const read of nested) fromFallback = resolvedCells(read.name, read.fallback, fromFallback, depth + 1);
      out = [...new Set([...out, ...fromFallback])];
    }
    return out;
  };

  const violations = [];
  for (const file of sources) {
    const { path, source } = file;
    const lines = source.split('\n');
    const toLine = lineIndex(source);
    const report = (offset, rule, message) => {
      const line = toLine(offset);
      const own = lines[line - 1] ?? '';
      const above = lines[line - 2] ?? '';
      // A marker trailing a declaration exempts that line only; one above must stand alone.
      const allow = ALLOW_RE.exec(own) ?? (isCommentOnly(above) ? ALLOW_RE.exec(above) : null);
      if (rule !== 'allow-without-reason' && allow && allow[1].trim().length > 0) return;
      violations.push({ path, line, rule, message, text: own.trim().slice(0, 200) });
    };
    lines.forEach((text, index) => {
      if (text.includes(ALLOW_MARKER) && !ALLOW_RE.test(text)) violations.push({ path, line: index + 1, rule: 'allow-without-reason', message: `${ALLOW_MARKER} needs a written reason after the colon ("${ALLOW_MARKER}: <reason>"); a bare marker exempts nothing.`, text: text.trim().slice(0, 200) });
    });
    const checkRead = (read, cells, offset) => {
      const missing = cells.filter((cell) => !resolvedCells(read.name, read.fallback, cells).includes(cell));
      if (missing.length > 0) report(offset, 'unresolved-token', `var(${read.name}) is not defined for ${missing.join(', ')} (family/scheme), so that theme renders the property's initial value. Define it for every family and scheme, read a token that is, or give the read a fallback.`);
    };

    if (path.endsWith('.css')) {
      if (path.startsWith(BUILT_THEMES_DIR)) continue;
      const definitionLayer = path.startsWith(THEME_DEFINITION_DIR);
      for (const declaration of parsed.get(file).declarations) {
        const { property, value, valueOffset, cells } = declaration;
        for (const read of varReads(value)) checkRead(read, cells, valueOffset);
        if (GAP_PROPERTY.test(property) && /var\(\s*--mx-padding-/.test(value)) {
          report(declaration.offset, 'padding-in-gap', `${property} reads a padding-ladder token (--mx-padding-*); gap, margin and inset read the gap ladder (--mx-gap-*), docs/webui/design-system.md#spacing.`);
        }
        if (PADDING_PROPERTY.test(property) && /var\(\s*--mx-gap-/.test(value)) {
          report(declaration.offset, 'gap-in-padding', `${property} reads a gap-ladder token (--mx-gap-*); padding reads the padding ladder (--mx-padding-*), docs/webui/design-system.md#spacing.`);
        }
        if (HEX_RE.test(value.replace(/url\([^)]*\)/g, '')) && !(definitionLayer && property.startsWith('--'))) {
          report(declaration.offset, 'raw-hex', `${property}: ${value} carries a raw hex color. Read a color token; a new color is defined once, as a custom property in ${THEME_DEFINITION_DIR}*.css or the palette.`);
        }
        if (property === 'font-size' || property === 'font') {
          const rest = stripVars(value);
          if (LENGTH_RE.test(rest) || (property === 'font-size' && SIZE_KEYWORD_RE.test(rest))) {
            report(declaration.offset, 'raw-font-size', `${property}: ${value} sets a literal size. Read the type scale (--font-size-*, --text-*-size), docs/webui/design-system.md#type-scale.`);
          }
        }
      }
    } else if (SCRIPT_EXTENSIONS.has(extname(path))) {
      for (const read of varReads(source)) checkRead(read, world.cells, read.offset);
    }
  }
  return violations.sort((left, right) => (left.path === right.path ? left.line - right.line : left.path < right.path ? -1 : 1));
}

function collectFiles(directory, files) {
  for (const entry of readdirSync(directory)) {
    if (entry === 'node_modules' || entry.startsWith('.')) continue;
    const full = join(directory, entry);
    // lstat, so a symlinked directory (possibly a loop) is not followed.
    if (lstatSync(full).isDirectory()) collectFiles(full, files);
    else if (entry.endsWith('.css') || (SCRIPT_EXTENSIONS.has(extname(entry)) && !/\.test\.tsx?$/.test(entry))) files.push(full);
  }
  return files;
}

/** The WebUI's own stylesheets and TypeScript sources under src/; paths come back relative to webui/. */
export function collectSources(webuiRoot) {
  return collectFiles(join(webuiRoot, 'src'), []).map((full) => ({ path: relative(webuiRoot, full).split(sep).join('/'), source: readFileSync(full, 'utf8') }));
}

/** The stylesheets loaded from outside src/ (the ui-common and Astryx packages), which only define tokens. */
export function collectPackageStylesheets(webuiRoot) {
  const src = join(webuiRoot, 'src') + sep;
  return [...collectLoadedStylesheets(webuiRoot)].filter(([file]) => !file.startsWith(src)).map(([file, source]) => ({ path: file, source }));
}

function main() {
  const webuiRoot = resolve(fileURLToPath(new URL('.', import.meta.url)), '..');
  const sources = collectSources(webuiRoot);
  const loaded = collectPackageStylesheets(webuiRoot);
  if (!sources.some((source) => source.path.startsWith(BUILT_THEMES_DIR)) || loaded.length === 0) {
    console.error('Token check: the built themes or the package stylesheets were not found (run `pnpm install`). Refusing to pass, since every token would look undefined or every check absent.');
    process.exit(1);
  }
  const violations = findTokenViolations(sources, loaded);
  const stylesheets = sources.filter((source) => source.path.endsWith('.css')).length;
  if (violations.length === 0) {
    console.log(`Design tokens: ${stylesheets} stylesheet(s) and ${sources.length - stylesheets} TypeScript file(s) checked against ${loaded.length} package stylesheet(s), families (${THEME_FAMILIES.join(', ')}) and schemes (${COLOR_SCHEMES.join(', ')}); every token resolves, the ladders hold, and no raw hex or font size.`);
    process.exit(0);
  }
  console.error(`\nToken check failed: ${violations.length} violation(s).\n`);
  for (const violation of violations) {
    console.error(`  webui/${violation.path}:${violation.line}  [${violation.rule}] ${violation.text}`);
    console.error(`    ${violation.message}\n`);
  }
  if (process.env.CI === 'true' || process.env.CI === '1') {
    for (const violation of violations) console.error(`::error file=webui/${violation.path},line=${violation.line}::${violation.message}`);
  }
  process.exit(1);
}

// Node resolves symlinks for import.meta.url, so compare real paths: a run through a symlinked path must not skip the check silently.
function realPath(path) {
  try {
    return realpathSync(path);
  } catch {
    return resolve(path);
  }
}
const invokedDirectly = import.meta.url.startsWith('file:') && Boolean(process.argv[1]) && realPath(process.argv[1]) === realPath(fileURLToPath(import.meta.url));
if (invokedDirectly) main();
