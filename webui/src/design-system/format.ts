import { t, type Locale } from '../i18n/catalog';

// BCP-47 tags for Intl formatting; these are identifiers, not user-facing copy.
const LOCALE_TAGS: Record<Locale, string> = { en: 'en-US', ko: 'ko-KR' };
export const localeTag = (locale: Locale): string => LOCALE_TAGS[locale];

/** The most keys one `cached` map holds; inserting past it evicts the oldest key first. */
export const CACHE_LIMIT = 32;

/**
 * The cached value for `key`, created on first use. Intl formatters are costly to build and pages
 * format on every poll. Each map is bounded by CACHE_LIMIT, so a caller keyed by server data cannot
 * grow it without end.
 */
export function cached<K, T>(cache: Map<K, T>, key: K, create: () => T): T {
  let value = cache.get(key);
  if (value === undefined) {
    value = create();
    if (cache.size >= CACHE_LIMIT) {
      // A Map iterates in insertion order, so the first key is the oldest.
      const oldest = cache.keys().next();
      if (!oldest.done) cache.delete(oldest.value);
    }
    cache.set(key, value);
  }
  return value;
}

// Keyed by locale and precision: formatBytes uses 0 digits for bytes and 1 above.
const numberFormats = new Map<string, Intl.NumberFormat>();
function numberFormat(locale: Locale, maximumFractionDigits: number): Intl.NumberFormat {
  return cached(numberFormats, `${locale}:${maximumFractionDigits}`, () => new Intl.NumberFormat(localeTag(locale), { maximumFractionDigits }));
}

/** A number as copy: grouped digits in the reader's locale. One in exponent form (1e-25) stays as it is, or it would read as 0. Values that are read back (inputs, wire spellings) stay plain. */
export function formatNumber(value: number, locale: Locale): string {
  return String(value).includes('e') ? String(value) : numberFormat(locale, 20).format(value);
}

export function formatBytes(bytes: number, locale: Locale): string {
  if (!Number.isFinite(bytes) || bytes < 0) return t(locale, 'format.unknown');
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = bytes;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  const digits = unitIndex === 0 ? 0 : 1;
  return `${numberFormat(locale, digits).format(value)} ${units[unitIndex]}`;
}

export function formatTokensPerSecond(value: number | null, locale: Locale): string {
  if (value === null) return t(locale, 'format.not_measured');
  return t(locale, 'status.throughput.value', { value: numberFormat(locale, 1).format(value) });
}

/** A figure split for a stat card: the number, and the unit its template puts after it. */
export function splitUnit(text: string): { value: string; unit?: string } {
  const match = /^([\d.,]+[KMBT만억조천]*)\s*(.+)$/u.exec(text);
  return match === null ? { value: text } : { value: match[1], unit: match[2] };
}

const exactFormats = new Map<Locale, Intl.DateTimeFormat>();
/** The exact form of a timestamp: the full date and time in the appearance locale. */
export function formatExactTime(value: Date, locale: Locale): string {
  if (!Number.isFinite(value.getTime())) return t(locale, 'format.unknown');
  return cached(exactFormats, locale, () => new Intl.DateTimeFormat(localeTag(locale), { dateStyle: 'medium', timeStyle: 'medium' })).format(value);
}

const RELATIVE_STEPS: ReadonlyArray<readonly [Intl.RelativeTimeFormatUnit, number]> = [['year', 31_536_000], ['month', 2_592_000], ['day', 86_400], ['hour', 3_600], ['minute', 60]];
const relativeFormats = new Map<Locale, Intl.RelativeTimeFormat>();
/** The list form of a timestamp: "just now" inside a minute, then the largest whole unit ("5 minutes ago"). */
export function formatRelativeTime(value: Date, now: number, locale: Locale): string {
  const seconds = (value.getTime() - now) / 1000;
  if (!Number.isFinite(seconds)) return t(locale, 'format.unknown');
  if (Math.abs(seconds) < 60) return t(locale, 'time.now');
  const format = cached(relativeFormats, locale, () => new Intl.RelativeTimeFormat(localeTag(locale), { numeric: 'always' }));
  for (const [unit, size] of RELATIVE_STEPS) if (Math.abs(seconds) >= size) return format.format(Math.trunc(seconds / size), unit);
  return t(locale, 'time.now');
}
