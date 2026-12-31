// @vitest-environment node
// The production bundle carries only part of the API contract (vite.config.ts); the unit tests and the
// development server read the whole file, so this compares the two.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { contractSchemas } from '../../vite.config';

type Json = Record<string, unknown>;
const path = resolve(import.meta.dirname, '../../../docs/webui/api.yaml');
const load = contractSchemas.load as unknown as (id: string) => string | null;
const bundled = (): Json => {
  const module = load(`${path}?raw`);
  if (module === null) throw new Error('The plugin does not answer for the contract.');
  return JSON.parse(JSON.parse(module.slice('export default '.length, -1)) as string) as Json;
};

/** The value without the annotations that no validator reads: a `description` that is a text. */
function withoutProse(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(withoutProse);
  if (typeof value !== 'object' || value === null) return value;
  return Object.fromEntries(Object.entries(value).filter(([key, item]) => key !== 'description' || typeof item !== 'string').map(([key, item]) => [key, withoutProse(item)]));
}

describe('the contract in the production bundle', () => {
  it('holds every schema whole except for its descriptions', () => {
    const full = JSON.parse(readFileSync(path, 'utf8')) as { components: { schemas: Json } };
    expect(Object.keys(full.components.schemas).length).toBeGreaterThan(20);
    expect(bundled()).toEqual({ components: { schemas: withoutProse(full.components.schemas) } });
  });

  it('refers to nothing it left out', () => {
    const contract = bundled() as { components: { schemas: Json } };
    const refs = [...JSON.stringify(contract).matchAll(/"\$ref":"([^"]*)"/g)].map((match) => match[1]);
    expect(refs.length).toBeGreaterThan(0);
    for (const ref of new Set(refs)) {
      expect(ref).toMatch(/^#\/components\/schemas\/[^/]+$/);
      expect(Object.keys(contract.components.schemas)).toContain(ref.slice('#/components/schemas/'.length));
    }
  });

  it('leaves every other module alone', () => {
    expect(load(resolve(import.meta.dirname, 'types.ts'))).toBeNull();
  });
});
