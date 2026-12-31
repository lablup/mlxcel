import { expect, test, type Page } from '@playwright/test';
import catalog from '../../tests/fixtures/webui/examples/catalog.page.json' with { type: 'json' };
import bootstrap from '../../tests/fixtures/webui/examples/bootstrap.model-free.json' with { type: 'json' };
import runtime from '../../tests/fixtures/webui/examples/runtime.snapshot.json' with { type: 'json' };
import { bootProduct, installMockApi, loginWithMockApi, productVariants, readyCatalog, revealHeaderActions, type CatalogPage } from './browser-fixtures';
import { expectAxeClean, expectSafeLayout } from './browser-assertions';
import { fixtureString, type FixtureLocale } from './strings-fixture';

// Denoising previews in Chat (docs/webui/chat.md#denoising-previews) against a scripted stream.
// route.fulfill sends a body at once, so the page's fetch is replaced for the completion route
// alone and the test pushes each server frame itself.
declare global {
  interface Window { denoising: { bodies: unknown[]; push: (frame: unknown) => void; end: () => void } }
}
async function scriptStream(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const real = window.fetch.bind(window);
    const encoder = new TextEncoder();
    let stream: ReadableStreamDefaultController<Uint8Array> | null = null;
    window.denoising = {
      bodies: [],
      push: (frame) => stream?.enqueue(encoder.encode(`data: ${JSON.stringify(frame)}\n\n`)),
      end: () => { stream?.enqueue(encoder.encode('data: [DONE]\n\n')); stream?.close(); },
    };
    window.fetch = (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes('/v1/chat/completions')) return real(input, init);
      window.denoising.bodies.push(JSON.parse(typeof init?.body === 'string' ? init.body : 'null'));
      const body = new ReadableStream<Uint8Array>({ start: (controller) => { stream = controller; } });
      return Promise.resolve(new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } }));
    };
  });
}
const snapshot = async (page: Page, content: string, reasoning = '', finish: string | null = null): Promise<void> => {
  await page.evaluate((frame) => window.denoising.push(frame), { choices: [{ index: 0, delta: { content, reasoning_content: reasoning, reasoning }, finish_reason: finish }] });
};
async function openChat(page: Page, width: number, locale: FixtureLocale): Promise<void> {
  await scriptStream(page);
  await installMockApi(page, 'happy', { catalog: (fixture: CatalogPage) => {
    readyCatalog(fixture).items[0].capabilities.push({ task: 'denoising_preview', phase: 'provider_ready', available: true, reason: null });
    return fixture;
  } });
  await page.route('**/ui-api/v1/runtime?**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...runtime, server_instance_id: bootstrap.server.server_instance_id, model_id: catalog.items[0].identity.id }) });
  });
  const variant = productVariants[width === 390 ? 2 : 0];
  await bootProduct(page, { ...variant, name: 'denoising', width, height: 900, appearance: { ...variant.appearance, locale } });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'chat'; });
  const text = (key: string): string => fixtureString(locale, key);
  await page.getByRole('combobox', { name: text('chat.model.label') }).click();
  await page.getByRole('option', { name: `alpha ${text('chat.model.group.ready')}`, exact: true }).click();
}
async function send(page: Page, locale: FixtureLocale, prompt: string): Promise<void> {
  await page.getByRole('textbox', { name: fixtureString(locale, 'chat.composer.label'), exact: true }).fill(prompt);
  await page.getByRole('button', { name: fixtureString(locale, 'common.send'), exact: true }).click();
}

for (const [width, locale] of [[1440, 'en'], [390, 'ko']] as const) {
  test(`denoising snapshots replace each other at ${width}`, async ({ page }, testInfo) => {
    const text = (key: string): string => fixtureString(locale, key);
    await openChat(page, width, locale);
    // The control sits in Conversation parameters, on by default.
    await revealHeaderActions(page);
    await page.getByRole('button', { name: text('chat.settings.title'), exact: true }).click();
    const control = page.getByRole('switch', { name: text('chat.denoising.show'), exact: true });
    await expect(control).toBeChecked();
    await expect(page.getByText(text('chat.denoising.hint'), { exact: true })).toBeVisible();
    await control.scrollIntoViewIfNeeded();
    await expectAxeClean(page); await expectSafeLayout(page);
    await testInfo.attach(`denoising-control-${width}.png`, { body: await page.screenshot(), contentType: 'image/png' });
    await page.keyboard.press('Escape');

    // Every status message the page announces, in order.
    await page.evaluate(() => {
      const heard: string[] = []; Object.assign(window, { heard });
      const status = document.querySelector('.chat-announcement');
      if (status) new MutationObserver(() => heard.push(status.textContent ?? '')).observe(status, { childList: true, characterData: true, subtree: true });
    });
    await send(page, locale, 'Name a planet');
    const shown = page.locator('.chat-denoising');
    const marks = shown.locator('mark');
    await snapshot(page, '', 'The user wants a planet');
    await expect(page.locator('.chat-reasoning:has(> button[aria-expanded="true"]) mark')).toHaveText('The user wants a planet');
    for (const [draft, changed] of [
      ['**Mars the a planet', ['**Mars the a planet']],
      ['**Mars** is a red planet with moons', ['**', 'is', 'red', 'with moons']],
      ['**Mars** is a small planet with two moons', ['small', 'two']],
      // Shrinks.
      ['**Mars** is a small', []],
      ['**Mars** is a small, red planet.', [', red planet.']],
    ] as const) {
      await snapshot(page, draft);
      await expect(shown).toHaveText(draft);
      expect(await marks.allTextContents()).toEqual(changed);
      await expect(page.locator('.chat-reasoning, .chat-markdown')).toHaveCount(0);
    }
    await expect(page.locator('.chat-status')).toContainText(text('chat.transcript.status.denoising'));
    // The notice stands in the middle of the room between the composer and the status bar.
    const room = await page.evaluate(() => {
      const notice = document.querySelector('.chat-announcement'); const range = document.createRange(); if (notice) range.selectNodeContents(notice);
      const line = range.getBoundingClientRect();
      return { above: line.top - (document.querySelector('.chat-composer-box')?.getBoundingClientRect().bottom ?? 0), below: (document.querySelector('[data-testid="status-bar"]')?.getBoundingClientRect().top ?? 0) - line.bottom };
    });
    expect(room.above).toBeGreaterThanOrEqual(6); expect(Math.abs(room.above - room.below)).toBeLessThanOrEqual(2);
    // The change is underlined as well as tinted.
    expect(await marks.first().evaluate((node) => { const style = getComputedStyle(node); return [style.textDecorationLine, style.backgroundColor !== 'rgba(0, 0, 0, 0)']; })).toEqual(['underline', true]);
    await expectAxeClean(page); await expectSafeLayout(page);
    await testInfo.attach(`denoising-intermediate-${width}.png`, { body: await page.screenshot(), contentType: 'image/png' });

    await snapshot(page, '**Mars** is a small, red planet.', '', 'stop');
    await page.evaluate(() => { window.denoising.push({ choices: [], usage: { prompt_tokens: 3, completion_tokens: 9, total_tokens: 12 } }); window.denoising.end(); });
    await expect(page.locator('.chat-status')).toHaveText(text('chat.transcript.status.complete'));
    await expect(page.locator('.chat-markdown strong')).toHaveText('Mars');
    await expect(shown).toHaveCount(0);
    expect(await page.evaluate(() => (window as unknown as { heard: string[] }).heard)).toEqual([text('chat.announce.denoising'), text('chat.announce.complete')]);
    await expectAxeClean(page); await expectSafeLayout(page);

    // Stop keeps the draft on screen, labelled, and out of the next request.
    await send(page, locale, 'Another');
    await snapshot(page, 'Venus maybe');
    await expect(shown).toHaveText('Venus maybe');
    await page.getByRole('button', { name: text('chat.stop'), exact: true }).click();
    await expect(page.getByTestId('chat-not-final')).toHaveText(text('chat.denoising.not_final'));
    await expect(shown).toHaveText('Venus maybe'); await expect(marks).toHaveCount(0);
    // The note and a longer status line both appear after the last snapshot was followed.
    await expect(page.getByTestId('chat-not-final')).toBeInViewport({ ratio: 1 });
    await expectAxeClean(page); await expectSafeLayout(page);
    await testInfo.attach(`denoising-stopped-${width}.png`, { body: await page.screenshot(), contentType: 'image/png' });
    await send(page, locale, 'And now');
    const bodies = await page.evaluate(() => window.denoising.bodies) as Array<{ diffusing?: boolean; messages: Array<{ role: string; content: string }> }>;
    expect(bodies.map((body) => body.diffusing)).toEqual([true, true, true]);
    expect(bodies[2].messages.map((message) => message.content)).toEqual(['Name a planet', '**Mars** is a small, red planet.', 'Another', 'And now']);
  });
}

test('denoising under reduced motion redraws slowly and without animation', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await openChat(page, 1440, 'en');
  await send(page, 'en', 'Count');
  // Twenty snapshots over a second, as a fast model sends them, and every text the page drew.
  const drawn = await page.evaluate(async () => {
    const seen = new Set<string>();
    const watch = new MutationObserver(() => { const text = document.querySelector('.chat-denoising')?.textContent; if (text) seen.add(text); });
    watch.observe(document.body, { childList: true, characterData: true, subtree: true });
    for (let step = 1; step <= 20; step++) {
      window.denoising.push({ choices: [{ index: 0, delta: { content: `Step ${step}`, reasoning_content: '' }, finish_reason: null }] });
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    watch.disconnect();
    return seen.size;
  });
  expect(drawn).toBeGreaterThan(0); expect(drawn).toBeLessThanOrEqual(3);
  await expect(page.locator('.chat-denoising')).toHaveText('Step 20');
  expect(await page.locator('.chat-denoising mark').first().evaluate((node) => getComputedStyle(node).animationName)).toBe('none');
  await expectAxeClean(page);
  // The answer does not wait for the slower redraw.
  await snapshot(page, 'Done.', '', 'stop'); await page.evaluate(() => window.denoising.end());
  await expect(page.locator('.chat-markdown')).toHaveText('Done.', { timeout: 400 });
});

// Hebrew mixes writing directions, which costs a browser the most to lay out.
for (const [script, words] of [['Latin', 'of settled words '], ['Hebrew', 'שלום עולם JSON 12 ']] as const) {
  test(`a long ${script} answer is denoised without visible lag`, async ({ page }, testInfo) => {
    await openChat(page, 1440, 'en');
    await send(page, 'en', 'Write a lot');
    // About 15,000 tokens already settled, then a block of 60 words refined 60 times, each snapshot
    // the whole text. Frame gaps are what a reader sees as lag.
    const result = await page.evaluate(async (phrase) => {
      const settled = Array.from({ length: 600 }, (_, line) => `Line ${line} ${phrase.repeat(5)}`).join('\n');
      const snapshot = (step: number): string => `${settled}\n${Array.from({ length: 60 }, (_, word) => (word <= step ? `word${word}` : `draft${(word * 7 + step) % 97}`)).join(' ')}`;
      const push = (content: string): void => window.denoising.push({ choices: [{ index: 0, delta: { content, reasoning_content: '' }, finish_reason: null }] });
      // The first snapshot marks the whole text and the second clears the marks, so each is laid
      // out whole; the lag to watch for is in the ones after them.
      for (const step of [0, 1]) {
        push(snapshot(step));
        while (document.querySelector('.chat-denoising')?.textContent !== snapshot(step)) await new Promise((resolve) => setTimeout(resolve, 20));
        await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 100)));
      }
      const gaps: number[] = []; let last = performance.now(); let running = true;
      const tick = (now: number): void => { gaps.push(now - last); last = now; if (running) requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
      for (let step = 2; step < 60; step++) { push(snapshot(step)); await new Promise((resolve) => setTimeout(resolve, 25)); }
      await new Promise((resolve) => setTimeout(resolve, 200));
      running = false;
      const sorted = gaps.toSorted((a, b) => a - b);
      const text = snapshot(59);
      const lagging = gaps.filter((gap) => gap > 100).reduce((sum, gap) => sum + gap, 0) / gaps.reduce((sum, gap) => sum + gap, 0);
      return { characters: text.length, complete: document.querySelector('.chat-denoising')?.textContent === text, frames: gaps.length, median: sorted[Math.floor(sorted.length / 2)], p95: sorted[Math.floor(sorted.length * 0.95)], longest: sorted.at(-1), lagging };
    }, words);
    await testInfo.attach(`denoising-frame-gaps-${script}.json`, { body: JSON.stringify(result), contentType: 'application/json' });
    console.log(`denoising frame gaps, ${script}: ${JSON.stringify(result)}`);
    expect(result.complete).toBe(true);
    expect(result.characters).toBeLessThan(65_536);
    // Wide of the measured values (docs/webui/chat.md): a shared CI runner is several times slower.
    expect(result.median).toBeLessThan(100);
    expect(result.lagging).toBeLessThan(0.5);
  });
}
