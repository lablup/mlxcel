import { expect, test, type Locator, type Page } from '@playwright/test';
import catalog from '../../tests/fixtures/webui/examples/catalog.page.json' with { type: 'json' };
import bootstrap from '../../tests/fixtures/webui/examples/bootstrap.model-free.json' with { type: 'json' };
import runtime from '../../tests/fixtures/webui/examples/runtime.snapshot.json' with { type: 'json' };
import { bootProduct, browserStorageDump, installMockApi, loginWithMockApi, productVariants, readyCatalog, revealHeaderActions, type CatalogPage } from './browser-fixtures';
import { expectAxeClean, expectSafeLayout } from './browser-assertions';
import { fixtureString, localizedPair, type FixtureLocale } from './strings-fixture';

const sse = (frames: unknown[]): string => frames.map((frame) => `data: ${JSON.stringify(frame)}\n\n`).join('') + 'data: [DONE]\n\n';
const shortReply = (text: string): string => sse([{ choices: [{ index: 0, delta: { content: text }, finish_reason: 'stop' }] }, { choices: [], usage: { prompt_tokens: 5, completion_tokens: 12, total_tokens: 17 } }]);

async function openChat(page: Page, width: number, height = 900, locale: FixtureLocale = 'en'): Promise<void> {
  await bootProduct(page, { ...productVariants[0], name: 'chat', width, height, appearance: { ...productVariants[0].appearance, locale } });
  await loginWithMockApi(page);
  await page.evaluate(() => { window.location.hash = 'chat'; });
  await expect(page.getByTestId('chat-title')).toBeVisible();
}
// Axe samples colors, so let a drawer finish its fade before checking it (reduced motion skips the fade).
async function settled(locator: Locator): Promise<void> {
  await locator.evaluate(async (element) => { await Promise.all((element.closest('dialog') ?? element).getAnimations({ subtree: true }).map((animation) => animation.finished)); });
}
// Selecting a model observes its runtime; answer for whichever model was asked about.
async function runtimeRoute(page: Page): Promise<void> {
  await page.route('**/ui-api/v1/runtime?**', async (route) => {
    const modelId = new URL(route.request().url()).searchParams.get('model_id') ?? catalog.items[0].identity.id;
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...runtime, server_instance_id: bootstrap.server.server_instance_id, model_id: modelId }) });
  });
}

for (const width of [1440, 390]) {
  test(`chat safe transcript, IME and privacy at ${width}`, async ({ page }, testInfo) => {
    await installMockApi(page, 'happy');
    await page.route('**/ui-api/v1/catalog*', async (route) => {
      const fixture = structuredClone(catalog);
      const entry = fixture.items[0];
      entry.lifecycle.state = 'ready'; entry.lifecycle.worker_exit_observed = false;
      entry.capabilities = [{task:'chat',phase:'provider_ready',available:true,reason:null}];
      fixture.server_instance_id = bootstrap.server.server_instance_id;
      await route.fulfill({status:200,contentType:'application/json',body:JSON.stringify(fixture)});
    });
    await runtimeRoute(page);
    const requests: unknown[] = [];
    let remoteRequests = 0;
    page.on('request', (request) => { if (request.url().startsWith('https://untrusted.invalid')) remoteRequests++; });
    await page.route('**/v1/chat/completions?autoload=false', async (route) => {
      const body: unknown = route.request().postDataJSON(); requests.push(body);
      const content = '<script>window.chatXss=true</script>\n\n![blocked](https://untrusted.invalid/track.png)\n\n[bad](javascript:alert(1))\n\n```js\nconst value = 42;\n```\n\n- one\n- two\n\n1. first\n\n| a | b |\n|---|---|\n| <i>x</i> | 2 |\n\n> quoted\n\n---\n\n3. third\n\n**Tasks**\n\n- [x] done\n- [ ] open\n\n' + 'token '.repeat(10000);
      const frames = [
        {choices:[{index:0,delta:{reasoning_content:'Reasoning is separate.'},finish_reason:null}]},
        {choices:[{index:0,delta:{content},finish_reason:null}]},
        {choices:[{index:0,delta:{},finish_reason:'length'}]},
        {choices:[],usage:{prompt_tokens:5,completion_tokens:10000,total_tokens:10005}},
      ];
      await route.fulfill({status:200,contentType:'text/event-stream',body:sse(frames)});
    });
    const variant={...productVariants[width===390 ? 2 : 0],width};
    // The 390 variant boots in Korean, so every accessible name comes from the string fixture.
    const locale = variant.appearance.locale as FixtureLocale;
    const text = (key: string, values?: Record<string, string>): string => fixtureString(locale, key, values);
    await bootProduct(page, variant); await loginWithMockApi(page);
    await page.evaluate(()=>{window.location.hash='chat';});
    const picker = page.getByRole('combobox', {name:text('chat.model.label')});
    await picker.click(); await page.getByRole('option',{name:`alpha ${text('chat.model.group.ready')}`,exact:true}).click();
    const composer=page.getByRole('textbox',{name:text('chat.composer.label'),exact:true});
    await composer.fill('안녕하세요');
    await composer.dispatchEvent('compositionstart');
    await composer.dispatchEvent('keydown',{key:'Enter',isComposing:true});
    expect(requests).toHaveLength(0);
    await composer.dispatchEvent('compositionend');
    await composer.press('Shift+Enter'); expect(requests).toHaveLength(0);
    const before=Date.now(); await page.getByRole('button',{name:text('common.send'),exact:true}).click();
    await expect(page.getByRole('status').filter({hasText:text('chat.announce.complete')})).toBeVisible();
    const elapsed=Date.now()-before;
    await testInfo.attach('10000-token-fixture-render.json',{body:JSON.stringify({elapsed_ms:elapsed,kind:'browser fixture end-to-end render, not inference performance'}),contentType:'application/json'});
    expect(requests).toHaveLength(1);expect(requests[0]).toMatchObject({model:'alpha',stream:true});
    expect(remoteRequests).toBe(0);expect(await page.evaluate(()=>Object.hasOwn(window,'chatXss'))).toBe(false);
    await expect(page.locator('.chat-turn img')).toHaveCount(0);
    // ui-common's Markdown draws the blocks; code stays the product's block, highlighted once complete.
    await expect(page.locator('.chat-markdown ul > li')).toHaveCount(4);
    await expect(page.locator('.chat-markdown').getByRole('checkbox',{name:'done',exact:true})).toBeChecked();
    await expect(page.locator('.chat-markdown table td').first()).toHaveText('<i>x</i>');
    await expect(page.locator('.chat-markdown .chat-code-keyword')).toHaveText('const');
    await expect(page.locator('a[href^="javascript:"]')).toHaveCount(0);
    await expect(page.getByText('Reasoning is separate.',{exact:true})).toBeHidden();
    // Roles read without the text: the prompt hugs the inline end under "You", the answer
    // starts at the inline start under the model's name, and the finished state is a label.
    await expect(page.locator('.chat-message--user .chat-role')).toHaveText(text('chat.message.you'));
    await expect(page.locator('.chat-message--assistant .chat-model-name').first()).toHaveText('alpha');
    await expect(page.locator('.chat-status')).toHaveText(text('chat.transcript.status.complete'));
    const sides = await page.evaluate(() => {
      const box = (selector: string): DOMRect => document.querySelector(selector)?.getBoundingClientRect() ?? new DOMRect();
      const list = box('.chat-turn'); const user = box('.chat-message--user .chat-bubble'); const assistant = box('.chat-message--assistant .chat-bubble');
      return { userEnd: list.right - user.right, userStart: user.left - list.left, assistantStart: assistant.left - list.left };
    });
    expect(sides.userEnd).toBeLessThan(32); expect(sides.userStart).toBeGreaterThan(64); expect(sides.assistantStart).toBeLessThan(32);
    await expectAxeClean(page);await expectSafeLayout(page);
    expect(await browserStorageDump(page)).not.toContain('안녕하세요');
    // Conversation-scoped tools are icon-only header buttons: Parameters (system prompt and
    // next-turn overrides) and local history, each a sized dialog.
    const settings = page.getByRole('button',{name:text('chat.settings.title'),exact:true});
    await revealHeaderActions(page);
    await settings.click();
    const drawer = page.getByTestId('chat-settings-drawer');
    await expect(drawer).toBeVisible(); await settled(drawer);
    for (const key of ['chat.settings.summary', 'chat.params.summary']) await expect(drawer.getByRole('heading',{name:text(key),exact:true})).toBeVisible();
    await expect(drawer.getByLabel(text('chat.settings.system_prompt'),{exact:true})).toBeVisible();
    await expect(drawer.getByLabel(text('chat.params.field',{name:'max_tokens'}),{exact:true})).toBeVisible();
    if (locale === 'ko') for (const key of ['chat.settings.system_prompt', 'chat.params.summary']) {
      const { shown, hidden } = localizedPair(locale, key);
      await expect(page.getByText(shown, {exact:true}).first()).toBeVisible();
      await expect(page.getByText(hidden, {exact:true})).toHaveCount(0);
    }
    await expectAxeClean(page);await expectSafeLayout(page);
    await page.keyboard.press('Escape');
    await expect(drawer).toBeHidden(); await expect(settings).toBeFocused();
    const privacyTool = page.getByRole('button',{name:text('chat.privacy.summary'),exact:true});
    await revealHeaderActions(page);
    await privacyTool.click();
    const privacy = page.getByTestId('chat-privacy-dialog');
    await expect(privacy).toBeVisible(); await settled(privacy);
    await expect(privacy.getByRole('heading',{name:text('chat.privacy.summary'),exact:true})).toBeVisible();
    await expect(privacy.getByRole('switch',{name:text('chat.privacy.save'),exact:true})).toBeVisible();
    await expectAxeClean(page);await expectSafeLayout(page);
    await page.keyboard.press('Escape');
    await expect(privacy).toBeHidden(); await expect(privacyTool).toBeFocused();
    // No disclosure is left in the conversation column; only a message's own reasoning.
    await expect(page.locator('.chat-screen .ds-disclosure:not(.chat-reasoning)')).toHaveCount(0);
    // Edit asks through the design-system dialog; Escape keeps the turn and returns focus.
    const edit = page.getByRole('button',{name:text('chat.transcript.edit'),exact:true});
    if (locale === 'ko') await expect(page.getByRole('button',{name:localizedPair(locale,'chat.transcript.edit').hidden,exact:true})).toHaveCount(0);
    await edit.click();
    const editDialog = page.getByTestId('chat-edit-dialog');
    await expect(editDialog).toBeVisible(); await expect(editDialog).toContainText(text('chat.transcript.edit.confirm.body'));
    await page.keyboard.press('Escape');
    await expect(editDialog).toBeHidden(); await expect(edit).toBeFocused(); await expect(page.locator('.chat-turn')).toHaveCount(1);
    // The response's overflow menu holds its details; the menu is a popover anchored to its trigger.
    await page.getByRole('button',{name:text('chat.message.more_response'),exact:true}).click();
    await page.getByRole('menuitem',{name:text('chat.transcript.details_show'),exact:true}).click();
    await expect(page.getByRole('region',{name:text('chat.transcript.details'),exact:true})).toBeVisible();
    await expectAxeClean(page);await expectSafeLayout(page);
    await testInfo.attach(`chat-${width}.png`,{body:await page.screenshot({fullPage:true}),contentType:'image/png'});
    // The conversations are in the sidebar, or below 1024 px in the navigation sheet, which a choice closes.
    const nav = width === 390 ? page.getByTestId('mobile-nav-sheet') : page.locator('.desktop-sidebar');
    const openNav = async (): Promise<void> => {
      if (width !== 390) return;
      await page.getByTestId('toolbar-menu').click();
      await expect(nav).toBeVisible(); await settled(nav);
    };
    await openNav();
    await nav.getByRole('link',{name:text('chat.new_conversation'),exact:true}).click();
    if (width === 390) await expect(nav).toBeHidden();
    await expect(composer).toBeVisible();
    await expect(composer).toBeEnabled();
    await expect(page.locator('.chat-turn')).toHaveCount(0);
    await expect(page.getByTestId('chat-greeting')).toBeVisible();
    await openNav();
    if (width === 390) {
      await expectAxeClean(page); await expectSafeLayout(page);
      await testInfo.attach('chat-390-list.png',{body:await page.screenshot(),contentType:'image/png'});
    }
    // An empty conversation is not stored, so the list holds the one that was sent.
    const rows = nav.getByRole('list',{name:text('chat.list.label'),exact:true}).locator('.chat-row > button');
    await expect(rows).toHaveCount(1);
    await rows.first().click();
    await expect(composer).toBeVisible();
    await expect(page.locator('.chat-turn')).toHaveCount(1);
    await openNav();
    await expect(nav.locator('.chat-row > button[aria-current="page"]')).toContainText('안녕하세요');
    // At 1440 the pointer still rests on the row it just selected: a hovered current row keeps
    // its text readable (the hover tint must not stack on the current-row tint).
    await expectAxeClean(page);
  });
}

// Each of these once took the layout seconds, or ended the tab: a table of thousands of columns, lists 99 deep, thousands of inline elements.
test('a malformed answer leaves the page responsive', async ({ page }) => {
  const answers = [`${'a|'.repeat(27_000)}\n${'-|'.repeat(1000)}\n${'|\n'.repeat(4000)}`, `a|b\n-|-\n${'|'.repeat(60_000)}`, `${'- '.repeat(99)}x\n`.repeat(300), '*a* '.repeat(15_000)];
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  let reply = 0;
  await page.route('**/v1/chat/completions?autoload=false', (route) => route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply(answers[reply++]) }));
  await openChat(page, 1440);
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'alpha Ready to chat', exact: true }).click();
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  for (let turn = 1; turn <= answers.length; turn++) {
    await composer.fill(`Prompt ${turn}`);
    await composer.press('Enter');
    await expect(page.locator('.chat-status')).toHaveCount(turn);
    await expect(composer).toBeEnabled();
  }
  await expect(page.locator('.chat-markdown-note')).toHaveCount(3);
  // The time one more layout of all four takes, far from what any of them cost.
  const layout = await page.evaluate(() => { const start = performance.now(); const list = document.querySelector<HTMLElement>('.chat-messages'); if (list) { list.style.width = '700px'; void list.offsetHeight; list.style.width = ''; } return performance.now() - start; });
  expect(layout).toBeLessThan(1500);
});

test('a history file dropped on the import field is read, and never replaces the page', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await openChat(page, 1440);
  await page.getByRole('button', { name: fixtureString('en', 'chat.privacy.summary'), exact: true }).click();
  const field = page.getByTestId('chat-privacy-dialog').locator('.ds-file');
  const drop = (name: string, type: string): Promise<boolean> => field.evaluate((element, file) => {
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(new File(['{'], file.name, { type: file.type }));
    const target = element.querySelector('button') ?? element;
    target.dispatchEvent(new DragEvent('dragover', { dataTransfer, bubbles: true, cancelable: true }));
    return !target.dispatchEvent(new DragEvent('drop', { dataTransfer, bubbles: true, cancelable: true }));
  }, { name, type });
  // A refused type is said by the field, an unreadable file by the dialog; both drops are taken from the browser.
  expect(await drop('page.html', 'text/html')).toBe(true);
  await expect(field).toContainText('page.html');
  expect(await drop('history.json', 'application/json')).toBe(true);
  await expect(page.getByText(fixtureString('en', 'chat.privacy.import_rejected'), { exact: true })).toBeVisible();
});

test('chat picker lists the Ready chat model first and loads only after a confirmation', async ({ page }) => {
  // alpha is Ready. The unloaded model is a second entry (the fixture's running operation
  // names alpha as its eviction target, so alpha itself could not load), and its name sorts
  // first, so its position after alpha comes from the Ready-first grouping alone.
  const unloadedId = `mdl_${'u'.repeat(43)}`;
  const revision = catalog.items[0].identity.revision;
  await installMockApi(page, 'happy', { catalog: (fixture: CatalogPage) => {
    const [ready] = readyCatalog(fixture).items;
    const unloaded = { ...structuredClone(catalog.items[0]), identity: { ...catalog.items[0].identity, id: unloadedId, display_name: 'able-unloaded', inference_id: 'able-unloaded' } };
    fixture.items = [unloaded, ready];
    fixture.pagination = { ...fixture.pagination, total_known: 2 };
    return fixture;
  } });
  const posts: Array<{ url: string; body: unknown }> = [];
  page.on('request', (request) => { if (request.method() !== 'GET') posts.push({ url: new URL(request.url()).pathname, body: request.postDataJSON() as unknown }); });
  await runtimeRoute(page);
  await page.route('**/ui-api/v1/model-actions', async (route) => {
    await route.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ operation_id: 'op_model_load_000001', state: 'queued', idempotent_replay: false }) });
  });
  await bootProduct(page, { ...productVariants[0], name: 'chat-load', width: 1440, height: 900 });
  await page.getByLabel(/Session key/i).fill('good-key');
  await page.getByRole('button', { name: /Connect/i }).click();
  await expect(page.getByTestId('toolbar-logout')).toBeVisible();
  await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('1 running');
  await page.evaluate(() => { window.location.hash = 'chat'; });
  await expect(page.getByTestId('chat-title')).toBeVisible();
  posts.length = 0;
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  const options = page.getByRole('option');
  // The only ready model is already chosen, so no placeholder leads; the first model is the Ready one.
  await expect(page.getByRole('option', { name: 'Select a model' })).toHaveCount(0);
  // An option is named by its label, then its state description.
  await expect(options.nth(0)).toHaveAccessibleName('alpha Ready to chat');
  await expect(options.nth(1)).toHaveAccessibleName('able-unloaded Not running');
  await options.nth(1).click();
  await expect(page.getByTestId('chat-load')).toBeVisible();
  await expect(page.getByTestId('chat-model-status')).toHaveText('Not running. Run it to chat; selecting a model never runs it.');
  expect(posts).toEqual([]);
  await expect(page.getByRole('button', { name: 'Send', exact: true })).toBeDisabled();
  await page.getByTestId('chat-load').click();
  const dialog = page.getByTestId('chat-load-dialog');
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText('Run able-unloaded?');
  expect(posts).toEqual([]);
  await expectAxeClean(page);
  await page.getByTestId('chat-load-dialog-confirm').click();
  await expect.poll(() => posts.length).toBe(1);
  await expect(page.getByTestId('models-confirm')).toHaveCount(0);
  expect(posts[0].url).toBe('/ui-api/v1/model-actions');
  const body = posts[0].body as Record<string, unknown>;
  expect(Object.keys(body).sort()).toEqual(['action', 'expected_revision', 'idempotency_key', 'model_id']);
  expect(body).toMatchObject({ action: 'load', model_id: unloadedId, expected_revision: revision });
  await page.waitForTimeout(300);
  expect(posts).toHaveLength(1);
});

test('chat streaming status counts elapsed seconds until the answer arrives', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  let release: () => void = () => undefined;
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route('**/v1/chat/completions?autoload=false', async (route) => { await held; await route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply('Held reply.') }); });
  await openChat(page, 1440);
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'alpha Ready to chat', exact: true }).click();
  await page.getByRole('textbox', { name: 'Message', exact: true }).fill('Hold this one open.');
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  const status = page.locator('.chat-status[data-status="streaming"]');
  try {
    await expect(status).toHaveText(/^Generating · [0-9]+ s$/);
    await expect(status).toHaveText(/^Generating · [2-9] s$/, { timeout: 6000 });
    await expect(page.getByRole('button', { name: 'Stop', exact: true })).toBeEnabled();
    // The Parameters dialog's leading controls are disabled while the answer streams; Tab
    // must still cycle inside the modal dialog rather than reach the page behind it.
    await page.getByRole('button', { name: 'Conversation parameters', exact: true }).click();
    const drawer = page.getByTestId('chat-settings-drawer');
    const close = drawer.getByRole('button', { name: 'Close', exact: true });
    const lastUsable = drawer.getByRole('button', { name: 'Clear next-turn overrides', exact: true });
    await expect(close).toBeFocused();
    await lastUsable.focus();
    await page.keyboard.press('Tab');
    await expect(close).toBeFocused();
    await page.keyboard.press('Shift+Tab');
    await expect(lastUsable).toBeFocused();
    await page.keyboard.press('Escape');
    await expect(drawer).toBeHidden();
  } finally { release(); }
  await expect(page.locator('.chat-status')).toHaveText('Done');
  await expect(page.locator('.chat-markdown')).toHaveText('Held reply.');
});

test('regenerate re-runs an assistant turn through the same request with the same history, and a draft is never dropped silently', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  const bodies: Array<{ messages: Array<{ role: string; content: unknown }>; max_tokens?: number }> = [];
  let reply = 0;
  await page.route('**/v1/chat/completions?autoload=false', async (route) => {
    bodies.push(route.request().postDataJSON() as (typeof bodies)[number]);
    reply++;
    await route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply(`Reply ${reply}.`) });
  });
  await openChat(page, 1440);
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'alpha Ready to chat', exact: true }).click();
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  // No vision capability: the composer has no + menu at all.
  await expect(page.getByRole('button', { name: 'Add to message', exact: true })).toHaveCount(0);
  await composer.fill('First prompt.'); await composer.press('Enter');
  await expect(page.locator('.chat-markdown').last()).toHaveText('Reply 1.');
  // A parameter set in the Parameters dialog marks the tool and reaches the next turn only.
  await page.getByRole('button', { name: 'Conversation parameters', exact: true }).click();
  await page.getByLabel('Next turn max_tokens', { exact: true }).fill('33');
  await page.keyboard.press('Escape');
  const tool = page.getByRole('button', { name: 'Conversation parameters', exact: true });
  await expect(tool).toHaveAccessibleDescription('Overrides: max_tokens');
  await expect(page.locator('.chat-scope-tool[data-changed]')).toHaveCount(1);
  await composer.fill('Second prompt.'); await composer.press('Enter');
  await expect(page.locator('.chat-markdown').last()).toHaveText('Reply 2.');
  expect(bodies[1].max_tokens).toBe(33);
  await expect(page.locator('.chat-scope-tool[data-changed]')).toHaveCount(0);
  // Regenerate the last answer: same history, replaced in place, nothing asked.
  await page.getByRole('button', { name: 'Regenerate response', exact: true }).nth(1).click();
  await expect(page.locator('.chat-markdown').last()).toHaveText('Reply 3.');
  expect(bodies[2].messages).toEqual(bodies[1].messages);
  expect(bodies[2].max_tokens).toBeUndefined();
  await expect(page.locator('article.chat-turn')).toHaveCount(2);
  // An earlier answer discards the turns after it, so it asks first.
  await page.getByRole('button', { name: 'Regenerate response', exact: true }).first().click();
  const regenerate = page.getByTestId('chat-regenerate-dialog');
  await expect(regenerate).toBeVisible();
  await expectAxeClean(page);
  await regenerate.getByRole('button', { name: 'Discard and regenerate', exact: true }).click();
  await expect(page.locator('article.chat-turn')).toHaveCount(1);
  await expect(page.locator('.chat-markdown').last()).toHaveText('Reply 4.');
  expect(bodies[3].messages).toEqual(bodies[0].messages);
  // Reuse prompt from the prompt's overflow menu; with a draft present it asks before replacing it.
  await composer.fill('Unsent draft.');
  await page.getByRole('button', { name: 'More prompt actions', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Reuse prompt', exact: true }).click();
  const discard = page.getByTestId('chat-discard-draft-dialog');
  await expect(discard).toBeVisible();
  await discard.getByRole('button', { name: 'Cancel', exact: true }).click();
  await expect(composer).toHaveValue('Unsent draft.');
  await page.getByRole('link', { name: 'New conversation', exact: true }).click();
  await expect(discard).toBeVisible();
  await discard.getByRole('button', { name: 'Discard draft', exact: true }).click();
  await expect(composer).toHaveValue('');
  await expect(page.locator('article.chat-turn')).toHaveCount(0);
  expect(bodies).toHaveLength(4);
  await expectSafeLayout(page);
});

test('a 30-turn conversation at 1440x900 keeps the composer pinned and only the messages scroll', async ({ page }, testInfo) => {
  test.setTimeout(120_000);
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  await page.route('**/v1/chat/completions?autoload=false', async (route) => { await route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply('A short fixture reply that spans a couple of sentences, so each assistant message has a realistic height.') }); });
  await openChat(page, 1440, 900);
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'alpha Ready to chat', exact: true }).click();
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  for (let index = 1; index <= 30; index++) {
    await composer.fill(`Prompt number ${index}: tell me something short.`);
    await composer.press('Enter');
    await expect(composer).toBeEnabled();
    await expect(composer).toHaveValue('');
  }
  await expect(page.locator('article.chat-turn')).toHaveCount(30);
  const layout = await page.evaluate(() => {
    const field = document.querySelector('textarea[aria-label="Message"]')?.getBoundingClientRect();
    const scrollers = Array.from(document.querySelectorAll<HTMLElement>('*')).filter((node) => node.scrollHeight > node.clientHeight + 1 && ['auto', 'scroll'].includes(getComputedStyle(node).overflowY)).map((node) => node.className || node.tagName);
    return { scrollHeight: document.documentElement.scrollHeight, innerHeight: window.innerHeight, top: field?.top ?? -1, bottom: field?.bottom ?? Number.POSITIVE_INFINITY, scrollers };
  });
  expect(layout.scrollHeight).toBeLessThanOrEqual(layout.innerHeight);
  expect(layout.top).toBeGreaterThanOrEqual(0);
  expect(layout.bottom).toBeLessThanOrEqual(layout.innerHeight);
  expect(layout.scrollers).toEqual(['chat-messages']);
  await expectSafeLayout(page);
  // The composer grows from one to eight rows with its content, then scrolls internally.
  await expect(composer).toHaveAttribute('rows', '1');
  await composer.fill('one\ntwo\nthree');
  await expect(composer).toHaveAttribute('rows', '3');
  await composer.fill(Array.from({ length: 12 }, (_, index) => `line ${index}`).join('\n'));
  await expect(composer).toHaveAttribute('rows', '8');
  await composer.fill('');
  await expect(composer).toHaveAttribute('rows', '1');
  await testInfo.attach('chat-1440-30-turns.png', { body: await page.screenshot(), contentType: 'image/png' });
});

// Every model: only a reader at the end is kept there when the composer under the list grows.
test('a growing draft keeps the end of the conversation in view, but not a place opened above it', async ({ page }) => {
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  const line = (word: string): string => Array.from({ length: 60 }, (_, index) => `${word} ${index}`).join('\n');
  await page.route('**/v1/chat/completions?autoload=false', async (route) => {
    await route.fulfill({ status: 200, contentType: 'text/event-stream', body: sse([{ choices: [{ index: 0, delta: { reasoning_content: line('Thought') }, finish_reason: null }] }, { choices: [{ index: 0, delta: { content: line('- Answer') }, finish_reason: 'stop' }] }]) });
  });
  await openChat(page, 1440);
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'alpha Ready to chat', exact: true }).click();
  const composer = page.getByRole('textbox', { name: 'Message', exact: true });
  await composer.fill('Go');
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await expect(page.locator('.chat-status')).toHaveText('Done');
  const list = page.locator('.chat-messages');
  const place = (): Promise<{ top: number; left: number }> => list.evaluate((node) => ({ top: Math.round(node.scrollTop), left: Math.round(node.scrollHeight - node.scrollTop - node.clientHeight) }));
  await expect.poll(async () => (await place()).left).toBeLessThanOrEqual(1);
  const start = (await place()).top;
  const grown = Array.from({ length: 8 }, (_, index) => `line ${index}`).join('\n');
  await composer.fill(grown);
  await expect(composer).toHaveAttribute('rows', '8');
  await expect.poll(async () => { const now = await place(); return [now.left <= 1, now.top > start]; }).toEqual([true, true]);
  // The details open at the end of the list, below what is on screen.
  await composer.fill('');
  await expect.poll(async () => (await place()).left).toBeLessThanOrEqual(1);
  await page.locator('.chat-message--assistant').hover();
  await page.getByRole('button', { name: 'More response actions', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Show response details', exact: true }).click();
  await expect(page.locator('.chat-details')).toBeVisible();
  const opened = await place();
  expect(opened.left).toBeGreaterThan(80);
  await composer.fill(grown);
  await expect(composer).toHaveAttribute('rows', '8');
  await page.evaluate(() => new Promise((resolve) => { requestAnimationFrame(() => requestAnimationFrame(resolve)); }));
  expect((await place()).top).toBe(opened.top);
});

test('the capacity dialog opens its eviction select inside the modal dialog', async ({ page }) => {
  const unloadedId = `mdl_${'u'.repeat(43)}`;
  await installMockApi(page, 'happy', { catalog: (fixture: CatalogPage) => {
    const [ready] = readyCatalog(fixture).items;
    const unloaded = { ...structuredClone(catalog.items[0]), identity: { ...catalog.items[0].identity, id: unloadedId, display_name: 'able-unloaded', inference_id: 'able-unloaded' } };
    fixture.items = [unloaded, ready];
    fixture.pagination = { ...fixture.pagination, total_known: 2 };
    return fixture;
  } });
  await runtimeRoute(page);
  await page.route('**/ui-api/v1/model-actions', async (route) => {
    await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ request_id: 'req_capacity', error: { code: 'conflict', message: 'capacity full', retryable: false } }) });
  });
  await bootProduct(page, { ...productVariants[0], name: 'chat-capacity', width: 1440, height: 900 });
  await page.getByLabel(/Session key/i).fill('good-key');
  await page.getByRole('button', { name: /Connect/i }).click();
  await expect(page.getByTestId('toolbar-logout')).toBeVisible();
  await expect(page.getByTestId('toolbar-loaded-count')).toHaveText('1 running');
  await page.evaluate(() => { window.location.hash = 'chat'; });
  await page.getByRole('combobox', { name: 'Model for next turn' }).click();
  await page.getByRole('option', { name: 'able-unloaded Not running' }).click();
  await page.getByTestId('chat-load').click();
  await page.getByTestId('chat-load-dialog-confirm').click();
  const dialog = page.getByTestId('models-confirm');
  await expect(dialog).toBeVisible();
  const eviction = dialog.getByRole('combobox');
  await eviction.click();
  await expect(eviction).toHaveAttribute('aria-expanded', 'true');
  // The list renders inside the open modal dialog, so it is neither inert nor painted under it.
  const option = dialog.getByRole('option', { name: 'Choose a model', exact: true });
  await expect(option).toBeVisible();
  expect(await page.getByRole('listbox').evaluate((list) => ({ dialog: list.closest('dialog[open]')?.getAttribute('data-testid'), inert: list.closest('[inert]') !== null }))).toEqual({ dialog: 'models-confirm', inert: false });
  const box = await option.boundingBox();
  expect(box).not.toBeNull();
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[role="option"]')?.textContent ?? null, { x: (box?.x ?? 0) + (box?.width ?? 0) / 2, y: (box?.y ?? 0) + (box?.height ?? 0) / 2 })).toContain('Choose a model');
  await expectAxeClean(page);
  // One Escape closes only the list; the dialog under it stays open.
  await page.keyboard.press('Escape');
  await expect(eviction).toHaveAttribute('aria-expanded', 'false');
  await expect(dialog).toBeVisible();
});

for (const width of [1440, 390]) {
  test(`a failed answer offers Retry in words, with no pointer over it, at ${width}`, async ({ page }) => {
    await installMockApi(page, 'happy', { catalog: readyCatalog });
    await runtimeRoute(page);
    let failing = true;
    await page.route('**/v1/chat/completions?autoload=false', async (route) => {
      if (failing) await route.fulfill({ status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'Half an' } }] })}\n\n` });
      else await route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply('Whole answer.') });
    });
    await openChat(page, width);
    const composer = page.getByRole('textbox', { name: 'Message', exact: true });
    await composer.fill('Try this'); await composer.press('Enter');
    await expect(page.locator('.chat-status')).toHaveAttribute('data-status', 'error');
    await page.mouse.move(2, 400);
    const retry = page.getByRole('button', { name: fixtureString('en', 'chat.message.retry'), exact: true });
    await expect(retry).toHaveText(fixtureString('en', 'chat.message.retry'));
    await expect(retry).toBeInViewport({ ratio: 1 });
    expect(await retry.evaluate((element) => { let shown = 1; for (let node: Element | null = element; node; node = node.parentElement) shown *= Number(getComputedStyle(node).opacity); return shown; })).toBe(1);
    // The error reads as text, not as a bold headline.
    expect(await page.locator('.chat-turn-error').evaluate((element) => Number(getComputedStyle(element).fontWeight))).toBeLessThanOrEqual(400);
    await expectAxeClean(page);
    failing = false;
    await retry.click();
    await expect(page.locator('.chat-markdown')).toHaveText('Whole answer.');
    await expect(page.locator('article.chat-turn')).toHaveCount(1);
  });
}

// The rename field and the system prompt are ui-common fields: a composing IME keeps its Enter and Escape.
test('Korean composition survives in the rename field and the system prompt', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'Composition is driven through the Chrome DevTools Protocol.');
  await installMockApi(page, 'happy', { catalog: readyCatalog });
  await runtimeRoute(page);
  await page.route('**/v1/chat/completions?autoload=false', (route) => route.fulfill({ status: 200, contentType: 'text/event-stream', body: shortReply('ok') }));
  await openChat(page, 1440);
  const cdp = await page.context().newCDPSession(page);
  const compose = async (field: Locator): Promise<void> => {
    await field.focus();
    for (const text of ['ㅎ', '하', '한']) await cdp.send('Input.imeSetComposition', { text, selectionStart: text.length, selectionEnd: text.length });
    for (const key of ['Enter', 'Escape']) await field.dispatchEvent('keydown', { key, isComposing: true });
    await cdp.send('Input.insertText', { text: '한' });
  };
  const picker = page.getByRole('combobox', { name: fixtureString('en', 'chat.model.label') });
  await picker.click(); await page.getByRole('option', { name: `alpha ${fixtureString('en', 'chat.model.group.ready')}`, exact: true }).click();
  const composer = page.getByRole('textbox', { name: fixtureString('en', 'chat.composer.label'), exact: true });
  await composer.fill('hello'); await composer.press('Enter');
  await expect(page.locator('.chat-status')).toBeVisible();
  const row = page.locator('.chat-row').first();
  await row.getByRole('button').last().click();
  await page.getByRole('menuitem', { name: fixtureString('en', 'chat.list.rename'), exact: true }).click();
  const rename = page.locator('.chat-row-rename input');
  await rename.fill('');
  await compose(rename);
  await expect(rename).toHaveValue('한');
  await expect(rename).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(rename).toHaveCount(0);
  const tool = page.getByRole('button', { name: fixtureString('en', 'chat.settings.title'), exact: true });
  await tool.click();
  const drawer = page.getByTestId('chat-settings-drawer');
  const prompt = drawer.getByLabel(fixtureString('en', 'chat.settings.system_prompt'), { exact: true });
  await compose(prompt);
  await expect(prompt).toHaveValue('한');
  await expect(drawer).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(drawer).toBeHidden();
  await expect(tool).toBeFocused();
});
