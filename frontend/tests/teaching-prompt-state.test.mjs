import test from 'node:test';
import assert from 'node:assert/strict';
import { TEACHING_STYLES, parsePromptCatalog, readPromptDrafts, selectedPrompt } from '../app/teaching-prompt-state.mjs';

const catalog = {version: 'v1', max_characters: 3000,
  styles: TEACHING_STYLES.map((id) => ({id, default_prompt: `${id} method`}))};

test('reads the backend defaults for all four styles', () => {
  const parsed = parsePromptCatalog(catalog);
  assert.equal(parsed.defaults.socratic, 'socratic method');
  assert.equal(parsed.defaults.inquiry, 'inquiry method');
  assert.equal(parsed.limit, 3000);
});

test('rejects incomplete or malformed catalog data', () => {
  assert.equal(parsePromptCatalog(null), null);
  assert.equal(parsePromptCatalog({...catalog, styles: catalog.styles.slice(1)}), null);
  assert.equal(parsePromptCatalog({...catalog, styles: [...catalog.styles, catalog.styles[0]]}), null);
  assert.equal(parsePromptCatalog({...catalog, max_characters: 1000000}), null);
});

test('retains independent drafts, ignores malformed storage and uses default for blank text', () => {
  const drafts = readPromptDrafts({socratic: 'Ask about bicycles', inquiry: 'Try a test',
    adaptive: 22, collaborative: 'bad\u0000text', stranger: 'ignore'});
  assert.deepEqual(drafts, {socratic: 'Ask about bicycles', inquiry: 'Try a test'});
  assert.equal(selectedPrompt(drafts, 'socratic'), 'Ask about bicycles');
  assert.equal(selectedPrompt(drafts, 'inquiry'), 'Try a test');
  assert.equal(selectedPrompt({...drafts, adaptive: '  '}, 'adaptive'), null);
  assert.equal(selectedPrompt(drafts, 'collaborative'), null);
});
