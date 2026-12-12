/** The teaching editor stores only style-specific text, never questions. */
export const TEACHING_STYLES = ['socratic', 'adaptive', 'inquiry', 'collaborative'];
export const PROMPT_STORAGE_KEY = 'streamtutor.teaching-prompts.v1';

/** @param {unknown} data @returns {{version: string, limit: number, defaults: Record<string, string>} | null} */
export function parsePromptCatalog(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null;
  const { version, max_characters: limit, styles } = data;
  if (typeof version !== 'string' || !Number.isInteger(limit) || limit < 1 || limit > 10000 || !Array.isArray(styles)) return null;
  /** @type {Record<string, string>} */
  const defaults = {};
  for (const row of styles) {
    if (!row || !TEACHING_STYLES.includes(row.id) || typeof row.default_prompt !== 'string' ||
        !row.default_prompt.trim() || row.default_prompt.length > limit || row.id in defaults) return null;
    defaults[row.id] = row.default_prompt;
  }
  if (TEACHING_STYLES.some((id) => !(id in defaults))) return null;
  return { version, limit, defaults };
}

/** @param {unknown} data @param {number} limit */
export function readPromptDrafts(data, limit = 3000) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return {};
  /** @type {Record<string, string>} */
  const result = {};
  for (const id of TEACHING_STYLES) {
    const text = data[id];
    if (typeof text === 'string' && text.length <= limit && !/[\x00-\x08\x0b\x0c\x0e-\x1f]/.test(text)) result[id] = text;
  }
  return result;
}

/** @param {Record<string, string>} drafts @param {string} style */
export function selectedPrompt(drafts, style) {
  const text = drafts[style];
  return typeof text === 'string' && text.trim() ? text : null;
}
