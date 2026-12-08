/** Convert the server catalog into choices without exposing an engine option. */
export function ttsModelOptions(payload) {
  if (!payload || !Array.isArray(payload.models)) return null;
  const seen = new Set();
  const options = [];
  for (const model of payload.models) {
    if (!model || typeof model.id !== "string" || typeof model.label !== "string"
        || !model.id || !model.label || model.id === "audio_cpp" || seen.has(model.id)) continue;
    seen.add(model.id);
    const reason = typeof model.disabled_reason === "string" ? model.disabled_reason : "";
    options.push({ value: model.id, label: reason ? `${model.label} (unavailable)` : model.label,
                   disabled: Boolean(reason), reason });
  }
  return options.length ? options : null;
}
