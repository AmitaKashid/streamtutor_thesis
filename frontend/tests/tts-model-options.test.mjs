import test from "node:test";
import assert from "node:assert/strict";
import { ttsModelOptions } from "../app/tts-model-options.mjs";

test("keeps model names, adds catalog entries, and does not expose audio.cpp", () => {
  const options = ttsModelOptions({ models: [
    { id: "kokoro", label: "Kokoro" },
    { id: "chatterbox_stream", label: "Chatterbox Stream", disabled_reason: "Offline only" },
    { id: "custom_voice", label: "Custom Voice" },
    { id: "audio_cpp", label: "audio.cpp" },
  ] });
  assert.deepEqual(options.map((option) => option.value), ["kokoro", "chatterbox_stream", "custom_voice"]);
  assert.equal(options[1].disabled, true);
  assert.match(options[1].label, /unavailable/);
  assert.equal(options[1].reason, "Offline only");
  assert.equal(options[2].disabled, false);
});

test("invalid or empty catalog keeps the existing UI fallback", () => {
  assert.equal(ttsModelOptions(null), null);
  assert.equal(ttsModelOptions({ models: [null, { id: "bad" }] }), null);
  const options = ttsModelOptions({ models: [{ id: "kokoro", label: "Kokoro" }, { id: "kokoro", label: "duplicate" }] });
  assert.equal(options.length, 1);
});
