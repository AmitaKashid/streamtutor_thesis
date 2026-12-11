"""Convert a streamed text chunk to a speech-friendly approximation.

The UI receives the original text; this is only for the TTS input. Chunks may
end inside markup, so delimiter characters are removed independently.
"""
import re


def speech_text(text: str) -> str:
    text = re.sub(r'!?\[([^\]]+)\]\([^)]*\)', r'\1', text)

    def heading(match):
        value = match.group(1).rstrip()
        # A heading followed by a list is a separate spoken unit, even if the
        # Markdown author omitted punctuation. Ignore closing formatting when
        # deciding whether it already has a sentence mark.
        ending = value.rstrip('*_`~ \t')
        return value if ending.endswith(('.', '!', '?', ':', ';')) else value + '.'

    text = re.sub(r'(?m)^[ \t]{0,3}#{1,6}[ \t]+([^\r\n]+)(?=\r?\n)', heading, text)
    # Consecutive list items without terminal punctuation otherwise collapse
    # into one run-on sentence when newlines are normalized below.
    text = re.sub(r'(?m)(?<![.!?:;\n])(?<=\S)[ \t]*\r?\n[ \t]*(?=(?:[-+*]|\d+[.)])[ \t]+)', '.\n', text)
    text = re.sub(r'(?m)^[ \t]{0,3}#{1,6}[ \t]*', '', text)
    text = re.sub(r'(?m)^[ \t]*(?:[-+*][ \t]+|\d+[.)][ \t]+|>[ \t]*)', '', text)
    text = re.sub(r'(?<=\d)\s*\*\s*(?=\d)', ' times ', text)
    text = text.replace('*', '').replace('`', '').replace('~', '')
    text = re.sub(r'(?<!\w)_+|_+(?!\w)', '', text)
    return re.sub(r'\s+', ' ', text).strip()
