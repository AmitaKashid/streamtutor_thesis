"""Convert a streamed text chunk to the transcript sent to TTS and captions.

The original model output remains available for text-only mode and evaluation.
Spoken captions use this same normalized transcript to preserve alignment.
"""
import re


_PROTECTED = re.compile(
    r'`[^`]*`|https?://[^\s<>]+|www\.[^\s<>]+|[\w.%+\-]+@[\w.\-]+\.[A-Za-z]{2,}',
    re.IGNORECASE,
)
_EXAMPLE = re.compile(r'(?<![\w.])[Ee]\.[ \t]*g\.(?!\w)')
_THAT_IS = re.compile(r'(?<![\w.])[Ii]\.[ \t]*e\.(?!\w)')
_VERSUS = re.compile(r'(?<![\w.])[Vv]s\.(?=[ \t]+\S)')
_ETC = re.compile(r'(?<![\w.])etc\.(?!\w)')
_YES_NO = re.compile(r'(?<![\w/])yes[ \t]*/[ \t]*no(?![\w/])', re.IGNORECASE)
_NUMBER_SIGN = re.compile(r'(?<![\w#])#(?=\d+(?!\w))')


def _spoken_abbreviations(text: str) -> str:
    """Expand a small, unambiguous English set outside URLs and code."""
    def expand(part: str) -> str:
        def replacement(phrase: str):
            return lambda match: phrase.capitalize() if match.group()[0].isupper() else phrase

        part = _EXAMPLE.sub(replacement('for example'), part)
        part = _THAT_IS.sub(replacement('that is'), part)
        part = _VERSUS.sub(replacement('versus'), part)
        part = _YES_NO.sub(replacement('yes or no'), part)
        part = _NUMBER_SIGN.sub('number ', part)
        # Keep the terminal period unless another punctuation mark follows.
        part = _ETC.sub(lambda m: 'and so on' if part[m.end():m.end()+1] in (',', ';', ':') else 'and so on.', part)
        return part

    pieces, pos = [], 0
    for match in _PROTECTED.finditer(text):
        pieces.extend((expand(text[pos:match.start()]), match.group()))
        pos = match.end()
    pieces.append(expand(text[pos:]))
    return ''.join(pieces)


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
    text = re.sub(r'(?m)^[ \t]{0,3}#{1,6}[ \t]+', '', text)
    text = re.sub(r'(?m)^[ \t]*(?:[-+*][ \t]+|\d+[.)][ \t]+|>[ \t]*)', '', text)
    text = _spoken_abbreviations(text)
    text = re.sub(r'(?<=\d)\s*\*\s*(?=\d)', ' times ', text)
    text = text.replace('*', '').replace('`', '').replace('~', '')
    text = re.sub(r'(?<!\w)_+|_+(?!\w)', '', text)
    return re.sub(r'\s+', ' ', text).strip()
