from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Pattern, Protocol, runtime_checkable


NUMBER_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

NUMBER_SEQUENCE_PATTERN = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    r"(?:[\s-]+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))+\b",
    re.IGNORECASE,
)
LONG_DIGIT_SEQUENCE_PATTERN = re.compile(r"(?<!\w)(?:\d[\s().-]*){6,}\d(?!\w)")
MULTI_SPACE_PATTERN = re.compile(r"[ \t]+")
BLANK_LINE_PATTERN = re.compile(r"\n{3,}")


@runtime_checkable
class TextEnhancer(Protocol):
    def enhance(self, text: str) -> str:
        """Return normalized text based on OCR output."""


def _build_obfuscated_pattern(term: str) -> Pattern[str]:
    parts = []
    for character in term:
        if character == " ":
            parts.append(r"\W+")
        else:
            parts.append(re.escape(character) + r"\W*")
    pattern = r"\b" + "".join(parts)
    if pattern.endswith(r"\W*"):
        pattern = pattern[:-3]
    pattern += r"\b"
    return re.compile(pattern, re.IGNORECASE)


def _normalize_spelled_numbers(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        tokens = re.split(r"[\s-]+", match.group(0).strip().lower())
        return "".join(NUMBER_WORDS[token] for token in tokens if token in NUMBER_WORDS)

    return NUMBER_SEQUENCE_PATTERN.sub(replace, text)


def _normalize_obfuscated_terms(text: str, replacements: Dict[str, Pattern[str]]) -> str:
    normalized = text
    for replacement, pattern in replacements.items():
        normalized = pattern.sub(replacement, normalized)
    return normalized


def _collapse_spaced_digits(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return re.sub(r"\D", "", match.group(0))

    return LONG_DIGIT_SEQUENCE_PATTERN.sub(replace, text)


def _normalize_whitespace(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = MULTI_SPACE_PATTERN.sub(" ", raw_line).strip()
        if line:
            lines.append(line)
    compact = "\n".join(lines)
    return BLANK_LINE_PATTERN.sub("\n\n", compact).strip()


@dataclass(slots=True)
class RuleBasedTextEnhancer:
    """Lightweight OCR post-processor for fraud-detection text normalization."""

    normalize_spacing: bool = True
    normalize_obfuscated_terms: bool = True
    normalize_number_words: bool = True
    collapse_spaced_digits: bool = True
    extra_replacements: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._replacement_patterns = {
            "whatsapp": _build_obfuscated_pattern("whatsapp"),
            "telegram": _build_obfuscated_pattern("telegram"),
            "upi": _build_obfuscated_pattern("upi"),
            "gpay": _build_obfuscated_pattern("gpay"),
            "paytm": _build_obfuscated_pattern("paytm"),
            "phonepe": _build_obfuscated_pattern("phonepe"),
            "direct payment": _build_obfuscated_pattern("direct payment"),
            "pay outside": _build_obfuscated_pattern("pay outside"),
        }
        for replacement in self.extra_replacements:
            self._replacement_patterns[replacement] = _build_obfuscated_pattern(replacement)

    def enhance(self, text: str) -> str:
        normalized = text or ""
        if self.normalize_number_words:
            normalized = _normalize_spelled_numbers(normalized)
        if self.normalize_obfuscated_terms:
            normalized = _normalize_obfuscated_terms(normalized, self._replacement_patterns)
        if self.collapse_spaced_digits:
            normalized = _collapse_spaced_digits(normalized)
        if self.normalize_spacing:
            normalized = _normalize_whitespace(normalized)
        return normalized


def normalize_text(text: str) -> str:
    return RuleBasedTextEnhancer().enhance(text)
