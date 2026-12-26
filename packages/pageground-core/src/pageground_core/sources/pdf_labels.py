"""Spec-compliant PDF 1.7 §12.4.2 `/PageLabels` number-tree parser over PyMuPDF xrefs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_PDF_WHITESPACE = frozenset(" \t\r\n\x0c\x00")
_PDF_DELIMITERS = frozenset("()<>[]{}/%")
_SIMPLE_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}
_ROMAN_NUMERALS: tuple[tuple[int, str], ...] = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)


@dataclass(frozen=True)
class _PdfName:
    value: str


@dataclass(frozen=True)
class _PdfRef:
    xref: int


def _decode_pdf_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace")
    return raw.decode("latin-1")


def _read_escape(raw: str, pos: int) -> tuple[bytes, int]:
    """Decode one backslash escape starting at the character after `\\`."""
    n = len(raw)
    if pos >= n:
        return b"", pos
    ch = raw[pos]
    if ch == "\r":
        return b"", pos + (2 if pos + 1 < n and raw[pos + 1] == "\n" else 1)
    if ch == "\n":
        return b"", pos + 1
    if ch in _SIMPLE_ESCAPES:
        return _SIMPLE_ESCAPES[ch].encode("latin-1"), pos + 1
    if "0" <= ch <= "7":
        end = pos + 1
        while end < n and end < pos + 3 and "0" <= raw[end] <= "7":
            end += 1
        return bytes([int(raw[pos:end], 8) & 0xFF]), end
    return ch.encode("latin-1", errors="replace"), pos + 1


def _read_literal_string(raw: str, pos: int) -> tuple[str, int]:
    """Read a PDF literal string `(...)` starting at index after `(`."""
    buf = bytearray()
    depth = 1
    n = len(raw)
    while pos < n and depth > 0:
        ch = raw[pos]
        if ch == "\\":
            chunk, pos = _read_escape(raw, pos + 1)
            buf.extend(chunk)
        elif ch == "(":
            depth += 1
            buf.append(ord("("))
            pos += 1
        elif ch == ")":
            depth -= 1
            if depth > 0:
                buf.append(ord(")"))
            pos += 1
        else:
            buf.extend(ch.encode("latin-1", errors="replace"))
            pos += 1
    return _decode_pdf_bytes(bytes(buf)), pos


def _read_hex_string(raw: str, pos: int) -> tuple[str, int]:
    """Read a PDF hex string `<...>` starting at index after `<`."""
    digits: list[str] = []
    n = len(raw)
    while pos < n and raw[pos] != ">":
        if raw[pos] not in _PDF_WHITESPACE:
            digits.append(raw[pos])
        pos += 1
    if pos < n and raw[pos] == ">":
        pos += 1
    hex_str = "".join(digits)
    if len(hex_str) % 2 == 1:
        hex_str += "0"
    try:
        return _decode_pdf_bytes(bytes.fromhex(hex_str)), pos
    except ValueError:
        return "", pos


def _read_name(raw: str, pos: int) -> tuple[_PdfName, int]:
    """Read a PDF `/Name` token starting at index after `/`."""
    n = len(raw)
    out = bytearray()
    while pos < n and raw[pos] not in _PDF_WHITESPACE and raw[pos] not in _PDF_DELIMITERS:
        if raw[pos] == "#" and pos + 2 < n:
            try:
                out.append(int(raw[pos + 1 : pos + 3], 16))
                pos += 3
                continue
            except ValueError:
                pass
        out.extend(raw[pos].encode("latin-1", errors="replace"))
        pos += 1
    return _PdfName(out.decode("utf-8", errors="replace")), pos


def _read_atom(raw: str, pos: int) -> tuple[object, int]:
    n = len(raw)
    start = pos
    while pos < n and raw[pos] not in _PDF_WHITESPACE and raw[pos] not in _PDF_DELIMITERS:
        pos += 1
    word = raw[start:pos]
    try:
        return int(word), pos
    except ValueError:
        return word, pos


def _tokenize_pdf(raw: str) -> list[object]:
    tokens: list[object] = []
    pos = 0
    n = len(raw)
    while pos < n:
        ch = raw[pos]
        if ch in _PDF_WHITESPACE:
            pos += 1
        elif ch == "%":
            while pos < n and raw[pos] not in "\r\n":
                pos += 1
        elif raw.startswith("<<", pos) or raw.startswith(">>", pos):
            tokens.append(raw[pos : pos + 2])
            pos += 2
        elif ch in "[]":
            tokens.append(ch)
            pos += 1
        elif ch == "(":
            val, pos = _read_literal_string(raw, pos + 1)
            tokens.append(val)
        elif ch == "<":
            val, pos = _read_hex_string(raw, pos + 1)
            tokens.append(val)
        elif ch == "/":
            name, pos = _read_name(raw, pos + 1)
            tokens.append(name)
        else:
            atom, pos = _read_atom(raw, pos)
            tokens.append(atom)
    return tokens


def _parse_value(tokens: list[object], pos: int) -> tuple[object, int]:
    if pos >= len(tokens):
        return None, pos
    tok = tokens[pos]
    if tok == "<<":
        return _parse_dict(tokens, pos + 1)
    if tok == "[":
        return _parse_array(tokens, pos + 1)
    if isinstance(tok, int) and pos + 2 < len(tokens) and isinstance(tokens[pos + 1], int) and tokens[pos + 2] == "R":
        return _PdfRef(tok), pos + 3
    return tok, pos + 1


def _parse_dict(tokens: list[object], pos: int) -> tuple[dict[str, object], int]:
    out: dict[str, object] = {}
    while pos < len(tokens) and tokens[pos] != ">>":
        key = tokens[pos]
        pos += 1
        if not isinstance(key, _PdfName):
            continue
        val, pos = _parse_value(tokens, pos)
        out[key.value] = val
    if pos < len(tokens) and tokens[pos] == ">>":
        pos += 1
    return out, pos


def _parse_array(tokens: list[object], pos: int) -> tuple[list[object], int]:
    out: list[object] = []
    while pos < len(tokens) and tokens[pos] != "]":
        val, pos = _parse_value(tokens, pos)
        out.append(val)
    if pos < len(tokens) and tokens[pos] == "]":
        pos += 1
    return out, pos


def _parse_pdf_object(raw: str) -> object:
    tokens = _tokenize_pdf(raw)
    if not tokens:
        return None
    val, _ = _parse_value(tokens, 0)
    return val


def _resolve_obj(doc: Any, obj: object, seen: set[int]) -> object:
    if not isinstance(obj, _PdfRef):
        return obj
    if obj.xref in seen or obj.xref <= 0:
        return None
    seen.add(obj.xref)
    try:
        raw = doc.xref_object(obj.xref, compressed=False)
    except Exception:  # noqa: BLE001 - malformed indirect xref fails safely
        return None
    return _parse_pdf_object(raw) if isinstance(raw, str) else None


def _collect_nums(
    doc: Any,
    nums: list[object],
    ranges: dict[int, dict[str, object]],
    seen: set[int],
) -> None:
    for idx in range(0, len(nums) - 1, 2):
        page_idx = _resolve_obj(doc, nums[idx], seen)
        rule = _resolve_obj(doc, nums[idx + 1], seen)
        if isinstance(page_idx, int) and not isinstance(page_idx, bool) and page_idx >= 0 and isinstance(rule, dict):
            ranges[page_idx] = rule


def _collect_number_tree(
    doc: Any,
    node: object,
    ranges: dict[int, dict[str, object]],
    seen: set[int],
) -> None:
    resolved = _resolve_obj(doc, node, seen)
    if not isinstance(resolved, dict):
        return
    if "Nums" in resolved:
        nums = _resolve_obj(doc, resolved["Nums"], seen)
        if isinstance(nums, list):
            _collect_nums(doc, nums, ranges, seen)
    if "Kids" in resolved:
        kids = _resolve_obj(doc, resolved["Kids"], seen)
        if isinstance(kids, list):
            for kid in kids:
                _collect_number_tree(doc, kid, ranges, seen)


def _to_roman(num: int) -> str:
    if num <= 0:
        return ""
    parts: list[str] = []
    rem = num
    for value, sym in _ROMAN_NUMERALS:
        if rem >= value:
            count, rem = divmod(rem, value)
            parts.append(sym * count)
    return "".join(parts)


def _format_label_number(style: str | None, num: int) -> str:
    if style is None or num <= 0:
        return ""
    if style == "D":
        return str(num)
    if style == "R":
        return _to_roman(num)
    if style == "r":
        return _to_roman(num).lower()
    if style == "A":
        return chr(ord("A") + (num - 1) % 26) * ((num - 1) // 26 + 1)
    if style == "a":
        return chr(ord("a") + (num - 1) % 26) * ((num - 1) // 26 + 1)
    return ""


def _render_rule_label(rule: dict[str, object], offset: int) -> str | None:
    raw_prefix = rule.get("P")
    prefix = raw_prefix if isinstance(raw_prefix, str) else ""
    raw_style = rule.get("S")
    style = raw_style.value if isinstance(raw_style, _PdfName) else None
    raw_start = rule.get("St", 1)
    start_num = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) and raw_start >= 1 else 1
    suffix = _format_label_number(style, start_num + offset)
    return f"{prefix}{suffix}".strip() or None


def _expand_label_ranges(
    ordered: list[tuple[int, dict[str, object]]],
    page_count: int,
) -> list[str | None]:
    out: list[str | None] = []
    r_idx = -1
    for page_idx in range(page_count):
        while r_idx + 1 < len(ordered) and ordered[r_idx + 1][0] <= page_idx:
            r_idx += 1
        if r_idx < 0:
            out.append(str(page_idx + 1))
        else:
            start_page, rule = ordered[r_idx]
            out.append(_render_rule_label(rule, page_idx - start_page))
    return out


def _resolve_page_labels_root(doc: Any) -> object:
    catalog = doc.pdf_catalog()
    if not catalog:
        return None
    key_type, key_val = doc.xref_get_key(catalog, "PageLabels")
    if key_type == "xref":
        return _PdfRef(int(str(key_val).split()[0]))
    if key_type == "dict":
        return _parse_pdf_object(str(key_val))
    return None


def read_doc_page_labels(doc: Any, page_count: int) -> list[str | None]:
    """Read explicit PDF 1.7 §12.4.2 `/PageLabels` from an open PyMuPDF doc, or `[None]*page_count` if absent."""
    if page_count <= 0:
        return []
    blank: list[str | None] = [None] * page_count
    try:
        root_obj = _resolve_page_labels_root(doc)
        if root_obj is None:
            return blank
        ranges: dict[int, dict[str, object]] = {}
        _collect_number_tree(doc, root_obj, ranges, set())
        if not ranges:
            return blank
        return _expand_label_ranges(sorted(ranges.items()), page_count)
    except Exception:  # noqa: BLE001 - malformed /PageLabels must not fail the document
        return blank
