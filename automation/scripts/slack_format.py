"""Convert the GitHub Markdown that agents write into Slack mrkdwn.

Slack does not render `**bold**`, `#` headings, Markdown links or pipe tables. Every message the
bot posts goes through to_mrkdwn, so a reply stays readable even when an agent ignores the
formatting hint in its prompt. Code blocks, inline code and Slack's own `<...>` mentions and links
are left unchanged.
"""

import re

SLACK_STYLE_HINT = "格式：粗體用 **雙星號**，條列用 •，不要用 # 標題或表格。"
ZERO_WIDTH_SPACE = "​"

FENCE = re.compile(r"^\s*```")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
BULLET = re.compile(r"^(\s*)[-*+]\s+")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
PROTECTED = re.compile(r"`[^`\n]+`|<[^<>\n]+>")
LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
# Slack's own *bold*, written by an agent. It still needs spacers next to CJK text.
SLACK_BOLD = re.compile(r"(?<!\*)\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?!\*)")
BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")


def needs_spacer(character):
    """Slack renders *bold* only next to spaces or ASCII punctuation, not next to CJK text."""
    if not character or character.isspace() or character == ZERO_WIDTH_SPACE:
        return False
    return not (character.isascii() and not character.isalnum())


def emphasis(match, marker):
    text = match.string
    inner = next(group for group in match.groups() if group is not None)
    before = text[match.start() - 1] if match.start() > 0 else ""
    after = text[match.end()] if match.end() < len(text) else ""
    left = ZERO_WIDTH_SPACE if needs_spacer(before) else ""
    right = ZERO_WIDTH_SPACE if needs_spacer(after) else ""
    return f"{left}{marker}{inner}{marker}{right}"


def convert_inline(text):
    """Convert bold, strikethrough and links outside inline code and Slack <...> tokens."""
    pieces = []
    position = 0
    for match in PROTECTED.finditer(text):
        pieces.append(convert_plain(text[position:match.start()]))
        pieces.append(match.group(0))
        position = match.end()
    pieces.append(convert_plain(text[position:]))
    return "".join(pieces)


def convert_plain(text):
    text = LINK.sub(lambda match: f"<{match.group(2)}|{match.group(1)}>", text)
    text = SLACK_BOLD.sub(lambda match: emphasis(match, "*"), text)
    text = BOLD.sub(lambda match: emphasis(match, "*"), text)
    return STRIKE.sub(lambda match: emphasis(match, "~"), text)


def table_cells(row):
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def convert_table(rows):
    """Turn a pipe table into one bullet per body row: the first cell bold, the rest after it."""
    has_header = len(rows) > 1 and TABLE_SEPARATOR.match(rows[1])
    body = rows[2:] if has_header else rows
    lines = []
    for row in body:
        if TABLE_SEPARATOR.match(row):
            continue
        cells = [cell for cell in table_cells(row) if cell]
        if not cells:
            continue
        first = convert_inline(cells[0])
        rest = " ｜ ".join(convert_inline(cell) for cell in cells[1:])
        lines.append(f"• *{first}*：{rest}" if rest else f"• {first}")
    return lines


def convert_line(line):
    heading = HEADING.match(line)
    if heading:
        title = heading.group(1).replace("**", "").strip()
        return f"*{convert_inline(title)}*" if title else ""
    line = BULLET.sub(lambda match: match.group(1) + "• ", line, count=1)
    return convert_inline(line)


def to_mrkdwn(text):
    """Return text with GitHub Markdown rewritten for Slack."""
    output = []
    lines = text.split("\n")
    index = 0
    in_code = False
    while index < len(lines):
        line = lines[index]
        if FENCE.match(line):
            in_code = not in_code
            output.append(line)
            index += 1
            continue
        if in_code:
            output.append(line)
            index += 1
            continue
        if TABLE_ROW.match(line):
            end = index
            while end < len(lines) and TABLE_ROW.match(lines[end]):
                end += 1
            output.extend(convert_table(lines[index:end]))
            index = end
            continue
        output.append(convert_line(line))
        index += 1
    return "\n".join(output)
