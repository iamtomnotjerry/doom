from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from bs4 import (
    BeautifulSoup,
    Comment,
    Declaration,
    Doctype,
    NavigableString,
    ProcessingInstruction,
    Tag,
)

from src.scraper import RawArticle

FILENAME_IMG_RE = re.compile(
    r"^(mceclip\d+|image\d*|screen[_ ]?shot.*|clip.*|unnamed.*|\d+)\.(png|jpe?g|gif|webp)$",
    re.IGNORECASE,
)
CALLOUT_LABELS = {
    "tip",
    "note",
    "important",
    "warning",
    "pro tip",
    "caution",
    "best practice",
    "info",
    "use case",
}
BOILERPLATE_HEADING_RE = re.compile(
    r"^that['\u2019]s\s+all!?(?:\s+(?:congratulations?!|it['\u2019]s\s+just\s+that\s+simple!?))?$",
    re.IGNORECASE,
)
BOILERPLATE_TEXT_RE = re.compile(
    r"(?:optisigns\s+is\s+(?:the|a)\s+leader\s+in\s+digital\s+signage"
    r"|if\s+you\s+have\s+(?:any\s+)?additional\s+questions(?:,?\s+concerns)?,?\s+or\s+(?:any\s+)?feedback\s+about\s+optisigns)",
    re.IGNORECASE,
)
RELATED_HEADING_RE = re.compile(r"^related\s+articles?:?$", re.IGNORECASE)
PREV_NEXT_RE = re.compile(r"^(?:previous|next)\s+article\s*[-:\u2013\u2014]", re.IGNORECASE)
NOISE_CLASS_RE = re.compile(
    r"(^|[\s_-])(navbar|sidebar|advert|ads|promo|cookie|breadcrumb)($|[\s_-])",
    re.IGNORECASE,
)
SAFE_LINK_SCHEMES = {"", "http", "https", "mailto"}
SAFE_IFRAME_SCHEMES = {"http", "https"}
TRACKING_QUERY_KEYS = {
    "gclid",
    "fbclid",
    "dib",
    "dib_tag",
    "crid",
    "sprefix",
    "qid",
    "sr",
    "ref_",
    "mc_cid",
    "mc_eid",
    "si",
}
IGNORED_STRING_TYPES = (Comment, Declaration, Doctype, ProcessingInstruction)


@dataclass(frozen=True)
class CleanedArticle:
    id: int
    title: str
    slug: str
    html_url: str
    updated_at: str
    category: str
    section: str
    markdown: str
    content_hash: str
    body_markdown: str = ""


def _collapse_inline(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"[ \t\r\n]+", " ", text)


def _is_descriptive_alt(alt: str) -> bool:
    alt = alt.strip()
    if len(alt) < 3:
        return False
    if FILENAME_IMG_RE.match(alt) or alt.lower().endswith(
        (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
    ):
        return False
    return True


def _sanitize_url(raw_url: str, *, allowed_schemes: set[str]) -> str | None:
    """Validate URL scheme, fix double-escaped &amp;, strip tracking params, and escape MD parens."""
    url = re.sub(r"[\r\n\t]+", "", raw_url).strip().replace("&amp;", "&")
    if not url:
        return None
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in allowed_schemes:
        return None
    if scheme in {"http", "https"} and parsed.query:
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not (k.lower() in TRACKING_QUERY_KEYS or k.lower().startswith("utm_"))
        ]
        url = urlunparse(parsed._replace(query=urlencode(kept, doseq=True)))
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _is_host(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _normalize_iframe_url(src: str) -> tuple[str, str] | None:
    clean = _sanitize_url(src, allowed_schemes=SAFE_IFRAME_SCHEMES)
    if not clean:
        return None
    parsed = urlparse(clean)
    host = (parsed.hostname or "").lower()
    if _is_host(host, "youtube.com") or _is_host(host, "youtube-nocookie.com"):
        match = re.search(r"/embed/([A-Za-z0-9_-]+)", parsed.path)
        if match:
            return "Embedded Video", f"https://www.youtube.com/watch?v={match.group(1)}"
        return "Embedded Video", clean
    if _is_host(host, "vimeo.com"):
        return "Embedded Video", clean
    return "Embedded Media", clean


def _strip_noise(soup: BeautifulSoup) -> None:
    # Remove HTML comments, doctypes, and processing instructions
    for node in list(soup.find_all(string=lambda s: isinstance(s, IGNORED_STRING_TYPES))):
        node.extract()

    # Remove scripts, styles, navigation chrome, and SVG icons
    for tag in soup.find_all(
        ["script", "style", "nav", "aside", "header", "footer", "noscript", "svg"]
    ):
        tag.decompose()

    # Remove explicit ad/nav wrapper blocks identified by class or id
    for tag in list(soup.find_all(["div", "section"])):
        if tag.parent is None:
            continue
        classes = " ".join(tag.get("class") or [])
        tag_id = str(tag.get("id") or "")
        if (classes and NOISE_CLASS_RE.search(classes)) or (
            tag_id and NOISE_CLASS_RE.search(tag_id)
        ):
            tag.decompose()

    # Remove "Related Articles" trailing sections to avoid cross-article RAG keyword pollution
    for heading in list(soup.find_all(["h2", "h3", "h4"])):
        if heading.parent is None:
            continue
        txt = _collapse_inline(heading.get_text(" ")).strip()
        if RELATED_HEADING_RE.match(txt):
            nxt = heading.find_next_sibling()
            while nxt is not None and nxt.name in {"ul", "ol", "p"}:
                after = nxt.find_next_sibling()
                if nxt.find("a", href=True) or not nxt.get_text(strip=True):
                    nxt.decompose()
                    nxt = after
                else:
                    break
            heading.decompose()

    # Remove Previous/Next navigation links and repetitive promotional footers
    for tag in list(soup.find_all(["h2", "h3", "h4", "p"])):
        if tag.parent is None:
            continue
        txt = _collapse_inline(tag.get_text(" ")).strip()
        if PREV_NEXT_RE.match(txt) and len(txt) < 200:
            tag.decompose()
        elif BOILERPLATE_HEADING_RE.match(txt):
            nxt = tag.find_next_sibling()
            if (
                nxt is not None
                and nxt.name in {"p", "h2", "h3", "h4"}
                and len(_collapse_inline(nxt.get_text(" ")).strip()) < 450
                and BOILERPLATE_TEXT_RE.search(nxt.get_text(" "))
            ):
                nxt.decompose()
            tag.decompose()
        elif BOILERPLATE_TEXT_RE.search(txt) and len(txt) < 450:
            tag.decompose()


def _wrap_emphasis(raw_inner: str, marker: str) -> str:
    stripped = raw_inner.strip()
    if not stripped:
        return " " if raw_inner else ""
    lead = " " if raw_inner.startswith(" ") else ""
    trail = " " if raw_inner.endswith(" ") else ""
    if set(stripped) <= {"*"}:
        return f"{lead}{stripped}{trail}"
    if stripped.startswith("*[Screenshot:") and stripped.endswith("]*"):
        return f"{lead}{stripped}{trail}"
    if marker == "**" and stripped.startswith("**") and stripped.endswith("**"):
        return f"{lead}{stripped}{trail}"
    if (
        marker == "*"
        and stripped.startswith("*")
        and stripped.endswith("*")
        and not stripped.startswith("**")
    ):
        return f"{lead}{stripped}{trail}"
    return f"{lead}{marker}{stripped}{marker}{trail}"


def _format_inline_code(txt: str) -> str:
    txt = txt.replace("\xa0", " ").replace("\u200b", "").strip()
    if not txt:
        return ""
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", txt)), default=0)
    fence = "`" * (max_ticks + 1)
    if txt.startswith("`") or txt.endswith("`"):
        return f"{fence} {txt} {fence}"
    return f"{fence}{txt}{fence}"


def _render_inline(node: Tag | NavigableString) -> str:
    if isinstance(node, IGNORED_STRING_TYPES):
        return ""
    if isinstance(node, NavigableString):
        return _collapse_inline(str(node))
    if not isinstance(node, Tag):
        return ""

    name = node.name.lower()
    if name == "br":
        return "\n"
    if name == "img":
        alt = _collapse_inline(str(node.get("alt") or "")).strip()
        if not _is_descriptive_alt(alt):
            return ""
        safe_alt = alt.replace("*", "").replace("[", "(").replace("]", ")")
        return f" *[Screenshot: {safe_alt}]* "
    if name == "code" and (not node.parent or node.parent.name != "pre"):
        return _format_inline_code(node.get_text())
    if name == "a":
        raw_inner = "".join(_render_inline(c) for c in node.children)
        inner = raw_inner.strip()
        if not inner:
            return ""
        lead = " " if raw_inner.startswith(" ") else ""
        trail = " " if raw_inner.endswith(" ") else ""
        href = _sanitize_url(str(node.get("href") or ""), allowed_schemes=SAFE_LINK_SCHEMES)
        if not href:
            return f"{lead}{inner}{trail}"
        return f"{lead}[{inner}]({href}){trail}"
    if name in {"strong", "b"}:
        raw_inner = "".join(_render_inline(c) for c in node.children)
        return _wrap_emphasis(raw_inner, "**")
    if name in {"em", "i"}:
        raw_inner = "".join(_render_inline(c) for c in node.children)
        return _wrap_emphasis(raw_inner, "*")
    if name == "iframe":
        norm = _normalize_iframe_url(str(node.get("src") or ""))
        return f" [{norm[0]}]({norm[1]}) " if norm else ""

    return "".join(_render_inline(c) for c in node.children)


def _extract_pre_text(node: Tag | NavigableString) -> str:
    """Extract code text preserving <br> and block-element newlines inside <pre>."""
    if isinstance(node, IGNORED_STRING_TYPES):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name == "br":
        return "\n"
    inner = "".join(_extract_pre_text(c) for c in node.children)
    if name in {"div", "p", "li"}:
        return inner + "\n"
    return inner


def _render_pre(tag: Tag) -> str:
    code_tag = tag.find("code")
    lang = ""
    if code_tag:
        for cls in code_tag.get("class") or []:
            if cls.startswith("language-"):
                candidate = cls[len("language-") :].strip().lower()
                if candidate and candidate != "auto" and re.fullmatch(r"[a-z0-9_+-]{1,32}", candidate):
                    lang = candidate
                break

    code_text = _extract_pre_text(tag)
    code_text = code_text.replace("\r\n", "\n").replace("\r", "\n")
    code_text = code_text.replace("\xa0", " ").replace("\u200b", "")
    code_text = code_text.strip("\n")
    if not code_text.strip():
        return ""
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", code_text)), default=0)
    fence = "`" * max(3, max_ticks + 1)
    return f"{fence}{lang}\n{code_text}\n{fence}"


def _direct_table_rows(table: Tag) -> list[Tag]:
    """Return only <tr> rows belonging directly to this table (not nested tables)."""
    rows: list[Tag] = []
    for child in table.children:
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name == "tr":
            rows.append(child)
        elif name in {"thead", "tbody", "tfoot"}:
            rows.extend(
                c for c in child.children if isinstance(c, Tag) and c.name.lower() == "tr"
            )
    return rows


def _render_table(tag: Tag) -> str:
    rows = _direct_table_rows(tag)
    if not rows:
        return ""

    matrix: list[list[str]] = []
    for row in rows:
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        rendered = [
            re.sub(r"\s+", " ", "".join(_render_inline(c) for c in cell.children)).strip()
            for cell in cells
        ]
        if any(rendered):
            matrix.append(rendered)

    if not matrix:
        return ""

    max_cols = max(len(r) for r in matrix)
    if max_cols == 1:
        # OptiSigns uses 1-column tables for TIP / NOTE / IMPORTANT callout boxes
        cells_flat = [r[0] for r in matrix if r[0]]
        if len(cells_flat) >= 2:
            label_clean = re.sub(r"[*_:`]", "", cells_flat[0]).strip()
            if label_clean.lower() in CALLOUT_LABELS:
                first_line = f"> **{label_clean.upper()}:** {cells_flat[1]}"
                extra_lines = [f"> {line}" for line in cells_flat[2:]]
                return "\n".join([first_line, *extra_lines])
        return "\n".join(f"> {line}" for line in cells_flat)

    padded = [r + [""] * (max_cols - len(r)) for r in matrix]
    escaped = [[re.sub(r"(?<!\\)((?:\\\\)*)\|", r"\1\|", cell) for cell in r] for r in padded]
    header = "| " + " | ".join(escaped[0]) + " |"
    separator = "| " + " | ".join(["---"] * max_cols) + " |"
    body_rows = ["| " + " | ".join(r) + " |" for r in escaped[1:]]
    return "\n".join([header, separator, *body_rows])


def _render_list(tag: Tag, depth: int = 0) -> str:
    ordered = tag.name.lower() == "ol"
    indent = "  " * depth
    child_indent = "  " * (depth + 1)
    lines: list[str] = []
    idx = 1

    for item in tag.find_all("li", recursive=False):
        inline_parts: list[str] = []
        nested_blocks: list[tuple[str, str]] = []
        for sub in item.children:
            if isinstance(sub, Tag) and sub.name.lower() in {"ul", "ol"}:
                nested_blocks.append(("list", _render_list(sub, depth + 1)))
            elif isinstance(sub, Tag) and sub.name.lower() == "pre":
                nested_blocks.append(("block", _render_pre(sub)))
            elif isinstance(sub, Tag) and sub.name.lower() == "table":
                nested_blocks.append(("block", _render_table(sub)))
            else:
                inline_parts.append(_render_inline(sub))

        text = re.sub(r"\s+", " ", "".join(inline_parts)).strip()
        prefix = f"{idx}. " if ordered else "- "
        if text:
            lines.append(f"{indent}{prefix}{text}")
            idx += 1
        for kind, block in nested_blocks:
            if not block.strip():
                continue
            if kind == "list":
                lines.append(block)
            else:
                indented = "\n".join(
                    f"{child_indent}{bl}" if bl else "" for bl in block.splitlines()
                )
                lines.append("")
                lines.append(indented)

    return "\n".join(lines)


def _render_blocks(container: Tag) -> list[str]:
    blocks: list[str] = []
    for child in container.children:
        if isinstance(child, IGNORED_STRING_TYPES):
            continue
        if isinstance(child, NavigableString):
            txt = _collapse_inline(str(child)).strip()
            if txt:
                blocks.append(txt)
            continue
        if not isinstance(child, Tag):
            continue

        name = child.name.lower()
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            # Reserve H1 (#) for the article title
            level = max(2, min(6, int(name[1])))
            txt = re.sub(r"\s+", " ", "".join(_render_inline(c) for c in child.children)).strip()
            if txt:
                blocks.append(f"{'#' * level} {txt}")
        elif name == "p":
            txt = "".join(_render_inline(c) for c in child.children)
            txt = re.sub(r"[ \t]+", " ", txt)
            txt = re.sub(r" *\n *", "\n", txt)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
            if txt:
                blocks.append(txt)
        elif name in {"ul", "ol"}:
            rendered = _render_list(child, 0).strip()
            if rendered:
                blocks.append(rendered)
        elif name == "pre":
            rendered = _render_pre(child).strip()
            if rendered:
                blocks.append(rendered)
        elif name == "table":
            rendered = _render_table(child).strip()
            if rendered:
                blocks.append(rendered)
        elif name == "blockquote":
            inner_blocks = _render_blocks(child)
            if inner_blocks:
                quoted = "\n".join(
                    f"> {line}" if line.strip() else ">"
                    for blk in inner_blocks
                    for line in blk.splitlines()
                )
                blocks.append(quoted)
        elif name == "hr":
            blocks.append("---")
        elif name == "iframe":
            norm = _normalize_iframe_url(str(child.get("src") or ""))
            if norm:
                blocks.append(f"[{norm[0]}]({norm[1]})")
        elif name == "img":
            alt = _collapse_inline(str(child.get("alt") or "")).strip()
            if _is_descriptive_alt(alt):
                safe_alt = alt.replace("*", "").replace("[", "(").replace("]", ")")
                blocks.append(f"*[Screenshot: {safe_alt}]*")
        elif name in {"a", "strong", "b", "em", "i", "code"}:
            txt = _render_inline(child).strip()
            if txt:
                blocks.append(txt)
        else:
            blocks.extend(_render_blocks(child))
    return blocks


def _merge_bold_outside_code(line: str) -> str:
    if line.strip() == "****":
        return line
    parts = re.split(r"(`+[^`]*`+)", line)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\*)\*\*\*\*(?!\*)", "", parts[i])
    return "".join(parts)


def _post_normalize_markdown(md: str) -> str:
    """Fix minor adjacent emphasis/screenshot artifacts without touching code fences or spans."""
    lines: list[str] = []
    open_fence_len = 0
    for line in md.splitlines():
        fence_match = re.match(r"^[ \t]*(`{3,})([^`]*)$", line)
        if fence_match:
            ticks_len = len(fence_match.group(1))
            rest = fence_match.group(2).strip()
            if open_fence_len == 0:
                open_fence_len = ticks_len
            elif ticks_len >= open_fence_len and not rest:
                open_fence_len = 0
            lines.append(line)
            continue
        if open_fence_len == 0:
            line = line.replace("]* *[Screenshot:", "]*\n\n*[Screenshot:")
            line = _merge_bold_outside_code(line)
        lines.append(line)

    cleaned = "\n".join(lines)
    # Remove trailing orphan horizontal rules left after stripping Related Articles / footers
    cleaned = re.sub(r"(?:\n+---\s*)+\Z", "", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def html_to_markdown(html: str) -> str:
    """Convert raw Zendesk article HTML into clean, normalized Markdown."""
    soup = BeautifulSoup(html, "lxml")
    _strip_noise(soup)
    root = soup.body or soup
    blocks = _render_blocks(root)
    md = "\n\n".join(b for b in blocks if b.strip())
    return _post_normalize_markdown(md)


def compute_content_hash(
    *, title: str, html_url: str, category: str, section: str, body_markdown: str
) -> str:
    """Compute a deterministic SHA-256 hash of article content (ignoring volatile timestamps)."""
    canonical = json.dumps(
        [title, html_url, category, section, body_markdown],
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def clean_article(raw: RawArticle) -> CleanedArticle:
    """Normalize a RawArticle into a self-contained Markdown document with content hash."""
    clean_title = _collapse_inline(raw.title).strip()
    body_md = html_to_markdown(raw.body_html)
    content_hash = compute_content_hash(
        title=clean_title,
        html_url=raw.html_url,
        category=raw.category,
        section=raw.section,
        body_markdown=body_md,
    )

    frontmatter = "\n".join(
        [
            "---",
            f"article_id: {raw.id}",
            f"title: {json.dumps(clean_title, ensure_ascii=False)}",
            f"url: {json.dumps(raw.html_url, ensure_ascii=False)}",
            f"category: {json.dumps(raw.category, ensure_ascii=False)}",
            f"section: {json.dumps(raw.section, ensure_ascii=False)}",
            f"updated_at: {json.dumps(raw.updated_at, ensure_ascii=False)}",
            "---",
        ]
    )

    markdown = (
        f"{frontmatter}\n\n"
        f"# {clean_title}\n\n"
        f"Article URL: {raw.html_url}\n\n"
        f"{body_md}\n"
    )

    return CleanedArticle(
        id=raw.id,
        title=clean_title,
        slug=raw.slug,
        html_url=raw.html_url,
        updated_at=raw.updated_at,
        category=raw.category,
        section=raw.section,
        markdown=markdown,
        content_hash=content_hash,
        body_markdown=body_md,
    )


def save_markdown(article: CleanedArticle, output_dir: Path) -> Path:
    """Write a cleaned article to `<output_dir>/<slug>.md` as UTF-8 LF with path containment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = (output_dir / f"{article.slug}.md").resolve()
    if not target.is_relative_to(output_dir.resolve()):
        raise ValueError(f"Unsafe article slug escapes output directory: {article.slug!r}")
    target.write_text(article.markdown, encoding="utf-8", newline="\n")
    return target
