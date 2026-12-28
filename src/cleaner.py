from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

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
BOILERPLATE_HEADING_RE = re.compile(r"^that['\u2019]s\s+all!?$", re.IGNORECASE)
BOILERPLATE_TEXT_RE = re.compile(
    r"optisigns\s+is\s+the\s+leader\s+in\s+digital\s+signage",
    re.IGNORECASE,
)
NOISE_CLASS_RE = re.compile(
    r"(^|[\s_-])(nav|navbar|sidebar|footer|advert|ads|banner|promo|cookie)($|[\s_-])",
    re.IGNORECASE,
)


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


def _collapse_inline(text: str) -> str:
    return re.sub(r"[ \t\r\n]+", " ", text.replace("\xa0", " "))


def _is_descriptive_alt(alt: str) -> bool:
    alt = alt.strip()
    if len(alt) < 3:
        return False
    if FILENAME_IMG_RE.match(alt) or alt.lower().endswith(
        (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
    ):
        return False
    return True


def _normalize_iframe_url(src: str) -> tuple[str, str] | None:
    src = src.strip()
    if not src:
        return None
    if src.startswith("//"):
        src = "https:" + src
    parsed = urlparse(src)
    host = parsed.netloc.lower()
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        match = re.search(r"/embed/([A-Za-z0-9_-]+)", parsed.path)
        if match:
            return "Embedded Video", f"https://www.youtube.com/watch?v={match.group(1)}"
        return "Embedded Video", src
    if "vimeo.com" in host:
        return "Embedded Video", src
    return "Embedded Media", src


def _strip_noise(soup: BeautifulSoup) -> None:
    # Remove scripts, styles, navigation chrome, and SVG icons
    for tag in soup.find_all(
        ["script", "style", "nav", "aside", "header", "footer", "noscript", "svg"]
    ):
        tag.decompose()

    # Remove ad/nav wrapper blocks identified by class or id
    for tag in list(soup.find_all(["div", "section"])):
        if tag.parent is None:
            continue
        classes = " ".join(tag.get("class") or [])
        tag_id = str(tag.get("id") or "")
        if (classes and NOISE_CLASS_RE.search(classes)) or (
            tag_id and NOISE_CLASS_RE.search(tag_id)
        ):
            tag.decompose()

    # Remove repetitive promotional footer ("That's all! OptiSigns is the leader...")
    for tag in list(soup.find_all(["h2", "h3", "h4", "p"])):
        if tag.parent is None:
            continue
        txt = _collapse_inline(tag.get_text(" ")).strip()
        if BOILERPLATE_HEADING_RE.match(txt):
            nxt = tag.find_next_sibling()
            if nxt is not None and BOILERPLATE_TEXT_RE.search(nxt.get_text(" ")):
                nxt.decompose()
                tag.decompose()
        elif BOILERPLATE_TEXT_RE.search(txt) and len(txt) < 400:
            tag.decompose()


def _wrap_emphasis(raw_inner: str, marker: str) -> str:
    stripped = raw_inner.strip()
    if not stripped:
        return " " if raw_inner else ""
    lead = " " if raw_inner.startswith(" ") else ""
    trail = " " if raw_inner.endswith(" ") else ""
    # Avoid turning asterisk-only tags (e.g. <strong>*</strong>) into broken *****
    if set(stripped) <= {"*"}:
        return f"{lead}{stripped}{trail}"
    if stripped.startswith(marker) and stripped.endswith(marker):
        return f"{lead}{stripped}{trail}"
    return f"{lead}{marker}{stripped}{marker}{trail}"


def _render_inline(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return _collapse_inline(str(node))
    if not isinstance(node, Tag):
        return ""

    name = node.name.lower()
    if name == "br":
        return "\n"
    if name == "img":
        alt = _collapse_inline(str(node.get("alt") or "")).strip()
        return f" *[Screenshot: {alt}]* " if _is_descriptive_alt(alt) else ""
    if name == "code" and (not node.parent or node.parent.name != "pre"):
        txt = node.get_text().strip()
        if not txt:
            return ""
        tick = "``" if "`" in txt else "`"
        return f"{tick}{txt}{tick}"
    if name == "a":
        href = html_lib.unescape(str(node.get("href") or "").strip())
        inner = "".join(_render_inline(c) for c in node.children).strip()
        if not href:
            return inner
        if not inner:
            return ""
        return f"[{inner}]({href})"
    if name in {"strong", "b"}:
        raw_inner = "".join(_render_inline(c) for c in node.children)
        return _wrap_emphasis(raw_inner, "**")
    if name in {"em", "i"}:
        raw_inner = "".join(_render_inline(c) for c in node.children)
        return _wrap_emphasis(raw_inner, "*")
    if name == "iframe":
        norm = _normalize_iframe_url(str(node.get("src") or ""))
        return f"[{norm[0]}]({norm[1]})" if norm else ""

    return "".join(_render_inline(c) for c in node.children)


def _render_pre(tag: Tag) -> str:
    code_tag = tag.find("code")
    lang = ""
    if code_tag:
        for cls in code_tag.get("class") or []:
            if cls.startswith("language-"):
                candidate = cls[len("language-") :].strip().lower()
                if candidate and candidate != "auto":
                    lang = candidate
                break
        code_text = code_tag.get_text()
    else:
        code_text = tag.get_text()

    code_text = code_text.strip("\r\n")
    if not code_text.strip():
        return ""
    fence = "````" if "```" in code_text else "```"
    return f"{fence}{lang}\n{code_text}\n{fence}"


def _render_table(tag: Tag) -> str:
    rows = tag.find_all("tr")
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
    escaped = [[cell.replace("|", "\\|") for cell in r] for r in padded]
    header = "| " + " | ".join(escaped[0]) + " |"
    separator = "| " + " | ".join(["---"] * max_cols) + " |"
    body_rows = ["| " + " | ".join(r) + " |" for r in escaped[1:]]
    return "\n".join([header, separator, *body_rows])


def _render_list(tag: Tag, depth: int = 0) -> str:
    ordered = tag.name.lower() == "ol"
    indent = "  " * depth
    lines: list[str] = []
    idx = 1

    for item in tag.find_all("li", recursive=False):
        inline_parts: list[str] = []
        nested_blocks: list[str] = []
        for sub in item.children:
            if isinstance(sub, Tag) and sub.name.lower() in {"ul", "ol"}:
                nested_blocks.append(_render_list(sub, depth + 1))
            elif isinstance(sub, Tag) and sub.name.lower() == "pre":
                nested_blocks.append(_render_pre(sub))
            elif isinstance(sub, Tag) and sub.name.lower() == "table":
                nested_blocks.append(_render_table(sub))
            else:
                inline_parts.append(_render_inline(sub))

        text = re.sub(r"\s+", " ", "".join(inline_parts)).strip()
        prefix = f"{idx}. " if ordered else "- "
        if text:
            lines.append(f"{indent}{prefix}{text}")
            idx += 1
        for block in nested_blocks:
            if block.strip():
                lines.append(block)

    return "\n".join(lines)


def _render_blocks(container: Tag) -> list[str]:
    blocks: list[str] = []
    for child in container.children:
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
                blocks.append(f"*[Screenshot: {alt}]*")
        else:
            blocks.extend(_render_blocks(child))
    return blocks


def _post_normalize_markdown(md: str) -> str:
    """Fix minor adjacent emphasis/screenshot formatting artifacts outside code fences."""
    lines: list[str] = []
    in_code = False
    for line in md.splitlines():
        if re.match(r"^`{3,}", line):
            in_code = not in_code
            lines.append(line)
            continue
        if not in_code:
            line = line.replace("]* *[Screenshot:", "]*\n\n*[Screenshot:")
            line = line.replace("]**[Screenshot:", "]*\n\n*[Screenshot:")
            if line.strip() != "****":
                line = re.sub(r"(?<!\*)\*\*\*\*(?!\*)", "", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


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
    canonical = "\n".join([title, html_url, category, section, body_markdown])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def clean_article(raw: RawArticle) -> CleanedArticle:
    """Normalize a RawArticle into a self-contained Markdown document with content hash."""
    body_md = html_to_markdown(raw.body_html)
    content_hash = compute_content_hash(
        title=raw.title,
        html_url=raw.html_url,
        category=raw.category,
        section=raw.section,
        body_markdown=body_md,
    )

    frontmatter = "\n".join(
        [
            "---",
            f"article_id: {raw.id}",
            f"title: {json.dumps(raw.title)}",
            f"url: {json.dumps(raw.html_url)}",
            f"category: {json.dumps(raw.category)}",
            f"section: {json.dumps(raw.section)}",
            f"updated_at: {json.dumps(raw.updated_at)}",
            "---",
        ]
    )

    markdown = (
        f"{frontmatter}\n\n"
        f"# {raw.title}\n\n"
        f"Article URL: {raw.html_url}\n\n"
        f"{body_md}\n"
    )

    return CleanedArticle(
        id=raw.id,
        title=raw.title,
        slug=raw.slug,
        html_url=raw.html_url,
        updated_at=raw.updated_at,
        category=raw.category,
        section=raw.section,
        markdown=markdown,
        content_hash=content_hash,
    )


def save_markdown(article: CleanedArticle, output_dir: Path) -> Path:
    """Write a cleaned article to `<output_dir>/<slug>.md` as UTF-8."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{article.slug}.md"
    path.write_text(article.markdown, encoding="utf-8")
    return path
