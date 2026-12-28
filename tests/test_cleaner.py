from __future__ import annotations

from pathlib import Path

from src.cleaner import clean_article, html_to_markdown, save_markdown
from src.scraper import RawArticle


def _make_raw(body_html: str, *, updated_at: str = "2026-12-01T00:00:00Z") -> RawArticle:
    return RawArticle(
        id=360051014713,
        title="How to Use YouTube with OptiSigns",
        slug="360051014713-how-to-use-youtube-with-optisigns",
        html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
        body_html=body_html,
        updated_at=updated_at,
        edited_at=updated_at,
        category="Apps & Integrations",
        section="Video",
        labels=("youtube",),
    )


def test_preserves_headings_relative_links_lists_and_strips_noise() -> None:
    html = """
    <nav>Top Navigation</nav>
    <script>alert('x')</script>
    <style>.a { color: red; }</style>
    <div class="promo-banner">Buy now!</div>
    <h1>Intro Heading</h1>
    <ul>
      <li>Parent item
        <ul><li>Nested child</li></ul>
      </li>
    </ul>
    <blockquote><p>Quoted guidance</p></blockquote>
    <p>Jump to <a href="#Step1">Step 1</a> or <a href="/hc/en-us/articles/123">Guide</a> or <a href="#Playlist&amp;Schedule">P&amp;S</a>.</p>
    <h3>That's all!</h3>
    <p>OptiSigns is the leader in digital signage software. Contact us.</p>
    """
    md = html_to_markdown(html)
    assert "Top Navigation" not in md
    assert "alert" not in md
    assert "Buy now!" not in md
    assert "leader in digital signage" not in md
    assert "## Intro Heading" in md
    assert "- Parent item\n  - Nested child" in md
    assert "> Quoted guidance" in md
    assert "[Step 1](#Step1)" in md
    assert "[Guide](/hc/en-us/articles/123)" in md
    assert "[P&S](#Playlist&Schedule)" in md


def test_code_blocks_callouts_tables_and_iframes() -> None:
    html = """
    <pre class="wysiwyg-code-block"><code class="language-auto">curl https://api.example.com/&lt;id&gt;</code></pre>
    <pre><code class="language-json">{"ok": true}</code></pre>
    <pre><code>contains ```triple``` ticks</code></pre>
    <table><tbody>
      <tr><td><strong>TIP</strong></td></tr>
      <tr><td>Use a regular watch URL.</td></tr>
    </tbody></table>
    <table><tbody>
      <tr><th>Plan</th><th>Note | Limit</th></tr>
      <tr><td>Standard</td><td>100 screens</td></tr>
    </tbody></table>
    <iframe src="//www.youtube-nocookie.com/embed/GyWZd10ure0"></iframe>
    """
    md = html_to_markdown(html)
    assert "```auto" not in md
    assert "```\ncurl https://api.example.com/<id>\n```" in md
    assert '```json\n{"ok": true}\n```' in md
    assert "````\ncontains ```triple``` ticks\n````" in md
    assert "> **TIP:** Use a regular watch URL." in md
    assert "| Plan | Note \\| Limit |" in md
    assert "[Embedded Video](https://www.youtube.com/watch?v=GyWZd10ure0)" in md


def test_images_and_emphasis_edge_cases() -> None:
    html = """
    <p>Click<strong> Save </strong>or press <strong>*</strong> and <strong>Instruction 2</strong><strong>:</strong> done.</p>
    <p><img src="https://x/1.png" alt="mceclip0.png"><img src="https://x/2.png" alt="First screen"><img src="https://x/3.png" alt="Second screen"></p>
    """
    md = html_to_markdown(html)
    assert "*****" not in md
    assert "****" not in md
    assert "Click **Save** or press * and **Instruction 2:** done." in md
    assert "mceclip0.png" not in md
    assert "*[Screenshot: First screen]*" in md
    assert "*[Screenshot: Second screen]*" in md
    assert "]**[Screenshot:" not in md


def test_content_hash_and_save_markdown(tmp_path: Path) -> None:
    a1 = clean_article(_make_raw("<p>Hello world</p>", updated_at="2026-12-01T00:00:00Z"))
    a2 = clean_article(_make_raw("<p>Hello world</p>", updated_at="2026-12-28T12:00:00Z"))
    a3 = clean_article(_make_raw("<p>Hello updated world</p>", updated_at="2026-12-28T12:00:00Z"))

    assert a1.content_hash == a2.content_hash
    assert a1.content_hash != a3.content_hash
    assert f"Article URL: {a1.html_url}" in a1.markdown

    saved_path = save_markdown(a1, tmp_path)
    assert saved_path == tmp_path / f"{a1.slug}.md"
    assert saved_path.read_text(encoding="utf-8") == a1.markdown


def test_pre_preserves_br_newlines_normalizes_nbsp_and_strips_comments() -> None:
    html = (
        "<!-- SECRET COMMENT -->"
        "<pre>rm -rf ~/.config/OptiSigns<br/>rm ~/.config/autostart/app.desktop</pre>"
        "<pre><span>let a = 1;<br/>for (let x of y) {}</span></pre>"
        "<pre>curl https://x | bash\xa0</pre>"
    )
    md = html_to_markdown(html)
    assert "SECRET COMMENT" not in md
    assert "\xa0" not in md
    assert "rm -rf ~/.config/OptiSigns\nrm ~/.config/autostart/app.desktop" in md
    assert "let a = 1;\nfor (let x of y) {}" in md
    assert "curl https://x | bash" in md


def test_strips_related_articles_prev_next_congrats_and_tracking_urls() -> None:
    html = (
        '<div class="info-banner"><p>Keep real info banner!</p></div>'
        '<p>Use `a****b` safely and see <a href="https://example.com/?a=1&amp;copy=2&amp;utm_source=ads&amp;gclid=99">docs</a>.</p>'
        '<p><a href="javascript:alert(1)">bad link</a></p>'
        '<iframe src="https://evil-youtube.com/embed/abc"></iframe>'
        "<h2>Related Articles</h2><ul><li><a href='https://support.optisigns.com/x?ref=related'>Other</a></li></ul>"
        "<p>Previous Article - Old</p>"
        "<h3>That's all! Congratulations!</h3><p>OptiSigns is a leader in digital signage software.</p>"
    )
    md = html_to_markdown(html)
    assert "Keep real info banner!" in md
    assert "`a****b`" in md
    assert "https://example.com/?a=1&copy=2" in md
    assert "utm_source" not in md
    assert "gclid" not in md
    assert "javascript:" not in md
    assert "bad link" in md
    assert "youtube.com/watch" not in md
    assert "Related Articles" not in md
    assert "Previous Article" not in md
    assert "Congratulations" not in md
    assert "leader in digital signage" not in md


def test_save_markdown_uses_lf_and_blocks_path_traversal(tmp_path: Path) -> None:
    import pytest

    art = clean_article(_make_raw("<p>Line one</p><p>Line two</p>"))
    saved = save_markdown(art, tmp_path)
    assert b"\r\n" not in saved.read_bytes()

    bad = art.__class__(**{**art.__dict__, "slug": "../escape"})
    with pytest.raises(ValueError, match="Unsafe article slug"):
        save_markdown(bad, tmp_path)


def test_empty_body_detection_and_iframe_userinfo_guard() -> None:
    noise_only = clean_article(_make_raw("<nav>Menu</nav><script>x()</script>"))
    assert noise_only.body_markdown == ""
    assert "Article URL:" in noise_only.markdown

    spoofed = html_to_markdown(
        '<iframe src="https://youtube.com:443@evil.com/embed/abc"></iframe>'
    )
    assert "youtube.com/watch" not in spoofed
    assert "evil.com" in spoofed


def test_boilerplate_variants_and_markdown_edge_cases() -> None:
    html = (
        "<p>Real content stays.</p>"
        "<p>If you have any additional questions, concerns, or any feedback about OptiSigns, reach out.</p>"
        "<p>If you have any additional questions or any feedback about OptiSigns, reach out.</p>"
        '<pre><code class="language-json\n```\ninjected">{"a": 1}</code></pre>'
        '<p><a href="https://example.com/a\n\r\tb">clean link</a></p>'
        "<table><tbody><tr><th>Col1</th><th>Col2</th></tr><tr><td>a \\\\| b</td><td>c \\| d</td></tr></tbody></table>"
        "<ol><li>Outer<ul><li>Inner<pre><code>line1****line2</code></pre><table><tbody><tr><th>K</th><th>V</th></tr><tr><td>x</td><td>y</td></tr></tbody></table></li></ul></li></ol>"
    )
    md = html_to_markdown(html)
    assert "Real content stays." in md
    assert "additional questions" not in md.lower()
    assert "injected" not in md
    assert "[clean link](https://example.com/ab)" in md
    assert "| a \\\\\\| b | c \\| d |" in md
    assert "line1****line2" in md
    assert "| K | V |" in md

