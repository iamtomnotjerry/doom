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
