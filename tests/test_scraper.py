from scraper import article_to_markdown, fetch_articles, filename_for, html_to_markdown

PAGE = "https://support.optisigns.com/hc/en-us/articles/1-Test"


def test_headings_are_atx_and_body_h1_is_demoted():
    md = html_to_markdown("<h1>Top</h1><h2>Sub</h2><p>text</p>", PAGE)
    assert "## Top" in md
    assert "## Sub" in md
    assert "\n# " not in "\n" + md


def test_code_block_is_fenced_and_verbatim():
    html = '<pre class="wysiwyg-code-block"><code class="language-auto">a  = 1\n<b>not bold</b>\n</code></pre>'
    md = html_to_markdown(html, PAGE)
    assert "```\na  = 1\n" in md
    assert md.count("```") == 2


def test_code_block_language_kept():
    md = html_to_markdown('<pre><code class="language-json">{"a": 1}</code></pre>', PAGE)
    assert '```json\n{"a": 1}\n```' in md


def test_links_made_absolute_and_anchors_unwrapped():
    html = (
        '<p><a href="/hc/en-us/articles/2">rel</a> '
        '<a href="//example.com/x">proto</a> '
        '<a href="https://ext.com/y" target="_blank" rel="noopener">abs</a> '
        '<a href="#section">toc</a><a name="anchor"></a></p>'
    )
    md = html_to_markdown(html, PAGE)
    assert "[rel](https://support.optisigns.com/hc/en-us/articles/2)" in md
    assert "[proto](https://example.com/x)" in md
    assert "[abs](https://ext.com/y)" in md
    assert "toc" in md and "#section" not in md


def test_junk_removed():
    html = (
        "<script>alert(1)</script><style>p{}</style>"
        '<p><span style="color:red"> </span></p><p>&nbsp;</p><hr>'
        '<p><img src="/a.png" alt="mceclip0.png"></p><p>Keep me</p>'
    )
    md = html_to_markdown(html, PAGE)
    assert md == "Keep me\n"


def test_callout_table_becomes_blockquote_but_real_table_stays():
    callout = "<figure><table><tr><td><strong>NOTE</strong></td></tr><tr><td>Be careful.</td></tr></table></figure>"
    md = html_to_markdown(callout, PAGE)
    assert "> **NOTE**" in md and "> Be careful." in md
    grid = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    md = html_to_markdown(grid, PAGE)
    assert "| A | B |" in md and "| 1 | 2 |" in md


def test_video_iframe_becomes_link():
    md = html_to_markdown('<iframe src="//www.youtube-nocookie.com/embed/abc"></iframe>', PAGE)
    assert "[Video](https://www.youtube-nocookie.com/embed/abc)" in md


def test_article_header_and_filename():
    article = {
        "id": 42,
        "title": "How to Add a YouTube Video?",
        "html_url": PAGE,
        "updated_at": "2026-01-02T03:04:05Z",
        "body": "<p>Body</p>",
    }
    md = article_to_markdown(article)
    assert md.startswith(
        "# How to Add a YouTube Video?\n\n"
        f"Article URL: {PAGE}\n"
        "Updated: 2026-01-02T03:04:05Z\n\n"
        "Body\n"
    )
    assert filename_for(article) == "42-how-to-add-a-youtube-video.md"


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, pages):
        self.pages = pages
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        return FakeResponse(self.pages[len(self.urls) - 1])


def test_fetch_follows_pagination_skips_drafts_and_limits():
    pages = [
        {"articles": [{"id": 1}, {"id": 2, "draft": True}], "next_page": "page2"},
        {"articles": [{"id": 3}, {"id": 4}], "next_page": None},
    ]
    assert [a["id"] for a in fetch_articles(FakeSession(pages))] == [1, 3, 4]
    session = FakeSession(pages)
    assert [a["id"] for a in fetch_articles(session, limit=2)] == [1, 3]
    assert session.urls[1] == "page2"
