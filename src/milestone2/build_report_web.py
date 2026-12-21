"""Build the web version of the Milestone 2 report: one page with a side menu.

It reads report/milestone2/milestone2_report.html (the printable report), so any edit made
there also appears here after running:

    python -m src.milestone2.build_report_web
"""
import html
import re

from src import config

REPORT = config.ROOT / "report" / "milestone2"
SOURCE = REPORT / "milestone2_report.html"
OUTPUT = REPORT / "milestone2_report_web.html"
TESTER = "../../dashboard/pet_tester/index.html"  # image testing page, relative to OUTPUT

STYLE = """
*{box-sizing:border-box}
:root{--ink:#1c2733;--soft:#5b6876;--line:#dde3ea;--blue:#1f5a99;--tint:#eaf1f9;--side:300px}
html{scroll-behavior:smooth;scroll-padding-top:24px}
body{margin:0;background:#f3f5f8;color:var(--ink);font:16px/1.65 'Segoe UI',Inter,Arial,sans-serif}
a{color:var(--blue);overflow-wrap:anywhere}
:focus-visible{outline:2px solid var(--blue);outline-offset:2px}

#menu{position:fixed;inset:0 auto 0 0;width:var(--side);background:#fff;border-right:1px solid var(--line);
  display:flex;flex-direction:column;z-index:20}
#menu header{padding:18px 20px 12px;border-bottom:1px solid var(--line)}
#menu header a{display:block;color:var(--ink);text-decoration:none;font-weight:700;line-height:1.35}
#menu header span{display:block;color:var(--soft);font-size:13px;font-weight:400}
#menu header a.test,.test.float{display:block;padding:10px 14px;border-radius:6px;background:var(--blue);color:#fff;
  font-weight:600;text-align:center;text-decoration:none}
#menu header a.test{margin-top:12px}
.test:hover{filter:brightness(1.12)}
.test.float{display:none}
#find{width:100%;margin-top:12px;padding:8px 10px;font:inherit;font-size:14px;border:1px solid var(--line);
  border-radius:6px;background:#f8fafc;color:var(--ink)}
#menu nav{overflow-y:auto;padding:10px 10px 30px;flex:1;scrollbar-width:thin}
#menu nav a{display:block;padding:5px 10px;border-radius:6px;color:var(--ink);text-decoration:none;font-size:14px;line-height:1.4}
#menu nav a.l2{font-weight:600;margin-top:4px}
#menu nav a.l3{padding-left:24px;color:var(--soft);font-size:13.5px}
#menu nav a:hover{background:#f1f4f8}
#menu nav a.on{background:var(--tint);color:var(--blue)}
#menu details{margin-top:12px;border-top:1px solid var(--line);padding-top:8px}
#menu summary{cursor:pointer;padding:5px 10px;font-size:14px;font-weight:600}
#menu details a{font-size:13px;color:var(--soft)}
#none{padding:10px;color:var(--soft);font-size:14px}
[hidden]{display:none!important}

main{margin-left:var(--side);padding:32px 32px 80px}
article{max-width:940px;margin:0 auto;background:#fff;border:1px solid var(--line);border-radius:10px;padding:44px 56px 60px}
.cover{display:flex;gap:28px;align-items:center;padding-bottom:28px;border-bottom:1px solid var(--line)}
.cover img{width:150px;flex:none}
.cover .course{color:var(--soft)}
.cover .title{font-size:27px;font-weight:700;line-height:1.25;margin:4px 0 6px}
.cover .sub,.cover .date{color:var(--soft);font-size:14.5px}
.cover .names{font-size:14.5px;margin:12px 0}
h2{font-size:25px;line-height:1.3;margin:56px 0 14px;padding-bottom:8px;border-bottom:2px solid var(--tint)}
h3{font-size:18.5px;line-height:1.35;margin:34px 0 10px}
section.summary h2{margin-top:32px}
p{margin:0 0 14px}
ul,ol{margin:0 0 16px;padding-left:24px} li{margin:6px 0}
code{font-family:Consolas,'DejaVu Sans Mono',monospace;font-size:.87em;background:#f1f4f8;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
.scroll{overflow-x:auto;margin:18px 0 6px}
table{border-collapse:collapse;margin:0 auto;font-size:14px;line-height:1.4;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:7px 11px;text-align:center}
th{background:var(--tint);font-weight:600}
th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#f8fafc}
.contrib td{text-align:left;vertical-align:top;font-size:13px}
.contrib .together{margin:14px 0;padding:12px 16px;background:#f8fafc;border:1px solid var(--line);border-radius:6px;font-size:14.5px}
.cap{color:var(--soft);font-size:14px;font-style:italic;text-align:center;margin:8px auto 26px;max-width:760px}
figure{margin:26px 0 0;text-align:center}
figure img{max-width:100%;height:auto;cursor:zoom-in}
:target{background:#fff6d6}

#open{display:none}
#zoom{border:0;padding:0;background:none;width:100vw;height:100vh;max-width:none;max-height:none;overflow:auto}
#zoom::backdrop{background:rgba(15,22,30,.88)}
#zoom img{display:block;margin:auto;min-height:0;max-width:96vw;max-height:96vh;background:#fff;cursor:zoom-out;position:absolute;inset:0}

@media (max-width:960px){
  #menu{transform:translateX(-100%);visibility:hidden;transition:transform .2s,visibility .2s;width:min(320px,86vw)}
  body.menu #menu{transform:none;visibility:visible;box-shadow:0 0 0 100vmax rgba(15,22,30,.4)}
  #open{display:block;position:fixed;right:16px;bottom:16px;z-index:10;padding:11px 18px;font:inherit;font-weight:600;
    color:#fff;background:var(--blue);border:0;border-radius:24px;cursor:pointer}
  .test.float{display:block;position:fixed;left:16px;bottom:16px;z-index:10;padding:11px 18px;border-radius:24px}
  main{margin-left:0;padding:0}
  article{border:0;border-radius:0;padding:24px 18px 90px}
  .cover{flex-direction:column;align-items:flex-start}
  .cover .title{font-size:23px}
}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}#menu{transition:none!important}}
@media print{#menu,#open,.test{display:none!important}main{margin:0;padding:0}article{border:0;padding:0;max-width:none}
  .scroll{overflow:visible}figure,tr{break-inside:avoid}}
"""

SCRIPT = """
const menu = document.getElementById('menu'), links = [...menu.querySelectorAll('nav a')];
const article = document.querySelector('article');

// Turn "Table 3", "Figure 2" and "[4]" in the text into links.
const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT), nodes = [];
while (walker.nextNode()) {
  if (!walker.currentNode.parentElement.closest('a,h2,h3,code,.cap,.cover')) nodes.push(walker.currentNode);
}
for (const node of nodes) {
  const parts = node.data.split(/((?:Table|Figure) \\d+(?![.\\d])|\\[\\d+\\])/);
  if (parts.length < 2) continue;
  node.replaceWith(...parts.map(text => {
    const m = text.match(/^(?:(Table|Figure) |\\[)(\\d+)\\]?$/);
    const id = m && ({Table: 'tab', Figure: 'fig'}[m[1]] || 'ref') + m[2];
    if (!m || !document.getElementById(id)) return text;
    const a = document.createElement('a');
    a.href = '#' + id; a.textContent = text;
    return a;
  }));
}

// Highlight the section being read.
const heads = [...article.querySelectorAll('h2,h3')];
let current = null;
function keepVisible(a) {
  const list = a.closest('nav'), box = list.getBoundingClientRect(), item = a.getBoundingClientRect();
  if (item.top < box.top) list.scrollTop -= box.top - item.top + 40;
  if (item.bottom > box.bottom) list.scrollTop += item.bottom - box.bottom + 40;
}
function mark() {
  let head = heads[0];
  for (const h of heads) if (h.getBoundingClientRect().top < 60) head = h;
  if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) head = heads[heads.length - 1];
  if (head === current) return;
  current = head;
  for (const a of links) {
    const on = a.hash === '#' + head.id;
    a.classList.toggle('on', on);
    if (on) { a.setAttribute('aria-current', 'true'); keepVisible(a); }
    else a.removeAttribute('aria-current');
  }
}
addEventListener('scroll', mark, {passive: true});
addEventListener('resize', mark);
mark();

// Filter the menu.
const lists = [...menu.querySelectorAll('details')];
document.getElementById('find').addEventListener('input', e => {
  const q = e.target.value.trim().toLowerCase();
  for (const a of links) a.hidden = !a.textContent.toLowerCase().includes(q);
  for (const d of lists) { d.hidden = ![...d.querySelectorAll('a')].some(a => !a.hidden); d.open = !!q; }
  document.getElementById('none').hidden = links.some(a => !a.hidden);
});

// Menu button on small screens.
const button = document.getElementById('open');
const show = on => { document.body.classList.toggle('menu', on); button.setAttribute('aria-expanded', on); };
button.addEventListener('click', e => { e.stopPropagation(); show(true); });
document.addEventListener('click', e => { if (!menu.contains(e.target) || e.target.closest('a')) show(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') show(false); });

// Click a figure to enlarge it.
const zoom = document.getElementById('zoom');
article.addEventListener('click', e => {
  if (!e.target.matches('figure img')) return;
  zoom.firstElementChild.src = e.target.src;
  zoom.firstElementChild.alt = e.target.alt;
  zoom.showModal();
});
zoom.addEventListener('click', () => zoom.close());
"""


def plain(fragment):
    """Text of an HTML fragment without its tags."""
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def link(target, text, css=""):
    return f'<a class="{css}" href="#{target}">{html.escape(text)}</a>'


def number_headings(body):
    """Give every h2/h3 its own id and return the new body with the menu links."""
    links = []

    def replace(match):
        level, inner = match.group(1), match.group(2)
        target = f"s{len(links) + 1}"
        links.append(link(target, plain(inner), f"l{level}"))
        return f'<h{level} id="{target}">{inner}</h{level}>'

    body = re.sub(r"<h([23])\b[^>]*>(.*?)</h\1>", replace, body, flags=re.S)
    return body, links


def number_references(body):
    """Give the items of the References list the ids ref1, ref2, ..."""
    start = body.index("References</h2>")
    end = body.index("</ol>", start)
    items = body[start:end].split("<li>")
    numbered = items[0] + "".join(f'<li id="ref{i}">{item}' for i, item in enumerate(items[1:], 1))
    return body[:start] + numbered + body[end:]


def caption_links(body, prefix):
    captions = re.findall(rf'<div class="cap" id="({prefix}\d+)">(.*?)</div>', body, flags=re.S)
    return [link(target, plain(text)) for target, text in captions]


def build_web_report():
    source = SOURCE.read_text(encoding="utf-8")
    body = re.search(r"<body>(.*)</body>", source, flags=re.S).group(1)

    # The side menu replaces the printed contents pages.
    body = re.sub(r"<section class=['\"]toc['\"]>.*?</section>", "", body, flags=re.S)
    body, sections = number_headings(body)
    body = number_references(body)
    figures, tables = caption_links(body, "fig"), caption_links(body, "tab")

    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    # Group the cover text so that the logo can sit beside it.
    body = re.sub(r'(<section class="cover"><img[^>]*>)(.*?)</section>', r'\1<div id="top">\2</div></section>',
                  body, count=1, flags=re.S)
    body = body.replace('assets/asu_logo.png" alt=""', 'assets/asu_logo.png" alt="Ain Shams University Faculty of Engineering"')

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSE480 Milestone 2 Report</title><style>{STYLE}</style></head><body>
<aside id="menu">
<header><a href="#top">Milestone 2 Report<span>CSE480 Machine Vision, Team 29</span></a>
<a class="test" href="{TESTER}">Test an image</a>
<input id="find" type="search" placeholder="Find a section, figure or table" aria-label="Find a section, figure or table"></header>
<nav aria-label="Report contents">
{chr(10).join(sections)}
<details><summary>Figures ({len(figures)})</summary>
{chr(10).join(figures)}
</details>
<details><summary>Tables ({len(tables)})</summary>
{chr(10).join(tables)}
</details>
<div id="none" hidden>Nothing matches.</div>
</nav></aside>
<a class="test float" href="{TESTER}">Test an image</a>
<button id="open" type="button" aria-controls="menu" aria-expanded="false">Contents</button>
<main><article>
{body}
</article></main>
<dialog id="zoom" aria-label="Enlarged figure"><img alt=""></dialog>
<script>{SCRIPT}</script>
</body></html>
"""
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"{OUTPUT.name}: {len(sections)} sections, {len(figures)} figures, {len(tables)} tables")


if __name__ == "__main__":
    build_web_report()
