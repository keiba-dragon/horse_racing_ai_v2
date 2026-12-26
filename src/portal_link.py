"""
portal_link.py - 公開ページの左上に置く「← ポータル」のリンク。

docs/ に置くページを作るスクリプトは、 <body> の直後に PORTAL_LINK を入れる。
ページごとにCSSが違うので、見た目はこの1行の中だけで決める。
新聞は docs/ の外(PCやGoogle Drive)にも写されるので、リンク先は絶対URLにしている。

すでに docs/ にあるページへ入れる時(もう入っているページや、左上に自前のリンクがあるページは変えない):
    python src/portal_link.py
"""
import glob
import os
import re

PORTAL_URL = 'https://keiba-dragon.github.io/horse_racing_ai_v2/portal.html'
PORTAL_LINK = (f'<div class="to-portal" style="text-align:left"><a href="{PORTAL_URL}" '
               'style="display:inline-block;margin:8px;padding:6px 14px;border-radius:999px;border:1px solid rgba(255,255,255,.35);'
               'background:#1a1a2e;color:#fff;font:700 14px/1.5 sans-serif;text-decoration:none">← ポータル</a></div>')


def add_portal_link(html: str) -> str:
    """<body> の直後にリンクを入れる。すでにポータルへのリンクがあれば何もしない"""
    if 'portal.html"' in html:
        return html
    return re.sub(r'<body[^>]*>', lambda m: m.group(0) + '\n' + PORTAL_LINK, html, count=1)


def main():
    docs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')
    n = 0
    for path in sorted(glob.glob(os.path.join(docs, '*.html'))):
        if os.path.basename(path) == 'portal.html':
            continue
        with open(path, encoding='utf-8', newline='') as f:
            old = f.read()
        new = add_portal_link(old)
        if new != old:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(new)
            n += 1
    print(f'{n}ページにポータルへのリンクを追加')


if __name__ == '__main__':
    main()
