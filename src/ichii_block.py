"""
ichii_block.py - 予想結果の一覧(docs/reports.html)の上に出す「1位の馬の成績」の表の置き場所。

表の中身は src/make_bet_reports.py が書く。一覧は make_result_report.py と make_monthly_report.py が
ページごと作り直すので、書く前に keep() を通し、今のページにある表を新しいページへ引き継ぐ。
"""
import os
import re

START = '<!-- 1位の馬の成績: src/make_bet_reports.py が書く -->'
END = '<!-- /1位の馬の成績 -->'
BLOCK = re.compile(r'<!-- 1位の馬の成績: .*?' + re.escape(END), re.S)


def put(html: str, block: str) -> str:
    """表を入れる。もうあれば入れ替え、無ければページの見出し(h1)のすぐ下に足す"""
    if BLOCK.search(html):
        return BLOCK.sub(lambda _: block, html, count=1)
    new, n = re.subn(r'</h1>', lambda m: m.group(0) + '\n' + block, html, count=1)
    if not n:
        raise ValueError('見出し(h1)が無いので「1位の馬の成績」を入れられない')
    return new


def keep(path: str, html: str) -> str:
    """path の今のページに表があれば、これから書く html に引き継ぐ"""
    if not os.path.exists(path):
        return html
    with open(path, encoding='utf-8') as f:
        m = BLOCK.search(f.read())
    return put(html, m.group(0)) if m else html
