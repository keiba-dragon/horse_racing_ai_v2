"""
ichii_block.py - 押すと内訳が開く成績の表と、予想結果の一覧(docs/reports.html)の上に出す「実際の結果」の表。

- 予想結果 = 新聞に載せ始めた12/19からの実際の結果。数字は通算ダッシュボード(docs/result_v13.html)から写す。
  一覧は make_result_report.py と make_monthly_report.py がページごと作り直すので、書く前に keep() を通す。
  そのたびに表も新しくなる。
- モデルレポート(docs/index.html) = 過去データの成績。PAST_START〜PAST_END の間を src/make_bet_reports.py が書く。
"""
import os
import re

START = '<!-- 1位の馬の成績: src/ichii_block.py が書く -->'
END = '<!-- /1位の馬の成績 -->'
BLOCK = re.compile(r'<!-- 1位の馬の成績: .*?' + re.escape(END), re.S)
PAST_START = '<!-- 過去データの成績: src/make_bet_reports.py が書く -->'
PAST_END = '<!-- /過去データの成績 -->'
PAST = re.compile(re.escape(PAST_START) + '.*?' + re.escape(PAST_END), re.S)

TREE_CSS = """.tr{background:var(--bg);border:1px solid var(--ln);border-radius:12px;padding:0 8px;margin:0 0 12px;font-size:13.5px;font-variant-numeric:tabular-nums}
.tr .tq{display:grid;grid-template-columns:minmax(0,1fr) 43px 42px 47px 47px;gap:4px;align-items:center;min-height:48px;padding:7px 0;line-height:1.4}
.tr.k3 .tq{grid-template-columns:minmax(0,1fr) 52px 60px 60px}.tr.k3 .tq b{font-size:14.5px}.tr.k3 .th b{font-size:12px}
.tr.k4 .tq{grid-template-columns:minmax(0,1fr) 36px 40px 46px 46px;gap:5px}.tr.k4 .tq b{font-size:12px;white-space:nowrap}.tr.k4 .th b{font-size:10.5px}.tr .tz>p+*,.tr .tz>*+p{border-top:1px solid var(--ln)}
.tr .tq b{text-align:right;font-weight:400;font-size:12.5px;white-space:nowrap}.tr small{display:block;color:var(--mu);font-size:12px}.tr .th{min-height:0;font-size:12px;color:var(--mu)}
.tr>details,.tr>.tq:not(.th),.tz>details+*,.tz>.tq+*{border-top:1px solid var(--ln)}
.tr summary{cursor:pointer;list-style:none;touch-action:manipulation}.tr summary::-webkit-details-marker{display:none}
.tr .tq>span{position:relative;padding-left:15px}.tr summary>span{color:var(--ac);font-weight:700}
.tr summary>span::before{content:'';position:absolute;left:1px;top:.45em;width:6px;height:6px;border-right:2px solid var(--ac);border-bottom:2px solid var(--ac);transform:rotate(-45deg)}
.tr details[open]>summary>span::before{transform:rotate(45deg)}
.tr .tz{border-top:1px solid var(--ln);background:var(--so);margin:0 -8px;padding:0 8px}.tr .tz .tq>span{padding-left:25px}.tr .tz summary>span::before{left:11px}
.tr .tz .tz{background:var(--sf)}.tr .tz .tz .tq>span{padding-left:35px}.tr .tz .tz summary>span::before{left:21px}.tr .tz p{margin:0;padding:8px 0 10px 35px;font-size:13px}
"""


def tree(head, nodes, cls=""):
    """押すとその中の内訳が開く表。node = (名前, 数字の並び, 中身)。中身は node と説明の文を並べたリストか、説明の文か、None。"""
    def cells(name, vals):
        return f"<span>{name}</span>" + "".join(f"<b>{v}</b>" for v in vals)

    def row(name, vals, sub=None):
        if not sub:
            return f'<div class="tq">{cells(name, vals)}</div>'
        inside = "".join(f"<p>{n}</p>" if isinstance(n, str) else row(*n) for n in ([sub] if isinstance(sub, str) else sub))
        return f'<details><summary class="tq">{cells(name, vals)}</summary><div class="tz">{inside}</div></details>'
    return f'<div class="tr{cls}"><div class="tq th">{cells(head[0], head[1:])}</div>' + "".join(row(*n) for n in nodes) + "</div>"


def hit(roi, rate):
    return f"{roi}<small>{rate}</small>"


def _row(box: str, name: str):
    """通算ダッシュボードの「全体の回収率」から1行分を (件数, 単勝, 複勝) で取り出す。H110 など複勝だけの行は単勝が「–」"""
    m = re.search(r'<div><b>' + name + r'</b><small>\D*(\d+)レース</small></div>(.*?)(?=<div><b>|$)', box, re.S)
    if not m:
        raise ValueError(f'通算ダッシュボードに「{name}」の行が無い')
    v = [hit(f'{a}%', f'{b}%') for a, b in
         re.findall(r'<span class="v">(\d+)<i>%</i></span><span class="hr">的中(\d+)%</span>', m.group(2))]
    if not v and '10レースから表示' not in m.group(2):
        raise ValueError(f'通算ダッシュボードの「{name}」の数字が読めない')
    return [m.group(1)] + ['–'] * (2 - len(v)) + v


def result_block(docs: str) -> str:
    """実際の結果の表。通算ダッシュボードの数字をそのまま使う"""
    with open(os.path.join(docs, 'result_v13.html'), encoding='utf-8') as f:
        html = f.read()
    box = re.search(r'<div class="rt">(.*?)</div><p class="note">', html, re.S)
    days = re.search(r'<p class="sub">(.*?)</p>', html)
    if not box or not days:
        raise ValueError('通算ダッシュボードの「全体の回収率」が見つからない')
    box = box.group(1)
    # V13.1 に切り替わった日の一文は、通算ダッシュボードの文をそのまま写す(V13.1 を実際に使った日が入るまでは無い)
    m = re.search(r'Vは、[^<>。]*V13\.1[^<>。]*。', html)
    v131 = m.group(0) if m else ''
    both = _row(box, '両方1位')
    gap = ('Wの差が<br>10%以上', _row(box, 'Wの差が<wbr>10%以上'),
           'Wの1位の数字が2位より10以上、4位より15以上高い馬です。回収率は、10レースたまってから出します。')
    table = tree(['', '件数', '単勝', '複勝'], [
        ('Vの1位', _row(box, 'Vの1位'), [('Wも1位', both, [gap])]),
        ('Wの1位', _row(box, 'Wの1位'), [('Vも1位', both, [gap])]),
        ('1番人気', _row(box, '1番人気')),
        ('H110', _row(box, 'H110'),
         'V13とオッズを合わせた3着内率が50%以上、期待値が110%以上の馬を、1レースに1頭だけ買う複勝です。記録を始めたのは12/26で、12/19・12/20の分も足しています。'),
    ], ' k3')
    return f"""{START}
<style>{TREE_CSS}.tr{{--bg:#fff;--sf:#fff;--so:#e9ecf5;--ln:#e0e4ee;--mu:#5b6275;--ac:#3948b5}}
.tr summary{{background:none;box-shadow:none;border-radius:0;margin:0}}.tr summary::after{{display:none}}.tr .tq>span{{text-align:left;font-size:14.5px}}.sr a{{color:#3948b5}}</style>
<h2>実際の結果（12/19〜）</h2>
<p>{days.group(1)}。行を押すと内訳が開きます。</p>
{table}
<p class="sr">大きい数字が回収率、薄い数字が的中率です。まだレースが少ないので、偶然で大きく動きます。{v131}Wの12/19・12/20分は、レースの後に計算したものです。過去のレースで確かめた成績は<a href="index.html">モデルレポート</a>にあります。</p>
{END}"""


def put(html: str, block: str) -> str:
    """表を入れる。もうあれば入れ替え、無ければページの見出し(h1)のすぐ下に足す"""
    if BLOCK.search(html):
        return BLOCK.sub(lambda _: block, html, count=1)
    new, n = re.subn(r'</h1>', lambda m: m.group(0) + '\n' + block, html, count=1)
    if not n:
        raise ValueError('見出し(h1)が無いので「実際の結果」の表を入れられない')
    return new


def keep(path: str, html: str) -> str:
    """これから path に書く html に、今の通算ダッシュボードから作った表を入れる。作れない時は今のページの表を引き継ぐ"""
    try:
        return put(html, result_block(os.path.dirname(path)))
    except (OSError, ValueError) as e:
        print(f'「実際の結果」の表を新しくできないので、今の表を残す: {e}')
    if not os.path.exists(path):
        return html
    with open(path, encoding='utf-8') as f:
        m = BLOCK.search(f.read())
    return put(html, m.group(0)) if m else html
