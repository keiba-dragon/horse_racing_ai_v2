"""
model_timeline.py - 新聞一覧(newspapers.html)に出す「モデル・印ルールの切替履歴」と、
各新聞が「いつ作られたか」の判定。

切替履歴は git のコミット履歴(2026-10-21 調査)から作成。変更したら下の ERAS に1行足す。
"""
import os
import subprocess

# この日の分から、公開の新聞は V13(newspaper_v13_YYYYMMDD.html)。 V2(newspaper_YYYYMMDD.html)は裏で作り続けるが公開しない
V13_FROM = '20261219'

# (開始日 YYYYMMDD, 区分, 内容)
ERAS = [
    ('20260613', 'モデル', '新聞を的中率モデル(旧accuracy_model)に切替（6/14に一本化）'),
    ('20260621', '買い目', '買い目を「的中率モデル×ROIモデルの両方が1位の馬」だけに絞る'),
    ('20260623', '印ルール', 'z-score印(◎○▲)を導入。買い目=◎○（オッズ不使用）'),
    ('20260815', 'モデル', 'hitrate_model の特徴量を拡張（8/15版。 12/18分まで）'),
    ('20260905', '参考表示', 'Gemini参考評価を表示開始（買い目には未反映）'),
    ('20261021', '記録', '新聞の最後に使用モデルの版(ハッシュ)を表示・予想ごとに記録開始'),
    ('20261105', '印ルール', '買い目に▲も追加（買い目=◎○▲、オッズ不使用）。11/7・11/8の2日で崩れた'),
    ('20261109', '印ルール', '買い目を◎○に戻す。▲は買い目外だが、芝中の▲だけ「注目」表示で追跡（オッズ不使用）← 12/18分までの印ルール'),
    ('20261116', '記録', '予想台帳(pick_ledger)を開始。レース前の予想だけで成績を数える。日曜分は枠順確定後(土曜夕方)に作る（それ以前の金曜夜版は偽の馬番で作られていた）'),
    ('20261219', 'モデル', '新聞を新モデル(V13・見立てカード)に切替。 勝率・評価・◎○▲はオッズを使わないモデルだけで出す。旧モデル(V2)は比較用に非公開で継続'),
]
BACKFILL_NOTE = ('2026年1〜7月の新聞は、7/29にまとめて作り直したもの（その時点のモデルで再生成）。'
                 '当時レースの前に出した予想そのものではない。')


def model_label(ds):
    if ds >= V13_FROM:
        return 'V13'
    if ds >= '20260815':
        return '8/15版'
    if ds >= '20260613':
        return '旧版'
    return '旧方式'


def rule_label(ds):
    if ds >= V13_FROM:
        return '見立てカード'
    return 'z印' if ds >= '20260623' else ('旧ルール' if ds >= '20260613' else '旧方式')


def first_commit_dates(base_dir):
    """docs/newspaper_*.html が最初にコミットされた日 {ファイル名: YYYYMMDD}。失敗時は空。"""
    try:
        out = subprocess.run(
            ['git', 'log', '--diff-filter=A', '--name-only', '--format=COMMIT:%ad',
             '--date=format:%Y%m%d', '--', 'docs/newspaper_????????.html', 'docs/newspaper_v13_????????.html'],
            cwd=base_dir, capture_output=True, text=True, encoding='utf-8', timeout=60).stdout
    except Exception:
        return {}
    res, cur = {}, None
    for ln in out.splitlines():
        if ln.startswith('COMMIT:'):
            cur = ln[7:]
        elif ln.strip() and cur:
            res[os.path.basename(ln.strip())] = cur   # 新しい順に並ぶので、最後(最古)が残る
    return res


# 予想は開催日当日に作り、ページの公開だけが後日になった新聞(V13への切替時)。公開日ではなく作成日で表示する
MADE_ON_DAY = {'20261219', '20261220'}


def made_label(ds, first_commit):
    """(表示, css)。未コミット(=今作ったもの)は当日扱い。"""
    if ds in MADE_ON_DAY:
        return ('当日作成', 'ok')
    if first_commit is None or first_commit == ds:
        return ('当日公開', 'ok')
    if first_commit < ds:
        return ('前日以前に公開', 'ok')
    return ('後日公開', 'late')


def timeline_html():
    rows = ''.join(
        f'<tr><td>{d[4:6].lstrip("0")}/{d[6:].lstrip("0")}〜</td><td>{k}</td><td>{t}</td></tr>'
        for d, k, t in ERAS)
    return (
        # 詳細は最初は閉じておく(2026-12-22 ユーザー方針)。 見出しに今の版だけ出す
        f'<details class="tl"><summary><b>モデル・印ルールの切替履歴</b><span>今は{model_label(ERAS[-1][0])}（{int(ERAS[-1][0][4:6])}/{int(ERAS[-1][0][6:])}〜）</span></summary>'
        '<div class="in"><p class="note" style="margin:0 0 8px">この新聞は、作り方を変えながら続けています。何をいつ変えたかの記録です。</p>'
        f'<table>{rows}</table>'
        f'<p class="note">{BACKFILL_NOTE}</p>'
        '<p class="note">「当日公開」＝その日のうちにGitHubへ載せた新聞、「後日公開」＝日をまたいで載せた新聞'
        '（後日作成・作り直しの可能性が高い）。9/12より前は手動で公開していたため、公開日と作成日は一致しないことがある。'
        '「当日作成」＝予想はその日に作り、ページだけ後日載せた新聞（12/19・12/20）。'
        '成績を集計するときは、レース前に公開された版だけを使う。</p></div></details>')
