# coding: utf-8
"""
make_result_report.py — 日次予想結果レポート生成

usage:
    python src/make_result_report.py              # 今日
    python src/make_result_report.py 20260620     # 日付指定 (YYYYMMDD)

動作:
  - newspaper_YYYYMMDD.html を解析して AI1位馬の的中・回収を集計
  - docs/report_YYYYMMDD.html として保存
  - docs/reports.html インデックスを更新
  - 着順・オッズは、確定成績(all_venues_features.parquet)にその日があればそちらを優先する
    (2026-12-22: 8/16・8/23・8/30の新聞は別の馬の着順が付いていた。15時台に作ったレポートは最終レースまで入っていなかった)

    python src/make_result_report.py --rebuild    # 2026年の旧モデル(V2)のレポートと一覧を全部作り直す
"""
import sys, os, re
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


VENUE_NAME = {'札': '札幌', '函': '函館', '福': '福島', '新': '新潟', '東': '東京', '中': '中山', '名': '中京', '京': '京都', '阪': '阪神', '小': '小倉'}
_FINAL = None


def final_results(date_str: str) -> dict:
    """確定成績 {馬名: (着順_num, 単勝オッズ)}。データにその日がなければ空。"""
    global _FINAL
    if _FINAL is None:
        try:
            import pandas as pd
            d = pd.read_parquet(os.path.join(BASE_DIR, 'data', 'processed', 'all_venues_features.parquet'),
                                columns=['日付', '馬名S', '着順_num', '単勝オッズ'])
            _FINAL = d[d['日付'] >= 260101]
        except Exception as e:
            print(f'[WARN] 確定成績を読めないため、新聞の着順を使います: {e}')
            _FINAL = {}
    if len(_FINAL) == 0:
        return {}
    d = _FINAL[_FINAL['日付'] == int(date_str[2:])]
    if not (d['着順_num'] > 0).any():
        return {}
    return {h: (r, o) for h, r, o in zip(d['馬名S'], d['着順_num'], d['単勝オッズ'])}


def apply_final(date_str: str, picks: list) -> list:
    """確定成績で着順・オッズを上書きする。取消・除外は集計から外し、競走中止は負けとして数える。"""
    fin = final_results(date_str)
    for p in picks:
        if p['horse'] not in fin:
            continue
        r, o = fin[p['horse']]
        if r > 0:
            p['jyuni'] = int(r)
            if o > 0:
                p['odds'] = float(o)
        elif r == 0 and o > 0:
            p['jyuni'], p['note'] = 99, '中止'
        else:
            p['jyuni'], p['note'] = None, '取消・除外'
    return picks


def parse_newspaper(date_str: str):
    """newspaper HTML から AI1位馬の結果一覧を返す。"""
    path = os.path.join(BASE_DIR, 'docs', f'newspaper_{date_str}.html')
    if not os.path.exists(path):
        print(f'[ERROR] newspaper not found: {path}')
        return []

    with open(path, encoding='utf-8') as f:
        html = f.read()

    # race title を前後の行から拾う
    # row-r1 の直前にある race-header を対応づけるため、セクション単位で処理
    # セクションを race-header で分割
    sections = re.split(r'(?=<[^>]*class="[^"]*race-header[^"]*")', html)

    picks = []
    for sec in sections:
        # レース名
        race_m = re.search(
            r'<[^>]*class="[^"]*race-title[^"]*"[^>]*>(.*?)</',
            sec, re.DOTALL)
        if not race_m:
            # 別パターン: h2/h3 heading
            race_m = re.search(r'<h[23][^>]*>(.*?)</h[23]>', sec, re.DOTALL)
        race_name = re.sub(r'<[^>]+>', '', race_m.group(1)).strip() if race_m else ''
        vm = re.search(r'class="race-venue"[^>]*>([^<]+)<', sec)
        rm = re.search(r'class="race-rnum"[^>]*>([^<]+)<', sec)
        if vm and rm:
            v = vm.group(1).strip().lstrip('0123456789')
            race_name = VENUE_NAME.get(v[:1], v) + rm.group(1).strip()

        # AI1位馬の行（印により row-r1 / row-buy / row-maru に分かれる）
        r1_rows = re.findall(
            r'<tr[^>]*class="[^"]*(?:row-r1|row-buy|row-maru)[^"]*"[^>]*>(.*?)</tr>',
            sec, re.DOTALL)
        for row in r1_rows:
            cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL)
            clean = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]

            # 列構成: [着順(結果確定時のみ), AIrank, 印(◎/○/▲/-), 馬名, 騎手, odds, prob]
            if len(clean) == 7:
                jyuni_s, ai_rank_s, mark, horse_raw, jockey, odds_s, prob_s = clean
            elif len(clean) == 6:
                jyuni_s = ''
                ai_rank_s, mark, horse_raw, jockey, odds_s, prob_s = clean
            else:
                continue

            if ai_rank_s != '1':
                continue

            horse = re.sub(r'\s+\d+\([+-]?\d+\).*', '', horse_raw)
            horse = re.sub(r'^\d+\.', '', horse).replace('▾', '').strip()
            try:
                odds = float(odds_s)
            except Exception:
                odds = 0.0
            jyuni = int(jyuni_s) if jyuni_s.lstrip('-').isdigit() else None

            picks.append({
                'race': race_name, 'horse': horse, 'jockey': jockey,
                'odds': odds, 'mark': mark, 'jyuni': jyuni,
            })
    return apply_final(date_str, picks)


def build_html(date_str: str, picks: list) -> str:
    ymd = f'{date_str[:4]}/{date_str[4:6]}/{date_str[6:]}'

    confirmed = [p for p in picks if p['jyuni'] is not None]
    hits      = [p for p in confirmed if p['jyuni'] == 1]
    n_c       = len(confirmed)
    n_h       = len(hits)
    total_return = sum(p['odds'] for p in hits)
    roi = (total_return - n_c) / n_c * 100 if n_c > 0 else float('nan')
    win_rate = n_h / n_c * 100 if n_c > 0 else 0.0

    def roi_color(v):
        if v >= 0:
            return '#1a7a1a'
        elif v >= -20:
            return '#b36000'
        else:
            return '#c0392b'

    MARK_COLOR = {'◎': '#c0392b', '○': '#e67e22', '▲': '#27ae60', '-': '#aaa'}

    def mark_stats(subset):
        conf = [p for p in subset if p['jyuni'] is not None]
        h    = [p for p in conf if p['jyuni'] == 1]
        n_c2, n_h2 = len(conf), len(h)
        ret2 = sum(p['odds'] for p in h)
        roi2 = (ret2 - n_c2) / n_c2 * 100 if n_c2 > 0 else float('nan')
        return n_c2, n_h2, roi2

    mark_rows_html = ''
    for mk in ('◎', '○', '▲'):
        subset = [p for p in picks if p['mark'] == mk]
        if not subset:
            continue
        n_c2, n_h2, roi2 = mark_stats(subset)
        roi2_s = f'{roi2:+.1f}%' if n_c2 > 0 else '—'
        roi2_c = roi_color(roi2) if n_c2 > 0 else '#888'
        mark_rows_html += f'''
        <tr>
          <td style="color:{MARK_COLOR[mk]};font-weight:bold;font-size:16px">{mk}</td>
          <td style="text-align:center">{n_c2}R</td>
          <td style="text-align:center">{n_h2}R</td>
          <td style="text-align:center">{n_h2/n_c2*100 if n_c2 else 0:.1f}%</td>
          <td style="text-align:right;color:{roi2_c};font-weight:bold">{roi2_s}</td>
        </tr>'''

    rows_html = ''
    for p in picks:
        if p['jyuni'] is None:
            result_mark = f'<span style="color:#888">{p.get("note", "未確定")}</span>'
            bg   = ''
            j_td = '<td style="color:#888">—</td>'
        elif p.get('note') == '中止':
            result_mark, bg = '中止', ''
            j_td = '<td style="color:#555">—</td>'
        elif p['jyuni'] == 1:
            result_mark = '◎ <b>的中！</b>'
            bg   = ' style="background:#fff9e6"'
            j_td = f'<td style="font-weight:bold;color:#1a7a1a">1着</td>'
        else:
            result_mark = f'{p["jyuni"]}着'
            bg   = ''
            j_td = f'<td style="color:#555">{p["jyuni"]}着</td>'

        mk = p.get('mark', '-')
        mk_col = MARK_COLOR.get(mk, '#aaa')

        race_short = p['race'] or '—'
        rows_html += f'''
        <tr{bg}>
          <td style="color:#555;font-size:13px">{race_short}</td>
          <td style="font-weight:bold">{p["horse"]}</td>
          <td style="color:#555;font-size:13px">{p["jockey"] if p["jockey"] != "nan" else "—"}</td>
          <td style="text-align:right">{p["odds"]:.1f}倍</td>
          <td style="text-align:center;color:{mk_col};font-weight:bold;font-size:15px">{mk}</td>
          {j_td}
          <td>{result_mark}</td>
        </tr>'''

    roi_c = roi_color(roi) if n_c > 0 else '#888'
    roi_s = f'{roi:+.1f}%' if n_c > 0 else '—'

    return f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>予想結果 {ymd}</title>
<style>
  body {{ font-family: 'Helvetica Neue', Arial, sans-serif; background:#f5f5f5; margin:0; padding:16px; }}
  .card {{ background:#fff; border-radius:10px; box-shadow:0 1px 4px rgba(0,0,0,.12);
           max-width:780px; margin:0 auto; padding:20px 24px; }}
  h1 {{ font-size:20px; margin:0 0 4px; color:#222; }}
  .subtitle {{ color:#888; font-size:13px; margin-bottom:20px; }}
  .summary {{ display:flex; gap:20px; flex-wrap:wrap; margin-bottom:20px; }}
  .stat {{ background:#f8f8f8; border-radius:8px; padding:12px 18px; min-width:120px; }}
  .stat .label {{ font-size:12px; color:#888; margin-bottom:4px; }}
  .stat .value {{ font-size:24px; font-weight:bold; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th {{ background:#f0f0f0; padding:8px 10px; text-align:left; font-size:12px; color:#555;
        border-bottom:2px solid #ddd; }}
  td {{ padding:9px 10px; border-bottom:1px solid #eee; vertical-align:middle; }}
  tr:hover td {{ background:#fafafa; }}
  .nav {{ display:flex; gap:10px; margin-bottom:16px; }}
  .nav a {{ color:#1a7a9a; text-decoration:none; font-size:13px; }}
  .nav a:hover {{ text-decoration:underline; }}
</style>
</head>
<body>
<div class="card">
  <div class="nav">
    <a href="portal.html">← ポータル</a>
    <a href="newspapers.html">予想新聞一覧</a>
    <a href="reports.html">結果レポート一覧</a>
    <a href="newspaper_{date_str}.html">📰 {ymd} 新聞</a>
  </div>
  <h1>予想結果レポート — {ymd}</h1>
  <div class="subtitle">旧モデル(V2・的中率最大化モデル)のAI1位指名馬の単勝成績</div>

  <div class="summary">
    <div class="stat">
      <div class="label">的中率</div>
      <div class="value">{win_rate:.1f}%</div>
    </div>
    <div class="stat">
      <div class="label">的中 / 確定R</div>
      <div class="value">{n_h} / {n_c}</div>
    </div>
    <div class="stat">
      <div class="label">単勝回収率</div>
      <div class="value" style="color:{roi_c}">{roi_s}</div>
    </div>
    <div class="stat">
      <div class="label">総投資</div>
      <div class="value">{n_c}R</div>
    </div>
  </div>

  <h2 style="font-size:15px;margin:20px 0 8px;color:#333;border-left:4px solid #1a7a9a;padding-left:8px">印別成績</h2>
  <table>
    <tr><th>印</th><th>確定R</th><th>的中</th><th>的中率</th><th>回収率</th></tr>
    {mark_rows_html}
  </table>

  <h2 style="font-size:15px;margin:20px 0 8px;color:#333;border-left:4px solid #1a7a9a;padding-left:8px">AI1位指名馬 全レース</h2>
  <table>
    <tr>
      <th>レース</th><th>指名馬</th><th>騎手</th><th>オッズ</th>
      <th>印</th><th>着順</th><th>結果</th>
    </tr>
    {rows_html}
  </table>

  <div style="margin-top:16px;font-size:12px;color:#aaa;text-align:right">
    生成: {datetime.now().strftime('%Y-%m-%d %H:%M')}
  </div>
</div>
</body>
</html>'''


def _meta(path, name):
    with open(path, encoding='utf-8') as f:
        m = re.search(rf'<meta name="{name}" content="([^"]*)"', f.read(6000))
    return m.group(1) if m else ''


def update_report_index(out_dir: str):
    """docs/reports.html を再生成（新しい順）。
    12/19以降は新モデル(V13)の result_v13_YYYYMMDD.html、それより前は旧モデル(V2)の report_YYYYMMDD.html を載せる。"""
    import glob
    from ichii_block import keep
    from model_timeline import V13_FROM
    wd = '月火水木金土日'

    def lab(ds):
        d = datetime.strptime(ds, '%Y%m%d')
        return f'{d.month}/{d.day}({wd[d.weekday()]})'

    v13 = ''
    for f in sorted(glob.glob(os.path.join(out_dir, 'result_v13_????????.html')), reverse=True):
        bn = os.path.basename(f)
        ds = bn[len('result_v13_'):-len('.html')]
        v13 += (f'<li><a href="{bn}"><b>{lab(ds)}</b><span>{_meta(f, "v13-summary")}</span></a></li>\n')
    total = os.path.join(out_dir, 'result_v13.html')
    v13_top = (f'<a class="big" href="result_v13.html"><b>通算ダッシュボード</b><span>{_meta(total, "v13-summary")}</span></a>'
               if os.path.exists(total) else '')

    months, tot = {}, {}
    for f in sorted(glob.glob(os.path.join(out_dir, 'report_????????.html')), reverse=True):
        bn = os.path.basename(f)
        ds = bn.replace('report_', '').replace('.html', '')
        if not ds.isdigit() or ds >= V13_FROM:
            continue
        with open(f, encoding='utf-8') as fh:
            t = re.sub(r'[\s|]+', '|', re.sub(r'<[^>]+>', '|', fh.read()))
        m = re.search(r'確定R\|(\d+)\|/\|(\d+)\|単勝回収率\|([+\-\d.]+)%', t)
        info = ''
        if m:
            h, n, roi = int(m.group(1)), int(m.group(2)), 100 + float(m.group(3))
            info = f'{h}/{n}的中・回収{roi:.0f}%'
            a = tot.setdefault(ds[:6], [0, 0, 0.0])
            a[0] += h
            a[1] += n
            a[2] += n * roi / 100
        months.setdefault(ds[:6], []).append(f'<li><a href="{bn}"><b>{lab(ds)}</b><span>{info}</span></a></li>')
    v2 = ''
    for ym, items in months.items():   # 月の中身は最初は閉じておく(2026-12-22 ユーザー方針: 詳細は基本たたむ)
        h, n, r = tot.get(ym, (0, 0, 0))
        s = f'{h}/{n}的中（{h / n * 100:.0f}%）・回収{r / n * 100:.0f}%' if n else ''
        v2 += (f'<details><summary><b>{ym[:4]}年{int(ym[4:])}月</b><span>{s}</span></summary>'
               f'<ul>{"".join(items)}</ul></details>\n')

    html = f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>予想結果レポート一覧</title>
<style>
  *{{box-sizing:border-box}}
  body{{font-family:system-ui,'Hiragino Sans','Yu Gothic UI',Meiryo,sans-serif;background:#f4f6f9;color:#1a1a2e;margin:0;padding:16px;line-height:1.6}}
  .w{{max-width:600px;margin:0 auto}}
  nav{{font-size:14px;margin-bottom:12px;display:flex;gap:16px;flex-wrap:wrap}}
  nav a{{color:#3948b5;text-decoration:none;padding:6px 0}}
  h1{{font-size:21px;margin:0 0 4px}}
  h2{{font-size:17px;margin:26px 0 4px}}
  p{{font-size:13px;color:#5b6275;margin:0 0 10px}}
  ul{{list-style:none;padding:0;margin:0}}
  li a,.big,summary{{display:flex;justify-content:space-between;align-items:center;gap:10px;min-height:48px;padding:8px 16px;
      background:#fff;border-radius:10px;margin-bottom:8px;color:#1a1a2e;text-decoration:none;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
  li a span,summary span{{font-size:13px;color:#5b6275;text-align:right;font-variant-numeric:tabular-nums}}
  .big{{background:#3948b5;color:#fff;flex-direction:column;align-items:flex-start;gap:0;padding:12px 16px}}
  .big b{{font-size:17px}} .big span{{font-size:13px;opacity:.92}}
  summary{{cursor:pointer;background:#e4e8f6;box-shadow:none;list-style:none;touch-action:manipulation}}
  summary::-webkit-details-marker{{display:none}}
  summary span{{flex:1 1 auto}}
  summary::after{{content:'';flex:0 0 auto;width:8px;height:8px;border-right:2px solid #5b6275;border-bottom:2px solid #5b6275;transform:translateY(-2px) rotate(45deg)}}
  details[open]>summary::after{{transform:translateY(2px) rotate(225deg)}}
  details ul{{padding-left:10px}}
</style>
</head>
<body>
<div class="w">
  <nav><a href="portal.html">← ポータル</a><a href="newspapers.html">予想新聞</a><a href="index.html">モデルレポート</a></nav>
  <h1>予想結果レポート</h1>
  <h2>新モデル V13（12/19〜）</h2>
  <p>本命(評価1位)の成績と、予想の勝率が当たっていたか。日を選ぶとその日のくわしい結果へ。</p>
  {v13_top}
  <ul>{v13}</ul>
  <h2>旧モデル V2（〜12/18）</h2>
  <p>AI1位指名馬の単勝を100円ずつ買った場合。回収は確定オッズで計算（100%で元が取れる）。2026年1〜7月は後から作り直した新聞の集計です。</p>
  {v2}
</div>
</body>
</html>'''

    out = os.path.join(out_dir, 'reports.html')
    html = keep(out, html)   # 「1位の馬の成績」の表を引き継ぐ
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'結果インデックス更新: {out}')


def rebuild_all():
    """2026年の旧モデルのレポートを、確定成績で全部作り直す。"""
    import glob
    from model_timeline import V13_FROM
    out_dir = os.path.join(BASE_DIR, 'docs')
    for f in sorted(glob.glob(os.path.join(out_dir, 'newspaper_2026????.html'))):
        ds = os.path.basename(f)[len('newspaper_'):-len('.html')]
        if ds >= V13_FROM:
            continue
        picks = parse_newspaper(ds)
        if not picks:
            print(f'[WARN] {ds}: AI1位の行がありません')
            continue
        left = [p['horse'] for p in picks if p['jyuni'] is None and 'note' not in p]
        with open(os.path.join(out_dir, f'report_{ds}.html'), 'w', encoding='utf-8') as fh:
            fh.write(build_html(ds, picks))
        if left:
            print(f'[WARN] {ds}: 着順が付かない {left}')
    update_report_index(out_dir)


def main():
    if '--rebuild' in sys.argv:
        rebuild_all()
        return
    if len(sys.argv) > 1:
        date_str = sys.argv[1]
    else:
        date_str = datetime.now().strftime('%Y%m%d')

    print(f'=== 結果レポート生成: {date_str} ===')
    picks = parse_newspaper(date_str)
    if not picks:
        print('予測データなし。終了します。')
        return

    confirmed = [p for p in picks if p['jyuni'] is not None]
    hits      = [p for p in confirmed if p['jyuni'] == 1]
    n_c, n_h  = len(confirmed), len(hits)
    total_ret = sum(p['odds'] for p in hits)
    roi = (total_ret - n_c) / n_c * 100 if n_c > 0 else float('nan')

    print(f'予測レース: {len(picks)}R  確定: {n_c}R  的中: {n_h}R')
    print(f'回収率: {roi:+.1f}%  ({total_ret:.1f}円 / {n_c}R)')

    html = build_html(date_str, picks)
    out_dir = os.path.join(BASE_DIR, 'docs')
    out_path = os.path.join(out_dir, f'report_{date_str}.html')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'HTML出力: {out_path}')

    update_report_index(out_dir)

    # Google Drive にコピー
    gdrive = r'G:\マイドライブ\競馬AI\予想レポート'
    if os.path.isdir(gdrive):
        import shutil
        shutil.copy(out_path, os.path.join(gdrive, f'report_{date_str}.html'))
        print(f'Gdrive出力: {os.path.join(gdrive, f"report_{date_str}.html")}')


if __name__ == '__main__':
    main()
