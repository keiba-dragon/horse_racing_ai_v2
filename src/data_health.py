# coding: utf-8
r"""data_health.py - 取り込んだレース結果・作った特徴量が壊れていないかを調べる(2026-12-09)。

背景: 2026-05-09〜11-30 の約2.8万行で 開催・馬場状態・芝ダ・通過順・年齢 が壊れていたのに、
値が普通に入っていたためエラーも警告も出ず、予想が外れてから気づいた。 同じ種類の壊れ方を、その週のうちに止めて知らせる。

  check_results(df)   results_supplement に入れる新規行(列名は supplement のもの)を調べる
  check_features(df)  作り直した特徴量(all_venues_features)の直近の行を、少し前と比べて調べる
  report(problems, label)  結果を表示し (errors, warns) を返す。 error があれば呼び出し側で止める
  環境変数 KEIBA_SKIP_HEALTH=1 で呼び出し側が止めない運用にできる(意図して取り込むとき用)

使い方(単体): python src/data_health.py supplement [日付>=YYMMDD]   /   python src/data_health.py features
"""
import os, re, sys
import numpy as np
import pandas as pd

ERR, WARN = 'ERROR', 'WARN'
# 履歴の中京は「名」(2013〜2026-03)。 新しい行が「中京」だと会場名で引く特徴が履歴とつながらないので NG にする。 [A-C] は京A・名B などのコース区分。
KAI_RE = re.compile(r'^\d+(札|函|福|新|東|中|名|京|阪|小)[A-C]?\d+$')     # 例 2東5 / 4名1 / 3京A2
BABA_OK = {'良', '稍', '重', '不'}
SEX_OK = {'牡', '牝', 'セ'}


def _rate(mask):
    return float(mask.mean()) if len(mask) else 0.0


VENUE_CODE = {'札': 1, '函': 2, '福': 3, '新': 4, '東': 5, '中': 6, '名': 7, '中京': 7, '京': 8, '阪': 9, '小': 10}


def known_courses(df_hist):
    """履歴(all_venues_features)から (会場コード, 芝/ダ, 距離m) の既知の組み合わせを作る。 直近3年・新データより前だけ。
    芝ダが両方逆に壊れていても距離の頭文字とは食い違わない(2026-05の事故がそうだった)ので、
    「そのコースにそのトラックと距離があるか」で独立に見る。"""
    h = df_hist[['日付_num', '今回_会場', '芝・ダ', '今回_距離_m']].dropna()
    h = h[h['日付_num'] >= h['日付_num'].max() - 30000]           # 直近約3年(YYMMDD)
    v = h['今回_会場'].astype(str).str.replace(r'[A-Z]$', '', regex=True).map(VENUE_CODE)
    h = h[v.notna()]
    return set(zip(v[v.notna()].astype(int), h['芝・ダ'].astype(str).str.strip(), h['今回_距離_m'].astype(int)))


def check_results(df, known=None):
    """results_supplement 形式の行を調べる。 known=known_courses(履歴) を渡すとコースの組み合わせも見る。 [(level, code, message), ...]"""
    p = []
    n = len(df)
    if n == 0:
        return p
    hur = df['レース名'].astype(str).str.startswith('障害') if 'レース名' in df.columns else pd.Series(False, index=df.index)
    flat = ~hur
    nf = int(flat.sum())

    def add(level, code, msg):
        p.append((level, code, msg))

    # E1 開催 = 回+場+日目(例 2東5)。 仮のキー(5_1)や空欄は NG
    if '開催' not in df.columns:
        add(ERR, 'E1', '開催の列がない')
    else:
        bad = ~df['開催'].astype(str).str.match(KAI_RE)
        if _rate(bad) > 0.01:
            add(ERR, 'E1', f'開催が「回+場+日目」の形式でない行 {bad.sum()}/{n} (例 {df.loc[bad, "開催"].astype(str).unique()[:3].tolist()})')
    # E2 馬場状態 = 良稍重不
    if '馬場状態' not in df.columns:
        add(ERR, 'E2', '馬場状態の列がない')
    else:
        bad = flat & ~df['馬場状態'].astype(str).isin(BABA_OK)
        if nf and bad.sum() / nf > 0.01:
            add(ERR, 'E2', f'馬場状態が良・稍・重・不でない行 {bad.sum()}/{nf} (例 {df.loc[bad, "馬場状態"].astype(str).unique()[:4].tolist()})')
    # E3 芝ダ と 距離(芝1600/ダ1200)の頭文字、 障害でない行は芝/ダのどちらか
    if '芝・ダ' in df.columns and '距離' in df.columns:
        sd = df['芝・ダ'].astype(str).str.strip()
        dist = df['距離'].astype(str).str.strip()
        bad_sd = flat & ~sd.isin(['芝', 'ダ'])
        if nf and bad_sd.sum() / nf > 0.01:
            add(ERR, 'E3', f'平地なのに芝・ダが 芝/ダ でない行 {bad_sd.sum()}/{nf}')
        mis = flat & sd.isin(['芝', 'ダ']) & (dist.str[:1] != sd)
        if nf and mis.sum() / nf > 0.005:
            add(ERR, 'E3', f'芝・ダと距離の頭文字が食い違う行 {mis.sum()}/{nf} (例 {list(zip(sd[mis], dist[mis]))[:3]})')
        num = pd.to_numeric(dist.str[1:], errors='coerce')
        bad_d = flat & ~num.between(1000, 3600)
        if nf and bad_d.sum() / nf > 0.01:
            add(ERR, 'E3', f'距離が1000〜3600mでない行 {bad_d.sum()}/{nf}')
    # E7 会場コード×芝ダ×距離が、履歴にあるコースか(芝ダの取り違えを独立に検出)
    if known and {'会場コード', '芝・ダ', '距離'}.issubset(df.columns):
        dnum = pd.to_numeric(df['距離'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
        m = flat & dnum.notna() & pd.to_numeric(df['会場コード'], errors='coerce').notna()
        keys_ = list(zip(pd.to_numeric(df.loc[m, '会場コード']).astype(int), df.loc[m, '芝・ダ'].astype(str).str.strip(), dnum[m].astype(int)))
        unk = np.array([k not in known for k in keys_])
        if m.sum() and unk.mean() > 0.02:
            ex = pd.Series([k for k, u in zip(keys_, unk) if u]).value_counts().head(3).to_dict()
            add(ERR, 'E7', f'履歴にないコース(会場×芝ダ×距離)の行 {int(unk.sum())}/{int(m.sum())} 例 {ex}')
        elif m.sum() and unk.mean() > 0.003:
            add(WARN, 'W5', f'履歴にないコースの行 {int(unk.sum())}/{int(m.sum())}(新設・改修なら正常)')
    # E4 年齢・性別(JV-Link SEから)
    for col, ok_fn, what in [('年齢', lambda s: pd.to_numeric(s, errors='coerce').between(2, 15), '年齢が2〜15歳でない/空'),
                             ('性別', lambda s: s.astype(str).isin(SEX_OK), '性別が牡牝セでない/空')]:
        if col not in df.columns:
            add(ERR, 'E4', f'{col}の列がない')
        else:
            bad = ~ok_fn(df[col])
            if _rate(bad) > 0.02:
                add(ERR, 'E4', f'{what}の行 {bad.sum()}/{n}')
    # E5 通過順の4角が着順そのものになっていないか(旧バグ: 2025-05以降 4角=着順)
    if {'4角', '着順'}.issubset(df.columns):
        c4 = pd.to_numeric(df['4角'], errors='coerce'); fin = pd.to_numeric(df['着順'], errors='coerce')
        m = c4.notna() & (fin > 0)
        if m.sum() >= 50 and _rate(c4[m] == fin[m]) > 0.5:
            add(ERR, 'E5', f'4角通過順が着順と一致する割合 {_rate(c4[m] == fin[m]):.0%} (通常は2割前後。 位置の読み違いの疑い)')
    # E6 レース内の整合: 馬番の重複、 頭数、 勝ち馬が1頭(確定日のみ)
    keys = [c for c in ['日付', '会場コード', 'Ｒ'] if c in df.columns]
    if len(keys) == 3 and '馬番' in df.columns:
        dup = df.duplicated(keys + ['馬番']).sum()
        if dup:
            add(ERR, 'E6', f'同じレース内で馬番が重複 {dup}行')
        if '頭数' in df.columns:
            cnt = df.groupby(keys)['馬番'].transform('size')
            bad = pd.to_numeric(df['頭数'], errors='coerce') != cnt
            if _rate(bad) > 0.01:
                add(ERR, 'E6', f'頭数とレース内の行数が違う行 {bad.sum()}/{n}')
        if '着順' in df.columns:
            fin = pd.to_numeric(df['着順'], errors='coerce')
            w = (fin == 1).groupby([df[k] for k in keys]).sum()
            if (w != 1).mean() > 0.02:
                add(WARN, 'W1', f'1着が1頭でないレースが {int((w != 1).sum())}/{len(w)}(同着や未確定のこともある)')
        # 開催日ごとのレース数(1場12Rが通常)
        r = df.groupby(['日付', '会場コード'])['Ｒ'].agg(['nunique', 'max'])
        odd = r[(r['nunique'] < 8) | (r['nunique'] != r['max'])]
        if len(odd):
            add(WARN, 'W2', f'レース数が不自然な開催日 {len(odd)}件 (例 {odd.head(3).reset_index().values.tolist()})')
    # W3 値の範囲
    for col, lo, hi, lab in [('馬体重', 300, 700, '馬体重'), ('斤量', 45, 62, '斤量'), ('上り3F', 28, 48, '上り3F')]:
        if col in df.columns:
            v = pd.to_numeric(df[col], errors='coerce'); v = v.where((v > 0) & (v < 99))      # 0・99.9 = 中止・除外などの欠測
            v = v.where(flat)                                                              # 障害は上り3Fなどの基準が別(13秒台の値もある)
            ok = v.between(lo, hi)
            if v.notna().sum() and (~ok & v.notna()).sum() / v.notna().sum() > 0.02:
                add(WARN, 'W3', f'{lab}が{lo}〜{hi}の範囲外の行が多い {(~ok & v.notna()).sum()}/{v.notna().sum()}')
    # W4 障害の割合(通常 3%前後)
    if n >= 200 and _rate(hur) > 0.10:
        add(WARN, 'W4', f'障害の割合が高い {_rate(hur):.0%}')
    return p


def check_features(df, recent_days=28, base_days=84):
    """特徴量の直近 recent_days 日の行を、その前 base_days 日と比べる。 欠損率が急に増えた列・形式の崩れを見つける。"""
    p = []
    if '日付_num' not in df.columns:
        return [(ERR, 'F0', '日付_numの列がない')]
    d = pd.to_datetime((2000 * 10000 + df['日付_num'].astype(int)).astype(str), format='%Y%m%d', errors='coerce')
    # 結果が確定した行だけで比べる(当日の出馬表の行は 着順 などが空で、欠損が多いのは当然)
    if '着順_num' in df.columns:
        _ok = pd.to_numeric(df['着順_num'], errors='coerce') > 0
        df, d = df[_ok], d[_ok]
    last = d.max()
    rec = df[d > last - pd.Timedelta(days=recent_days)]
    # 基準は直前の base_days 日(既定12週)。 1年前までにすると、master由来の列(2026-05以降は元から空)が毎回「欠損が急増」になる。
    base = df[(d <= last - pd.Timedelta(days=recent_days)) & (d > last - pd.Timedelta(days=recent_days + base_days))]
    if len(rec) < 100 or len(base) < 1000:
        return [(WARN, 'F0', f'比較に使う行が少ない(直近{len(rec)} / 基準{len(base)})')]
    # F1 開催の形式
    if '開催' in df.columns:
        bad = ~rec['開催'].astype(str).str.match(KAI_RE)
        if _rate(bad) > 0.01:
            p.append((ERR, 'F1', f'直近の開催が「回+場+日目」の形式でない行 {bad.sum()}/{len(rec)}'))
    # F2 年齢・性別の欠損
    for col in ['年齢', '性別']:
        if col in rec.columns and rec[col].isna().mean() > 0.02:
            p.append((ERR, 'F2', f'直近の{col}の欠損 {rec[col].isna().mean():.1%}'))
    # F3 全列の欠損率の急増(静かに壊れた列を拾う)
    na_r, na_b = rec.isna().mean(), base.isna().mean()
    jump = (na_r - na_b).sort_values(ascending=False)
    bad = jump[jump > 0.25]
    if len(bad):
        p.append((ERR if len(bad) >= 3 else WARN, 'F3', f'直近{recent_days}日で欠損率が+25pt以上増えた列 {len(bad)}個: ' +
                  ', '.join(f'{c}({na_b[c]:.0%}→{na_r[c]:.0%})' for c in bad.index[:8])))
    # F4 カテゴリ(0/1/2/3など)・数値列の分布の急変: 平均が基準の標準偏差の3倍以上ずれた列
    num = [c for c in rec.columns if pd.api.types.is_numeric_dtype(rec[c]) and c in base.columns and not c.endswith('_isnan')]
    mr, mb, sb = rec[num].mean(), base[num].mean(), base[num].std()
    z = ((mr - mb) / sb.replace(0, np.nan)).abs()
    zz = z[z > 3].dropna().sort_values(ascending=False)
    if len(zz):
        p.append((WARN, 'F4', f'直近{recent_days}日で平均が基準の標準偏差の3倍以上ずれた数値列 {len(zz)}個: ' +
                  ', '.join(f'{c}(z={zz[c]:.1f})' for c in zz.index[:8])))
    return p


def report(problems, label=''):
    errs = [x for x in problems if x[0] == ERR]
    warns = [x for x in problems if x[0] == WARN]
    head = f'[データ健全性チェック{(" " + label) if label else ""}]'
    if not problems:
        print(f'  {head} 異常なし')
    for lv, code, msg in problems:
        print(f'  {head} {lv} {code}: {msg}')
    return errs, warns


def format_for_notify(problems, label=''):
    return f'{label}\n' + '\n'.join(f'- {lv} {code}: {msg}' for lv, code, msg in problems)


if __name__ == '__main__':
    root = os.environ.get('KEIBAI_BASE_DIR', r'C:\horse_racing_ai_v2')
    what = sys.argv[1] if len(sys.argv) > 1 else 'supplement'
    if what == 'supplement':
        path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(root, 'data', 'raw', 'master', 'results_supplement.csv')
        lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        s = pd.read_csv(path, encoding='utf-8', low_memory=False)
        s = s[s['日付'] >= lo]
        print(f'{path} 日付>={lo}: {len(s):,}行')
        kn = None
        hp = os.path.join(root, 'data', 'processed', 'all_venues_features.parquet')
        if os.path.exists(hp) and '--no-known' not in sys.argv:
            kn = known_courses(pd.read_parquet(hp, columns=['日付_num', '今回_会場', '芝・ダ', '今回_距離_m']).query('日付_num < @lo'))
        errs, warns = report(check_results(s, kn), 'supplement')
    else:
        path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, 'data', 'processed', 'all_venues_features.parquet')
        df = pd.read_parquet(path)
        errs, warns = report(check_features(df), 'features')
    sys.exit(1 if errs else 0)
