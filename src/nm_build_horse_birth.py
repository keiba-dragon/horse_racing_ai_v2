# coding: utf-8
r"""nm_build_horse_birth.py - 馬ごとの生年月日 horse_birth.csv を作る。
  元(優先の低い順): (1) 手書き出し master_all.csv の 生後日数(日付-生後日数 の最頻値)
                    (2) TARGETのローカルDB C:\TFJV\UM_DATA\<生まれ年>\UM*.DAT (2003〜2026生まれ。 JV-Linkと生年月日が100%一致)
                    (3) JV-Link UM の csv(nm_fetch_um.py の出力。 引数で渡す)
  python src/nm_build_horse_birth.py [um_csv ...]   出力: data/raw/master/horse_birth.csv  (馬名S, 生年月日(yyyymmdd), 血統登録番号, 元)"""
import sys, os, glob
import pandas as pd
OUT = r'C:\horse_racing_ai_v2\data\raw\master\horse_birth.csv'


def from_master():
    m = pd.read_csv(r'C:\horse_racing_ai_v2\data\raw\master\master_all.csv', encoding='cp932', usecols=['日付', '馬名S', '生後日数', '血統登録番号'], low_memory=False)
    m['dn'] = pd.to_numeric(m['日付'], errors='coerce'); m['g'] = pd.to_numeric(m['生後日数'], errors='coerce')
    m = m.dropna(subset=['dn', 'g', '馬名S'])
    dn = m.dn.astype(int)
    m['t'] = pd.to_datetime(pd.DataFrame({'year': 2000 + dn // 10000, 'month': (dn // 100) % 100, 'day': dn % 100}), errors='coerce')
    m['bd'] = m['t'] - pd.to_timedelta(m['g'], unit='D')
    r = m.groupby('馬名S').agg(bd=('bd', lambda s: s.mode().iloc[0]), 血統登録番号=('血統登録番号', 'last')).reset_index()
    r['生年月日'] = r['bd'].dt.strftime('%Y%m%d'); r['元'] = 'master'
    return r[['馬名S', '生年月日', '血統登録番号', '元']]


def from_local_um():
    rows = []
    for y in range(2003, 2027):
        for f in sorted(glob.glob(r'C:\TFJV\UM_DATA\%d\UM*.DAT' % y)):
            raw = open(f, 'rb').read()
            for off in range(0, len(raw) - 1608, 1609):
                r = raw[off:off + 1609]
                if r[:2] != b'UM':
                    continue
                b = r[38:46].decode('ascii', 'ignore')
                if b.isdigit():
                    rows.append((r[46:82].decode('cp932', 'replace').replace('\u3000', '').strip(), b, r[11:21].decode('ascii', 'ignore'), 'TFJV_UM'))
    return pd.DataFrame(rows, columns=['馬名S', '生年月日', '血統登録番号', '元'])


def main():
    parts = [pd.read_csv(OUT, dtype=str)] if os.path.exists(OUT) else []      # 既存(過去に取った分)を残す。 同じ優先なら後ろの新しい行が勝つ
    parts += [from_master(), from_local_um()]
    for f in sys.argv[1:]:
        u = pd.read_csv(f, dtype=str)
        u['元'] = 'UM'
        parts.append(u[['馬名S', '生年月日', '血統登録番号', '元']])
    d = pd.concat(parts, ignore_index=True).dropna(subset=['馬名S', '生年月日'])
    d['pri'] = d['元'].map({'master': 0, 'TFJV_UM': 1, 'UM': 2})      # JV-Link UM > ローカルUM > master(後ろが残る)
    d = d.sort_values('pri', kind='mergesort').drop_duplicates('馬名S', keep='last').drop(columns='pri').sort_values('馬名S')
    d.to_csv(OUT, index=False, encoding='utf-8')
    print('horse_birth.csv', len(d), '頭', d['元'].value_counts().to_dict())


main()
