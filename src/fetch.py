# -*- coding: utf-8 -*-
"""
JV-Link 過去レース結果一括取得 (horse_racing_ai_v2)

使い方:
  python src/fetch.py --from 20130101 --to 20201231   # 初回全件
  python src/fetch.py --from 20260101                  # 直近
  python src/fetch.py --incremental                    # 未取得日だけ補完
  python src/fetch.py --probe --from 20260420          # SEレコード生データ確認
  python src/fetch.py --probe-race 20260420 06 11     # 特定レースのSEを詳細表示

出力:
  data/raw/results/YYYYMMDD.csv  (日ごと・1頭1行)

列:
  日付, 会場コード, 会場, レースNo, 距離, 芝ダ, 馬場状態,
  頭数, 馬番, 馬名, 着順, 単勝オッズ,
  斤量(*), 騎手名(*), 馬体重(*), 馬体重変化(*),
  走破タイム(*), 上り3F(*), 1角(*), 2角(*), 3角(*), 4角(*)

(*) = フィールド位置未確定。--probe で確認後 SE_POS_UNVERIFIED を更新すること。
"""
import sys, io, os, csv, argparse, time, glob as _glob
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import pythoncom
pythoncom.CoInitialize()
import win32com.client as wc

# ─────────────────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'data', 'raw', 'results')

JYO_NAME = {
    "01": "札", "02": "函", "03": "福", "04": "新", "05": "東",
    "06": "中", "07": "中京", "08": "京", "09": "阪", "10": "小",
}

# SE7 フィールド位置（0ベース Python スライス）
# ★ 確認済み: 2026-03-21 中山7R で着順・オッズ・馬名一致確認
SE_POS_VERIFIED = {
    'kaisai_year': (11, 15),
    'kaisai_md':   (15, 19),
    'venue_cd':    (19, 21),
    'race_no':     (25, 27),
    'umaban':      (28, 30),
    'horse_name':  (40, 58),   # 全角9文字 = 18バイト (SJIS)
    'chakujun':    (212, 214),
    'tan_odds':    (237, 241), # 4桁整数 ÷10 = 倍率
    # 2026-12-08 実測確定: 12/6の467頭を出馬表(card)の性別・年齢と照合し一致率100%
    # (年齢は出馬表に値のある282頭、性別は467頭全て)。 馬齢は数え年ではなく満年齢(2歳=02)。
    'seibetsu':    (60, 61),   # 性別コード 1=牡 2=牝 3=セ
    'nenrei':      (64, 66),   # 馬齢 2桁
}
SEX_CODE = {'1': '牡', '2': '牝', '3': 'セ'}

# ★ 2026-05-19 --probe-race で実測して確認済み
SE_POS_UNVERIFIED = {
    'waku_ban':       (27, 28),   # 枠番 (1桁)
    'jinryo':         (174, 177), # 斤量 3桁整数 ÷10 = kg (例: "570" = 57.0) ★確認済
    'chokyoshi_name': (72, 76),   # 調教師名 4全角chars (例: "矢作芳人") ★確認済
    'jockey_name':    (192, 196), # 騎手名 4全角chars (例: "武豊　　") ★確認済
    'bataiju':        (202, 205), # 馬体重 3桁 kg ★確認済
    'bataiju_diff':   (205, 209), # 馬体重変化 符号付4桁 (例: "+004") ★確認済
    'soha_time':      (216, 220), # 走破タイム JRA-VAN整数形式 (例: "1458"=1:45.8) ★確認済
    'last3f':         (268, 271), # 上り3F JRA-VAN整数形式 ÷10 = 秒 (例: "331"=33.1) ★確認済
    # 通過順(各2桁, "00"=該当コーナー無し→空欄にする)。
    # 2026-12-07 実測確定: 京都8R(11/28)の全馬をnetkeibaの通過順と照合し一致。
    # 旧定義(corner4=(210,212))は「入線順位」を読んでおり、2025-05以降4角=着順になっていた。
    'corner1':        (229, 231),
    'corner2':        (231, 233),
    'corner3':        (233, 235),
    'corner4':        (235, 237),
}

# RA7 フィールド位置（確認済み）
RA_POS = {
    'kaisai_year': (11, 15),
    'kaisai_md':   (15, 19),
    'venue_cd':    (19, 21),
    'race_no':     (25, 27),
    'kyoso_meisho':(40, 60),   # レース名
    'toroku_tosu': (62, 64),   # 登録頭数
    'shusso_tosu': (64, 66),   # 出走頭数
    'track_cd':    (566, 568), # トラックコード 2桁
    'distance':    (558, 562), # 距離 4桁
    # 2026-12-08 修正: 旧 baba_state=(594,596) は別の項目を読んでおり、馬場状態が 0/10/50/70/80/90 の
    # 数字になっていた(2026-05-09〜11-30の約2.7万行が壊れた原因)。 以下は JV-Link RA を 528レース
    # (netkeiba照合 72レース + 全期間の不一致0確認)で実測確定した位置。
    'kai':         (21, 23),   # 開催回 (例 "05")
    'nichime':     (23, 25),   # 開催日目 (例 "01")
    'baba_turf':   (749, 750), # 芝の馬場状態 1良 2稍重 3重 4不良 (0=該当なし)
    'baba_dirt':   (750, 751), # ダートの馬場状態 同上
    # 2026-09-06: 実データ36レース(新馬/未勝利/1-3勝/OP/G2)をJV-Linkから直接取得し、
    # バイト単位で照合して実測確定した位置（公式仕様書の記載バイト数と実際のJVRead返却
    # バッファの間に約110バイトのズレがあったため、推測値ではなく全件一致するまで実測した）。
    # 検証: 36レース中 grade_code=36/36一致、jyoken_saiwakanen=36/36一致。
    'grade_code':      (505, 506), # グレードコード 1バイト <コード表2003> A=G1 B=G2 C=G3 D=重賞(グレード無) E=特別 F/G/H=障害G1-3 半角スペース=一般
    'jyoken_saiwakanen':(525, 528), # 競走条件コード 最若年条件 3バイト <コード表2007>
                                     # 701=新馬 702=未出走 703=未勝利 005=1勝クラス 010=2勝クラス 016=3勝クラス 999=オープン
}

# クラス_rank（01_make_features.pyのencode_class()と同じ1-9スケール）への変換テーブル
JYOKEN_TO_CLASS_RANK = {
    '701': 1,  # 新馬
    '703': 2,  # 未勝利
    '702': 2,  # 未出走（未勝利相当として扱う）
    '005': 3,  # 1勝クラス
    '010': 4,  # 2勝クラス
    '016': 5,  # 3勝クラス
    '999': 6,  # オープン
}
GRADE_TO_CLASS_RANK = {
    'C': 7, 'H': 7,  # G3 / J-G3
    'B': 8, 'G': 8,  # G2 / J-G2
    'A': 9, 'F': 9,  # G1 / J-G1
}


def compute_class_rank(jyoken_code: str, grade_code: str):
    """JV-Dataの公式条件コード・グレードコードからクラス_rankを算出する。
    グレード表記があれば最優先（G1-3は条件コードが999=オープンになるため）。"""
    g = (grade_code or '').strip()
    if g in GRADE_TO_CLASS_RANK:
        return GRADE_TO_CLASS_RANK[g]
    j = (jyoken_code or '').strip()
    return JYOKEN_TO_CLASS_RANK.get(j, float('nan'))

CSV_FIELDS = [
    '日付', '会場コード', '会場', 'レースNo', 'レース名', '距離', '芝ダ', '馬場状態', '開催回', '日目',
    '頭数', '馬番', '馬名', '着順', '単勝オッズ',
    '斤量', '騎手名', '調教師', '馬体重', '馬体重変化', '性別', '年齢',
    '走破タイム', '上り3F', '1角', '2角', '3角', '4角', 'クラス_rank_raw',
]


# ─────────────────────────────────────────────────────────
# パーサー
# ─────────────────────────────────────────────────────────
def track_to_surface(code_str):
    try:
        c = int(code_str.strip())
    except Exception:
        return ''
    # 2026-12-08 修正: トラックコード 10-22=芝, 23-29=ダート, 51以上=障害。
    # 旧版は 24 だけをダートとして他(23,25-29)を芝扱いし、障害(51-54)をダ扱いしていた
    # (ダート戦の約19%が「芝」になっていた)。
    if 10 <= c <= 22: return '芝'
    if 23 <= c <= 29: return 'ダ'
    if c >= 51: return '障'
    return ''


def parse_ra(rec):
    try:
        if len(rec) < 640:
            return None
        p = RA_POS
        kaisai_date = rec[p['kaisai_year'][0]:p['kaisai_year'][1]] \
                    + rec[p['kaisai_md'][0]:p['kaisai_md'][1]]
        venue_cd    = rec[p['venue_cd'][0]:p['venue_cd'][1]].strip()
        race_no     = rec[p['race_no'][0]:p['race_no'][1]].strip()
        distance    = rec[p['distance'][0]:p['distance'][1]].strip()
        track_cd    = rec[p['track_cd'][0]:p['track_cd'][1]].strip()
        shusso      = rec[p['shusso_tosu'][0]:p['shusso_tosu'][1]].strip()
        kai         = rec[p['kai'][0]:p['kai'][1]].strip()
        nichime     = rec[p['nichime'][0]:p['nichime'][1]].strip()
        b_turf      = rec[p['baba_turf'][0]:p['baba_turf'][1]].strip()
        b_dirt      = rec[p['baba_dirt'][0]:p['baba_dirt'][1]].strip()
        kyoso_meisho = rec[p['kyoso_meisho'][0]:p['kyoso_meisho'][1]].strip()
        grade_code  = rec[p['grade_code'][0]:p['grade_code'][1]].strip()
        jyoken_code = rec[p['jyoken_saiwakanen'][0]:p['jyoken_saiwakanen'][1]].strip()
        class_rank  = compute_class_rank(jyoken_code, grade_code)

        if not kaisai_date.isdigit() or len(kaisai_date) != 8:
            return None
        surface = track_to_surface(track_cd)
        # 障害は芝ダを空にし、レース名に「障害」を付けて(supplement側で目印にする)残す。
        # 馬場は 芝側があれば芝、なければダート側。
        _gm = {'1': '良', '2': '稍', '3': '重', '4': '不'}
        if surface == '芝':
            baba = _gm.get(b_turf, '')
        elif surface == 'ダ':
            baba = _gm.get(b_dirt, '')
        else:
            baba = _gm.get(b_turf if b_turf in _gm else b_dirt, '')
        if surface == '障':
            kyoso_meisho = '障害' + kyoso_meisho
            surface = ''

        return {
            'kaisai_date': kaisai_date,
            'venue_cd':    venue_cd,
            'race_no':     race_no,
            'distance':    distance,
            'surface':     surface,
            'shusso_tosu': shusso,
            'baba_state':  baba,
            'kai':         kai,
            'nichime':     nichime,
            'kyoso_meisho': kyoso_meisho,
            'class_rank':  class_rank,
        }
    except Exception:
        return None


def _safe_int_div(s, divisor):
    s = s.strip() if isinstance(s, str) else ''
    if s.lstrip('+-').isdigit():
        return int(s) / divisor
    return ''


def _safe_strip(s):
    return s.strip() if isinstance(s, str) else ''


def parse_se(rec, include_unverified=True):
    try:
        if len(rec) < 242:
            return None
        p = SE_POS_VERIFIED
        kaisai_date = rec[p['kaisai_year'][0]:p['kaisai_year'][1]] \
                    + rec[p['kaisai_md'][0]:p['kaisai_md'][1]]
        venue_cd    = _safe_strip(rec[p['venue_cd'][0]:p['venue_cd'][1]])
        race_no     = _safe_strip(rec[p['race_no'][0]:p['race_no'][1]])
        umaban      = _safe_strip(rec[p['umaban'][0]:p['umaban'][1]])
        horse_name  = _safe_strip(rec[p['horse_name'][0]:p['horse_name'][1]])
        chakujun    = _safe_strip(rec[p['chakujun'][0]:p['chakujun'][1]])

        tan_odds_raw = rec[p['tan_odds'][0]:p['tan_odds'][1]].strip()
        tan_odds = int(tan_odds_raw) / 10.0 if tan_odds_raw.isdigit() and int(tan_odds_raw) > 0 else ''

        if not kaisai_date.isdigit() or len(kaisai_date) != 8:
            return None

        _sx = SEX_CODE.get(rec[p['seibetsu'][0]:p['seibetsu'][1]].strip(), '')
        _ag = rec[p['nenrei'][0]:p['nenrei'][1]].strip()
        row = {
            'seibetsu': _sx,
            'nenrei': int(_ag) if _ag.isdigit() and int(_ag) > 0 else '',
            'kaisai_date': kaisai_date,
            'venue_cd':    venue_cd,
            'race_no':     race_no,
            'umaban':      umaban,
            'horse_name':  horse_name,
            'chakujun':    chakujun,
            'tan_odds':    tan_odds,
            # unverified fields default empty
            'jinryo': '', 'jockey_name': '', 'chokyoshi_name': '',
            'bataiju': '', 'bataiju_diff': '',
            'soha_time': '', 'last3f': '',
            'corner1': '', 'corner2': '', 'corner3': '', 'corner4': '',
        }

        if include_unverified and len(rec) >= 225:
            pu = SE_POS_UNVERIFIED
            row['jinryo']          = _safe_int_div(rec[pu['jinryo'][0]:pu['jinryo'][1]], 10)
            row['jockey_name']     = _safe_strip(rec[pu['jockey_name'][0]:pu['jockey_name'][1]])
            row['chokyoshi_name']  = _safe_strip(rec[pu['chokyoshi_name'][0]:pu['chokyoshi_name'][1]])
            bataiju_raw            = rec[pu['bataiju'][0]:pu['bataiju'][1]].strip()
            row['bataiju']         = int(bataiju_raw) if bataiju_raw.isdigit() else ''
            row['bataiju_diff']    = _safe_int_div(rec[pu['bataiju_diff'][0]:pu['bataiju_diff'][1]], 1)
            row['soha_time']       = _safe_int_div(rec[pu['soha_time'][0]:pu['soha_time'][1]], 1)
            row['last3f']          = _safe_int_div(rec[pu['last3f'][0]:pu['last3f'][1]], 10)
            for c, k in [('corner1','1角'),('corner2','2角'),('corner3','3角'),('corner4','4角')]:
                _v = _safe_strip(rec[pu[c][0]:pu[c][1]])
                # "00"/空 = 通過順なし(短距離の1・2角等)。学習側(master)も欠損=NaNなので空欄にする
                row[c] = int(_v) if _v.isdigit() and int(_v) > 0 else ''

        return row
    except Exception:
        return None


# ─────────────────────────────────────────────────────────
# プローブ
# ─────────────────────────────────────────────────────────
def probe_records(jv, n_se=3, n_ra=2, target_venue=None, target_race=None):
    """SEとRAの生バイトを表示してフィールド位置を確認する。"""
    buf  = " " * 110000
    size = 110000
    se_n = ra_n = 0
    needed_se = n_se
    needed_ra = n_ra

    while se_n < needed_se or ra_n < needed_ra:
        ret, data, sz, fname = jv.JVRead(buf, size, "")
        if ret == 0:
            print("[EOF]")
            break
        if ret == -1:
            continue
        if ret == -3:
            time.sleep(0.05)
            continue
        if ret < 0:
            print(f"[JVRead error {ret}]")
            break

        rt = data[:2].strip()

        if rt == "SE" and se_n < needed_se:
            # フィルタ: venue/race指定あり
            v = data[19:21].strip()
            r = data[25:27].strip()
            if target_venue and v != target_venue:
                continue
            if target_race and r != target_race:
                continue

            kd = data[11:19] + ''  # year+mmdd
            print(f"\n{'='*70}")
            print(f"[SE #{se_n+1}]  日付={data[11:19]}  会場={v}  レース={r}  馬番={data[28:30]}  馬名={data[40:58].strip()}")
            print(f"  着順[212:214]={repr(data[212:214])}  オッズ[237:241]={repr(data[237:241])}")
            print(f"{'='*70}")
            print(f"{'オフセット':>10}  値")
            # 主要範囲を詳細表示
            ranges = [(0, 60, "ヘッダ～馬名", 10),
                      (58, 175, "馬名後〜斤量前（騎手/調教師/馬主）", 5),
                      (170, 280, "タイム・コーナー・着順推定域", 10),
                      (275, 500, "レコード後半", 10)]
            shown = set()
            for entry in ranges:
                start, end, label, step = entry
                end = min(end, ret)
                if start >= end: continue
                print(f"\n  --- {label} [{start}:{end}] ---")
                for i in range(start, end, step):
                    chunk = data[i:min(i+step, end)]
                    if i in shown: continue
                    shown.update(range(i, i+step))
                    try:
                        encoded = chunk.encode('cp932', errors='replace').hex()
                    except Exception:
                        encoded = '?'
                    print(f"  [{i:03d}:{min(i+step,end):03d}]  {repr(chunk):<35} hex={encoded}")
            se_n += 1

        elif rt == "RA" and ra_n < needed_ra:
            v = data[19:21].strip()
            r = data[25:27].strip()
            if target_venue and v != target_venue:
                continue
            if target_race and r != target_race:
                continue

            print(f"\n{'='*70}")
            print(f"[RA #{ra_n+1}]  日付={data[11:19]}  会場={v}  レース={r}")
            print(f"  距離[558:562]={repr(data[558:562])}  コース[566:568]={repr(data[566:568])}")
            print(f"  馬場状態 芝[749]={repr(data[749:750])} ダ[750]={repr(data[750:751])} 開催回[21:23]={repr(data[21:23])} 日目[23:25]={repr(data[23:25])}")
            print(f"{'='*70}")
            # RA: 550-600 range
            for i in range(550, min(610, ret), 10):
                chunk = data[i:min(i+10, ret)]
                try:
                    encoded = chunk.encode('cp932', errors='replace').hex()
                except Exception:
                    encoded = '?'
                print(f"  [{i:03d}:{min(i+10,ret):03d}]  {repr(chunk):<35} hex={encoded}")
            ra_n += 1


# ─────────────────────────────────────────────────────────
# メイン取得ロジック
# ─────────────────────────────────────────────────────────
def fetch_range(jv, from_date, to_date, skip_dates=None, setup_mode=1):
    """JVOpen(RACE) → SE/RA 読み取り → {日付: [rows]} を返す。"""
    from_dt = from_date + "000000"
    rc, readcnt, dldcnt, lts = jv.JVOpen("RACE", from_dt, setup_mode, 0, 0, "")
    print(f"JVOpen(RACE): rc={rc} readcnt={readcnt} dldcnt={dldcnt} mode={setup_mode}")
    if rc < 0:
        if rc == -1:
            from_dt_prev = (from_date[:6] + "01" + "000000")
            print(f"  rc=-1: 開始日を {from_date[:6]}01 に変更してリトライ")
            jv.JVClose()
            rc, readcnt, dldcnt, lts = jv.JVOpen("RACE", from_dt_prev, setup_mode, 0, 0, "")
            print(f"  JVOpen retry: rc={rc} readcnt={readcnt}")
        if rc == -202 and setup_mode == 1:
            print(f"  rc=-202: SetupMode=2 (全件) でリトライ")
            jv.JVClose()
            rc, readcnt, dldcnt, lts = jv.JVOpen("RACE", from_dt, 2, 0, 0, "")
            print(f"  JVOpen mode=2 retry: rc={rc} readcnt={readcnt}")
        if rc < 0:
            raise RuntimeError(f"JVOpen失敗 rc={rc}")

    buf  = " " * 110000
    size = 110000

    race_info = {}   # (kd, venue_cd, race_no) → RA data
    daily     = defaultdict(list)
    n_se = n_ra = n_skip = n_se_skipped_incremental = 0

    print(f"読み込み中 {from_date}〜{to_date} ...")
    while True:
        try:
            ret, data, sz, fname = jv.JVRead(buf, size, "")
        except Exception as e:
            print(f"JVRead例外: {e}")
            break
        if ret == 0:
            print("EOF")
            break
        if ret == -1:
            continue
        if ret == -3:
            time.sleep(0.05)
            continue
        if ret == -203:
            # SetupMode=2 でダウンロード中の場合はリトライ
            time.sleep(2)
            continue
        if ret < 0:
            print(f"JVRead error {ret}")
            break

        rt = data[:2].strip()

        if rt == "RA":
            ra = parse_ra(data)
            if ra and from_date <= ra['kaisai_date'] <= to_date:
                key = (ra['kaisai_date'], ra['venue_cd'], ra['race_no'])
                race_info[key] = ra
                n_ra += 1

        elif rt == "SE":
            se = parse_se(data, include_unverified=True)
            if se is None:
                continue
            kd = se['kaisai_date']
            if kd < from_date or kd > to_date:
                continue
            if skip_dates and kd in skip_dates:
                n_se_skipped_incremental += 1
                continue
            key  = (kd, se['venue_cd'], se['race_no'])
            ra   = race_info.get(key, {})
            venue_name = JYO_NAME.get(se['venue_cd'], se['venue_cd'])

            daily[kd].append({
                '日付':        kd,
                '会場コード':  se['venue_cd'],
                '会場':        venue_name,
                'レースNo':    se['race_no'],
                'レース名':    ra.get('kyoso_meisho', ''),
                '距離':        ra.get('distance', ''),
                '芝ダ':        ra.get('surface', ''),
                '馬場状態':    ra.get('baba_state', ''),
                '開催回':      ra.get('kai', ''),
                '日目':        ra.get('nichime', ''),
                'クラス_rank_raw': ra.get('class_rank', ''),
                '頭数':        '',  # 後でレースごとに集計
                '馬番':        se['umaban'],
                '馬名':        se['horse_name'],
                '着順':        se['chakujun'],
                '単勝オッズ':  se['tan_odds'],
                '斤量':        se['jinryo'],
                '騎手名':      se['jockey_name'],
                '調教師':      se['chokyoshi_name'],
                '馬体重':      se['bataiju'],
                '馬体重変化':  se['bataiju_diff'],
                '性別':        se['seibetsu'],
                '年齢':        se['nenrei'],
                '走破タイム':  se['soha_time'],
                '上り3F':      se['last3f'],
                '1角':         se['corner1'],
                '2角':         se['corner2'],
                '3角':         se['corner3'],
                '4角':         se['corner4'],
            })
            n_se += 1
        else:
            n_skip += 1

    jv.JVClose()
    print(f"SE: {n_se}件 / RA: {n_ra}件 / その他: {n_skip}件"
          f"（うち増分スキップ: {n_se_skipped_incremental}件）")

    # 頭数を補完
    for kd, rows in daily.items():
        from itertools import groupby
        rows_sorted = sorted(rows, key=lambda r: (r['会場コード'], r['レースNo']))
        for _, grp in groupby(rows_sorted, key=lambda r: (r['会場コード'], r['レースNo'])):
            grp_list = list(grp)
            tosu = len(grp_list)
            for row in grp_list:
                row['頭数'] = tosu

    return daily, n_se_skipped_incremental


def save_daily(daily):
    os.makedirs(OUT_DIR, exist_ok=True)
    total = 0
    for kd in sorted(daily.keys()):
        out_path = os.path.join(OUT_DIR, f'{kd}.csv')
        rows = daily[kd]
        with open(out_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        total += len(rows)
    print(f"保存: {len(daily)}日  {total}行 → {OUT_DIR}/")
    return total


# ─────────────────────────────────────────────────────────
# エントリポイント
# ─────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description='JV-Link 過去レース結果フェッチャー')
    ap.add_argument('--from',        dest='from_date',  default='20130101')
    ap.add_argument('--to',          dest='to_date',    default='20991231')
    ap.add_argument('--incremental', action='store_true',
                    help='すでに存在する日付をスキップ')
    ap.add_argument('--full-setup', action='store_true',
                    help='JVOpen SetupMode=2 (全件) で強制再取得')
    ap.add_argument('--probe',       action='store_true',
                    help='SE/RAレコード生データを表示して終了')
    ap.add_argument('--probe-race',  nargs=3,
                    metavar=('YYYYMMDD', '会場コード', 'レースNo'),
                    help='特定レースのSEを詳細表示 (例: 20260420 06 11)')
    args = ap.parse_args()

    from jvlink_com import get_jvlink
    jv = get_jvlink()
    rc = jv.JVInit("UNKNOWN")
    print(f"JVInit: {rc}")
    if rc != 0:
        print("JVInit失敗。ターゲットFrontierが起動しているか確認してください。")
        # exit code 2 = 「ターゲットFrontier未起動」等JV-Link接続不可を明示。
        # 呼び出し元(auto_weekly_update.py)がこれを「失敗」ではなく
        # 「スキップ」として区別できるようにするため、他の異常系(1)と分ける。
        sys.exit(2)

    if args.probe:
        from_dt = args.from_date + "000000"
        rc2, _, _, _ = jv.JVOpen("RACE", from_dt, 1, 0, 0, "")
        if rc2 < 0:
            print(f"JVOpen失敗 rc={rc2}")
            sys.exit(1)
        probe_records(jv, n_se=3, n_ra=2)
        return

    if args.probe_race:
        target_date, target_venue, target_race = args.probe_race
        from_dt = target_date + "000000"
        rc2, _, _, _ = jv.JVOpen("RACE", from_dt, 1, 0, 0, "")
        if rc2 < 0:
            print(f"JVOpen失敗 rc={rc2}")
            sys.exit(1)
        probe_records(jv, n_se=20, n_ra=5,
                      target_venue=target_venue.zfill(2),
                      target_race=target_race.zfill(2))
        return

    # 増分モード: 既存ファイルをスキップ
    # ただしJV-Linkは結果確定に数日のタイムラグがあり、直近の日付は
    # 着順が未確定（0埋め）の予定段階レコードのまま保存されていることがある。
    # そのようなファイルはスキップ対象から外し、結果が確定するまで毎回再取得する
    # （2026-09-06発覚: 未確定データがresults_supplement.csvに混入し、
    #  netkeiba由来のカードデータを壊す原因になった）。
    skip_dates = set()
    n_pending = 0
    if args.incremental:
        existing = _glob.glob(os.path.join(OUT_DIR, '????????.csv'))
        for f in existing:
            stem = os.path.basename(f).replace('.csv', '')
            try:
                with open(f, encoding='utf-8') as _f:
                    _reader = csv.DictReader(_f)
                    _chakujun = [row.get('着順', '') for row in _reader]
                _n = len(_chakujun)
                _n_zero = sum(1 for c in _chakujun if str(c).strip() in ('0', '00'))
                if _n > 0 and _n_zero / _n >= 0.9:
                    n_pending += 1
                    continue
            except Exception:
                pass
            skip_dates.add(stem)
        print(f"既存: {len(skip_dates)}日をスキップ" +
              (f"（未確定{n_pending}日は再取得対象）" if n_pending else ""))

    setup_mode = 2 if args.full_setup else 1
    daily, n_se_skipped_incremental = fetch_range(jv, args.from_date, args.to_date, skip_dates, setup_mode)

    if not daily:
        if args.incremental and n_se_skipped_incremental > 0:
            # 増分モードで新規データが1件もない＝既に最新まで取得済み。異常ではない。
            print("新規データなし（既に最新まで取得済み）。")
            sys.exit(0)
        print("データが取れませんでした。")
        sys.exit(1)

    save_daily(daily)

    # サンプル表示
    first_date = sorted(daily.keys())[0]
    print(f"\nサンプル ({first_date}) 先頭5行:")
    for r in daily[first_date][:5]:
        print(f"  {r['会場']}{r['レースNo']}R  馬番{r['馬番']}  {r['馬名']}  "
              f"着={r['着順']}  騎手={r['騎手名']}  調教師={r['調教師']}  "
              f"距離={r['距離']}{r['芝ダ']}  斤量={r['斤量']}  "
              f"馬体重={r['馬体重']}  走破={r['走破タイム']}  上り={r['上り3F']}")

    print("\n--- 未確認フィールド確認 ---")
    print("上記サンプルで 斤量/馬体重/走破タイム/上り3F が正しい値か確認してください。")
    print("違う場合は SE_POS_UNVERIFIED の該当位置を修正して再実行してください。")
    print("詳細確認: python src/fetch.py --probe-race YYYYMMDD 会場コード レースNo")


if __name__ == '__main__':
    main()
