# -*- coding: utf-8 -*-
"""
週次自動更新: JV-Linkから結果を取得してparquetを再生成する。

使い方:
  python src/auto_weekly_update.py            # fetch + 変換 + parquet再生成
  python src/auto_weekly_update.py --no-fetch # fetch済みのresultsを変換するだけ

月曜 06:00 にタスクスケジューラから実行する想定。
ターゲットFrontier（JV-Link）が起動している必要がある。
"""
import sys, io, os, subprocess, argparse, glob as _glob
from datetime import datetime
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notify
import data_health

UM_DATA_DIR    = r'C:\TFJV\UM_DATA'
MASTER_HORSE   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              'data', 'raw', 'master', 'master_horse.csv')
UM_REC_LEN     = 1609  # bytes per UM record in TARGET Frontier local DB

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

BASE_DIR         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR      = os.path.join(BASE_DIR, 'data', 'raw', 'results')
OVERSEAS_DIR     = os.path.join(BASE_DIR, 'data', 'raw', 'overseas')
SUPPLEMENT_PATH  = os.path.join(BASE_DIR, 'data', 'raw', 'master', 'results_supplement.csv')
OVERSEAS_SUPP    = os.path.join(BASE_DIR, 'data', 'raw', 'master', 'overseas_supplement.csv')
PARQUET_PATH     = os.path.join(BASE_DIR, 'data', 'processed', 'all_venues_features.parquet')
MAKE_FEATURES    = os.path.join(BASE_DIR, 'src', '01_make_features.py')
FETCH_SCRIPT     = os.path.join(BASE_DIR, 'src', 'fetch.py')
FETCH_OVERSEAS   = os.path.join(BASE_DIR, 'src', 'fetch_overseas.py')
TRAIN_CLOGIT     = os.path.join(BASE_DIR, 'src', 'save_conditional_logit.py')
TRAIN_FINAL      = os.path.join(BASE_DIR, 'src', 'save_final_model.py')

# JV-Link (JVDTLab.JVLink) は32bit専用のCOMコンポーネントで、64bit Pythonからは
# 「クラスが登録されていません」で失敗する（2026-09-06 JV-Link 5.0.0への更新後に確認）。
# fetch.py / fetch_overseas.py などJV-Linkに直接触れるスクリプトだけ32bit Pythonで実行する。
PY32_EXE = r'C:\Python312-32\python.exe'
FETCH_PYTHON = PY32_EXE if os.path.exists(PY32_EXE) else sys.executable


def sec_to_jravan(t):
    """走破タイム (小数秒) → clean_race_time が読める整数形式 (1分11秒0 → 1110)"""
    try:
        t = float(t)
        if pd.isna(t) or t <= 0:
            return np.nan
        m = int(t // 60)
        s = t % 60
        return int(m * 1000 + round(s * 10))
    except Exception:
        return np.nan


def jravan_to_sec(v):
    """JRA-VAN整数形式 → 秒 (1458 → 105.8)"""
    try:
        v = int(float(v))
        if v <= 0: return np.nan
        return (v // 1000) * 60 + (v % 1000) / 10
    except Exception:
        return np.nan


def calc_pace_metrics(df):
    """走破タイム・上り3F・距離 からペース指標を計算して列を追加する。"""
    dist_num = df['距離'].astype(str).str.extract(r'(\d+)')[0].pipe(pd.to_numeric, errors='coerce')
    soha_sec = df['走破タイム'].apply(jravan_to_sec)
    last3f   = pd.to_numeric(df['上り3F'], errors='coerce')
    first_sec = soha_sec - last3f
    denom     = dist_num - 600

    df['Ave-3F']         = np.where(denom > 0,    first_sec * 600 / denom, np.nan)
    df['PCI']            = np.where(last3f > 0,   50 + (df['Ave-3F'] - last3f) / last3f * 100, np.nan)
    df['平均速度']        = np.where(soha_sec > 0, dist_num / soha_sec * 3.6, np.nan)
    df['-3F平均速度']     = np.where(first_sec > 0, (dist_num - 600) / first_sec * 3.6, np.nan)
    df['上り3F平均速度']  = np.where(last3f > 0,   600 / last3f * 3.6, np.nan)
    return df


def estimate_style_num(pos4, tosu):
    """4角通過順と頭数から脚質_num を推定 (0=逃げ 1=先行 2=差し 3=追込)"""
    try:
        p, n = float(pos4), float(tosu)
        if pd.isna(p) or pd.isna(n) or n <= 0:
            return np.nan
        r = p / n
        if r <= 0.20: return 0.0
        if r <= 0.40: return 1.0
        if r <= 0.70: return 2.0
        return 3.0
    except Exception:
        return np.nan


def _um_extract_name(rec_bytes, byte_start):
    """UM レコードのバイト位置から馬名を抽出（Shift-JIS 36バイト、空白除去）。"""
    b = rec_bytes[byte_start:byte_start + 36]
    try:
        return b.decode('cp932', errors='replace').replace('　', '').strip()
    except Exception:
        return ''


def update_master_horse():
    """C:\\TFJV\\UM_DATA の UM*.DAT から新馬を master_horse.csv に追記する。"""
    if not os.path.isdir(UM_DATA_DIR):
        print('  UM_DATA ディレクトリが見つかりません。スキップします。')
        return 0

    # 現在の master_horse の馬名セット
    known_horses: set = set()
    if os.path.exists(MASTER_HORSE):
        try:
            mh = pd.read_csv(MASTER_HORSE, usecols=['馬名S'], low_memory=False,
                             encoding='cp932')
        except Exception:
            mh = pd.read_csv(MASTER_HORSE, usecols=['馬名S'], low_memory=False)
        known_horses = set(mh['馬名S'].dropna().unique())
    print(f'  master_horse 既存馬数: {len(known_horses):,}')

    new_rows = []
    scan_years = range(2020, 2026)  # 近年デビュー馬をカバー

    for year in scan_years:
        year_dir = os.path.join(UM_DATA_DIR, str(year))
        if not os.path.isdir(year_dir):
            continue
        for dat_path in sorted(_glob.glob(os.path.join(year_dir, 'UM*.DAT'))):
            try:
                with open(dat_path, 'rb') as f:
                    raw = f.read()
            except Exception as e:
                print(f'  読込失敗: {dat_path}: {e}')
                continue
            for offset in range(0, len(raw) - UM_REC_LEN + 1, UM_REC_LEN):
                rec = raw[offset:offset + UM_REC_LEN]
                if rec[:2] != b'UM':
                    continue
                horse = _um_extract_name(rec, 46)
                if not horse or horse in known_horses:
                    continue
                sire     = _um_extract_name(rec, 214)
                dam_sire = _um_extract_name(rec, 398)
                new_rows.append({'馬名S': horse, '種牡馬': sire, '母父馬': dam_sire})
                known_horses.add(horse)

    if not new_rows:
        print('  新規馬なし')
        return 0

    df_new = pd.DataFrame(new_rows)

    if os.path.exists(MASTER_HORSE):
        # 既存ファイルの列構造を読んで全列を揃える（列順ミスを防ぐ）
        try:
            existing_cols = pd.read_csv(MASTER_HORSE, nrows=0, encoding='cp932').columns.tolist()
        except Exception:
            existing_cols = pd.read_csv(MASTER_HORSE, nrows=0).columns.tolist()
        import numpy as np
        for col in existing_cols:
            if col not in df_new.columns:
                df_new[col] = np.nan
        df_new = df_new[existing_cols]
        df_new.to_csv(MASTER_HORSE, mode='a', header=False, index=False,
                      encoding='cp932', errors='replace')
    else:
        df_new.to_csv(MASTER_HORSE, mode='w', header=True, index=False,
                      encoding='cp932', errors='replace')

    print(f'  master_horse 更新: +{len(df_new):,}頭')
    return len(df_new)


def update_horse_birth():
    """JV-Link の競走馬マスタ(UM)から直近3週間に更新された馬の生年月日を取り、 horse_birth.csv に追記する(特徴「生後日数」用, 2026-12-10)。
    失敗しても週次更新は続ける(その週に初出走の馬の生後日数が欠損になるだけ)。"""
    try:
        from datetime import timedelta
        frm = (datetime.now() - timedelta(days=21)).strftime('%Y%m%d')
        tmp = os.path.join(BASE_DIR, 'data', 'raw', 'misc', 'um_recent.csv')
        r = subprocess.run([FETCH_PYTHON, os.path.join(BASE_DIR, 'src', 'nm_fetch_um.py'), frm, tmp], cwd=BASE_DIR)
        if r.returncode != 0 or not os.path.exists(tmp):
            print(f'  WARNING: UM取得に失敗(rc={r.returncode})。 horse_birth.csv は更新しません。')
            return
        r = subprocess.run([sys.executable, os.path.join(BASE_DIR, 'src', 'nm_build_horse_birth.py'), tmp], cwd=BASE_DIR)
        if r.returncode != 0:
            print(f'  WARNING: horse_birth.csv の更新に失敗(rc={r.returncode})。')
    except Exception as e:
        print(f'  WARNING: 生年月日の更新でエラー(続行): {e}')


def run_fetch():
    """fetch.py --incremental を実行してdata/raw/results/に保存。
    戻り値: notify.STATUS_OK / STATUS_JVLINK_UNAVAILABLE / STATUS_ERROR
    （fetch.py はターゲットFrontier未起動時にexit code 2を返す。他の異常は1。）
    """
    print(f'  fetch.py --incremental を実行中...')
    r = subprocess.run(
        [FETCH_PYTHON, FETCH_SCRIPT, '--incremental'],
        cwd=BASE_DIR
    )
    if r.returncode == 0:
        return notify.STATUS_OK
    if r.returncode == 2:
        return notify.STATUS_JVLINK_UNAVAILABLE
    return notify.STATUS_ERROR


def run_fetch_overseas():
    """fetch_overseas.py --incremental を実行してdata/raw/overseas/に保存。"""
    print(f'  fetch_overseas.py --incremental を実行中...')
    r = subprocess.run(
        [FETCH_PYTHON, FETCH_OVERSEAS, '--incremental'],
        cwd=BASE_DIR
    )
    if r.returncode != 0:
        print('  海外競走フェッチ失敗（未購読の場合は正常）。スキップします。')
        return False
    return True


def convert_overseas():
    """data/raw/overseas/YYYYMMDD.csv → overseas_supplement.csv に変換・追記。"""
    existing_max = 0
    if os.path.exists(OVERSEAS_SUPP):
        try:
            df_ex = pd.read_csv(OVERSEAS_SUPP, usecols=['日付'], low_memory=False)
            v = pd.to_numeric(df_ex['日付'], errors='coerce').max()
            if pd.notna(v):
                existing_max = int(v)
        except Exception:
            pass
    if existing_max:
        print(f'  既存overseas_supplement 最終日付: {existing_max}')

    if not os.path.isdir(OVERSEAS_DIR):
        print('  overseas/ ディレクトリなし。スキップ。')
        return 0

    result_files = sorted(_glob.glob(os.path.join(OVERSEAS_DIR, '????????.csv')))
    new_frames = []

    for fp in result_files:
        stem = os.path.basename(fp).replace('.csv', '')
        if len(stem) != 8 or not stem.isdigit():
            continue
        year, mmdd = int(stem[:4]), int(stem[4:])
        date_num = (year - 2000) * 10000 + mmdd

        if date_num <= existing_max:
            # 既存日付でも、取り込み済みが未確定スタブ（着順0埋め）のままで、
            # 生データ側が確定していれば置き換える（2026-10-04発覚: 9/5・9/6が9/6夜の
            # 未確定スタブのまま約1ヶ月残り、前走特徴量が丸ごと欠損していた）。
            try:
                _pk = pd.read_csv(fp, encoding='utf-8', usecols=['着順'])
                _new_conf = int(pd.to_numeric(_pk['着順'], errors='coerce').gt(0).sum())
            except Exception:
                continue
            if _new_conf <= existing_conf.get(date_num, 0):
                continue
            replace_dates.add(date_num)
            print(f'  {stem}: 既存の確定{existing_conf.get(date_num, 0)}件 → {_new_conf}件に増えたため置き換え')

        try:
            df = pd.read_csv(fp, encoding='utf-8', low_memory=False)
        except Exception:
            continue

        if df.empty:
            continue

        df = df.rename(columns={
            '馬名':    '馬名S',
            'レースNo': 'Ｒ',
        })
        df['日付'] = date_num
        df['_overseas'] = 1

        if '距離' in df.columns and '芝ダ' in df.columns:
            _surf = df['芝ダ'].astype(str).str.strip()
            _dist = df['距離'].astype(str).str.strip()
            df['距離'] = _surf + _dist

        new_frames.append(df)
        print(f'  overseas {stem}: {len(df)}行')

    if not new_frames:
        print('  海外新規データなし')
        return 0

    df_new = pd.concat(new_frames, ignore_index=True)
    mode   = 'a' if existing_max > 0 and os.path.exists(OVERSEAS_SUPP) else 'w'
    header = (mode == 'w')
    df_new.to_csv(OVERSEAS_SUPP, mode=mode, header=header, index=False, encoding='utf-8')
    print(f'  overseas_supplement 更新: +{len(df_new):,}行 (mode={mode})')
    return len(df_new)


def _known_courses():
    """履歴parquetから (会場コード, 芝ダ, 距離) の既知の組み合わせを作る。 無ければ None(コース照合は飛ばす)。"""
    try:
        if os.path.exists(PARQUET_PATH):
            h = pd.read_parquet(PARQUET_PATH, columns=['日付_num', '今回_会場', '芝・ダ', '今回_距離_m'])
            return data_health.known_courses(h)
    except Exception as e:
        print(f'  [健全性] コース照合の準備に失敗(照合なしで続行): {e}')
    return None


def _health_gate(df, label, features=False):
    """data_health の結果を表示し、warnは通知、errorは UpdateFailure で止める。"""
    problems = data_health.check_features(df) if features else data_health.check_results(df, _known_courses())
    errs, warns = data_health.report(problems, label)
    if warns:
        notify.notify_discord('⚠️ 競馬AI データ健全性 警告\n' + data_health.format_for_notify(warns, label))
    if errs:
        if os.environ.get('KEIBA_SKIP_HEALTH') == '1':
            print('  [健全性] KEIBA_SKIP_HEALTH=1 のため error を無視して続行')
            return
        raise UpdateFailure(f'データ健全性チェックで異常を検出したため {label} を取り込まず停止しました。\n'
                            + data_health.format_for_notify(errs, label))


def convert_results():
    """data/raw/results/YYYYMMDD.csv → results_supplement.csv に変換・追記。"""
    existing_max = 0
    existing_conf = {}   # 日付(YYMMDD) -> supplement内の「着順>0（確定）」行数
    if os.path.exists(SUPPLEMENT_PATH):
        try:
            df_ex = pd.read_csv(SUPPLEMENT_PATH, usecols=['日付', '着順'], low_memory=False)
            _d = pd.to_numeric(df_ex['日付'], errors='coerce')
            v = _d.max()
            if pd.notna(v):
                existing_max = int(v)
            _c = pd.to_numeric(df_ex['着順'], errors='coerce')
            existing_conf = _c.gt(0).groupby(_d).sum().astype(int).to_dict()
        except Exception:
            pass
    replace_dates = set()   # 既存日付だが、より確定した結果で置き換える日付
    if existing_max:
        print(f'  既存supplement 最終日付: {existing_max}')

    result_files = sorted(_glob.glob(os.path.join(RESULTS_DIR, '????????.csv')))
    new_frames = []

    for fp in result_files:
        stem = os.path.basename(fp).replace('.csv', '')   # '20260510'
        if len(stem) != 8 or not stem.isdigit():
            continue
        year, mmdd = int(stem[:4]), int(stem[4:])
        date_num = (year - 2000) * 10000 + mmdd           # 260510

        if date_num <= existing_max:
            # 既存日付でも、取り込み済みが未確定スタブ（着順0埋め）のままで、
            # 生データ側が確定していれば置き換える（2026-10-04発覚: 9/5・9/6が9/6夜の
            # 未確定スタブのまま約1ヶ月残り、前走特徴量が丸ごと欠損していた）。
            try:
                _pk = pd.read_csv(fp, encoding='utf-8', usecols=['着順'])
                _new_conf = int(pd.to_numeric(_pk['着順'], errors='coerce').gt(0).sum())
            except Exception:
                continue
            if _new_conf <= existing_conf.get(date_num, 0):
                continue
            replace_dates.add(date_num)
            print(f'  {stem}: 既存の確定{existing_conf.get(date_num, 0)}件 → {_new_conf}件に増えたため置き換え')

        try:
            df = pd.read_csv(fp, encoding='utf-8', low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(fp, encoding='cp932', low_memory=False)

        if df.empty:
            continue

        # JV-Linkは結果確定に数日のタイムラグがあり、直近の日付は「着順」が
        # 未確定（0埋め）の予定段階レコードのまま返ってくることがある
        # （2026-09-06発覚: レース未実施のカードと同じ開催コードで混在し、
        #  netkeiba由来のcard_extra.csvを上書きして開催・レース名が壊れた）。
        # ほぼ全頭が着順0＝未確定とみなし、確定するまで取り込みを見送る。
        if '着順' in df.columns:
            _cj = pd.to_numeric(df['着順'], errors='coerce')
            if len(df) > 0 and (_cj == 0).mean() >= 0.9:
                print(f'  {stem}: 着順が未確定（{(_cj==0).sum()}/{len(df)}頭が0）→ 今回は取り込みを見送り')
                continue

        # ── 列名マッピング ──
        df = df.rename(columns={
            '馬名':      '馬名S',
            '芝ダ':      '芝・ダ',
            '馬体重変化': '馬体重増減',
            'レースNo':  'Ｒ',
            '騎手名':    '騎手',
        })
        # 中京の表記を履歴(master 2013〜2026-03)に合わせて「名」に統一(2026-12-10)。 新規行だけ「中京」だと、会場名で引く特徴
        # (コース_先行有利度・同会場成績・会場別の基準)が履歴とつながらず、中京の行だけ欠損・別会場扱いになっていた。
        if '会場' in df.columns:
            df['会場'] = df['会場'].replace({'中京': '名'})
        # results_supplement.csv の既存30列スキーマに無い列は落とす
        # （'レース名'はfetch.pyの出力に含まれるが supplement 側は保持しない列。
        #  残すと追記のたびに列数がずれてCSVが壊れる: 2026-09-06 発覚）
        # 2026-12-08: 開催(回+場+日目。例 "2東5")を fetch.py の 開催回/日目 から作る。 supplementに開催が無いと
        # 01_make_features が「会場コード_R」(例 "5_1")という合成キーを作り、会場別の基準が会場ごとにならなかった。
        # 障害は fetch.py がレース名の先頭に「障害」を付けて返す → レース名は障害の行だけ supplement に残す(平地は従来どおり持たない)。
        if {'開催回', '日目', '会場'}.issubset(df.columns):
            _kai = pd.to_numeric(df['開催回'], errors='coerce')
            _day = pd.to_numeric(df['日目'], errors='coerce')
            _ok = _kai.notna() & _day.notna()
            df['開催'] = None
            df.loc[_ok, '開催'] = (_kai[_ok].astype(int).astype(str) + df.loc[_ok, '会場'].astype(str) + _day[_ok].astype(int).astype(str))
        if 'レース名' in df.columns:
            _hur = df['レース名'].astype(str).str.startswith('障害')
            df['レース名'] = df['レース名'].where(_hur, None)
        else:
            df['レース名'] = None
        df = df.drop(columns=['開催回', '日目'], errors='ignore')

        # 日付: YYYYMMDD → YYMMDD 整数
        df['日付'] = date_num

        # 距離: 数字のみ → "芝1600" 形式
        if '距離' in df.columns and '芝・ダ' in df.columns:
            _surf = df['芝・ダ'].astype(str).str.strip()
            _dist = df['距離'].astype(str).str.strip()
            df['距離'] = (_surf + _dist).where(_surf.isin(['芝', 'ダ']), None)   # 障害(芝ダ空)は距離も空

        # 走破タイム: fetch.pyがJRA-VAN整数形式で格納するため変換不要
        # (例: "1458" = 1:45.8 → そのまま使用)

        # 脚質_num: 4角通過順から推定
        if '4角' in df.columns and '頭数' in df.columns:
            df['脚質_num'] = df.apply(
                lambda r: estimate_style_num(r.get('4角'), r.get('頭数')), axis=1
            )

        # ペース指標: 走破タイム・上り3F・距離 から計算
        if {'走破タイム', '上り3F', '距離'}.issubset(df.columns):
            df = calc_pace_metrics(df)
        # RPCI: レース内のPCI平均（レースペース指標）
        if 'PCI' in df.columns and '会場コード' in df.columns and 'Ｒ' in df.columns:
            df['RPCI'] = df.groupby(['会場コード', 'Ｒ'])['PCI'].transform('mean').round(1)

        new_frames.append(df)
        print(f'  {stem}: {len(df)}行')

    if not new_frames:
        print('  新規データなし')
        return 0

    df_new = pd.concat(new_frames, ignore_index=True)

    # データ健全性チェック(2026-12-10): 開催・馬場・芝ダ・年齢性別・通過順などが壊れた行は supplement に入れず止める。
    # (2026-05〜11 に壊れた値が静かに入り続けた事故の再発防止。 意図して入れる場合だけ KEIBA_SKIP_HEALTH=1)
    _health_gate(df_new, 'supplement新規行')

    # 単純追記(mode='a')だと、新規データにだけ存在する列（例: クラス簡易）が
    # 混ざった際に列数がずれてCSVが壊れる（2026-09-06発覚・修復済みの不具合と同種）。
    # 既存データを読み込んでpandasのconcatで列を正しく揃えてから全体を書き直す。
    if existing_max > 0 and os.path.exists(SUPPLEMENT_PATH):
        existing = pd.read_csv(SUPPLEMENT_PATH, encoding='utf-8', low_memory=False)
        if replace_dates:
            existing = existing[~pd.to_numeric(existing['日付'], errors='coerce').isin(replace_dates)]
        combined = pd.concat([existing, df_new], ignore_index=True)
    else:
        combined = df_new
    combined.to_csv(SUPPLEMENT_PATH, index=False, encoding='utf-8')
    print(f'  supplement 更新: +{len(df_new):,}行 (全体書き直し, 総行数{len(combined):,})')
    return len(df_new)


PARQUET_BACKUP_DIR = os.path.join(BASE_DIR, 'data', 'processed', 'backup')
PARQUET_BACKUP_KEEP = 3


def _backup_parquet_if_exists():
    """上書き前に直近PARQUET_BACKUP_KEEP世代だけバックアップを残す。"""
    if not os.path.exists(PARQUET_PATH):
        return
    os.makedirs(PARQUET_BACKUP_DIR, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M')
    dst = os.path.join(PARQUET_BACKUP_DIR, f'all_venues_features_{ts}.parquet')
    import shutil
    shutil.copy2(PARQUET_PATH, dst)
    print(f'  バックアップ: {dst}')
    # 古い世代を削除
    backups = sorted(_glob.glob(os.path.join(PARQUET_BACKUP_DIR, 'all_venues_features_*.parquet')))
    for old in backups[:-PARQUET_BACKUP_KEEP]:
        try:
            os.remove(old)
        except OSError:
            pass


def rebuild_parquet():
    """01_make_features.py を実行してparquetを再生成する。
    上書き前に直近3世代だけバックアップを保持する。
    """
    print('  01_make_features.py を実行中（25〜30分）...')
    r = subprocess.run(
        [sys.executable, MAKE_FEATURES],
        cwd=BASE_DIR
    )
    if r.returncode != 0:
        return False
    # CSV → parquet 変換
    csv_path = os.path.join(BASE_DIR, 'data', 'processed', 'all_venues_features.csv')
    if os.path.exists(csv_path):
        import pandas as pd
        _df_feat = pd.read_csv(csv_path, low_memory=False)
        _health_gate(_df_feat, '特徴量(直近28日)', features=True)     # 異常なら parquet は置き換えない
        _backup_parquet_if_exists()
        print('  CSV → parquet 変換中...')
        _df_feat.to_parquet(PARQUET_PATH, index=False)
        del _df_feat
        print('  parquet 更新完了')
    return True


def retrain_model():
    """[無効化済み] clogit再学習 → roi_model.pkl 生成。

    このパイプラインは save_conditional_logit.py --dist-split なしのまま
    save_final_model.py (旧2セグメント・OOS ROI -12.55%のベースライン) を呼ぶため、
    実行すると本番の5セグメント個別チューニング済みモデル(models/roi_model.pkl)を
    無警告で古い劣化版に上書きしてしまう。CLAUDE.mdの比較ルール（新モデルは旧モデルと
    同条件で再評価してから初めて採用する）に反する自動実行のため、無効化する。

    5セグメントモデルの再学習は、引き続き各 save_*_2325.py / save_shiba_*_v*.py を
    手動で個別実行し、結果を確認してから反映すること。
    """
    print('  [SKIP] retrain_model() は安全のため無効化されています。')
    print('  5セグメントモデルの再学習は手動で save_*_2325.py 等を実行してください。')
    return True


def delete_parquet():
    if os.path.exists(PARQUET_PATH):
        os.remove(PARQUET_PATH)
        print('  parquet削除（次回予測時に再生成されます）')


class _Tee:
    """stdout/stderrを画面とログファイルの両方に書き出す。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


class UpdateFailure(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-fetch',   action='store_true', help='fetchをスキップ（変換・再生成のみ）')
    ap.add_argument('--no-rebuild', action='store_true', help='parquet再生成をスキップ（削除のみ）')
    ap.add_argument('--no-train',   action='store_true', help='モデル再学習をスキップ')
    ap.add_argument('--retry',      action='store_true',
                    help='火〜木の取り直し用。新規データなし・JV-Link未起動はDiscord通知/健全性記録をしない'
                         '（月曜の本実行が主、確定待ちの日を取り込むための追加実行）')
    args = ap.parse_args()

    log_dir = os.path.join(BASE_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'weekly_update_{ts}.log')
    log_f = open(log_path, 'w', encoding='utf-8')
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_stdout, log_f)
    sys.stderr = _Tee(orig_stderr, log_f)

    try:
        print('=' * 50)
        print(f'  競馬AI 週次自動更新  {datetime.now().strftime("%Y-%m-%d %H:%M")}')
        print('=' * 50)

        # Step 1: JV-Link fetch
        if not args.no_fetch:
            print('\n[1/4] JV-Link から結果を取得...')
            fetch_status = run_fetch()
            if fetch_status == notify.STATUS_JVLINK_UNAVAILABLE and args.retry:
                print('  [SKIP] ターゲットFrontier未起動（取り直しモードのため通知なし）')
                sys.stdout, sys.stderr = orig_stdout, orig_stderr
                log_f.close()
                return
            if fetch_status == notify.STATUS_JVLINK_UNAVAILABLE:
                entry = notify.record_health('weekly_update', notify.STATUS_JVLINK_UNAVAILABLE)
                n_consec = entry['consecutive_jvlink_unavailable']
                print(f'  [SKIP] ターゲットFrontier未起動のためJV-Link取得をスキップ（{n_consec}週連続）')
                notify.notify_discord(
                    f'⚠️ 競馬AI 週次自動更新: JV-Link取得スキップ（ターゲットFrontier未起動、{n_consec}週連続）\n'
                    f'ログ: {os.path.basename(log_path)}'
                )
                print('\n更新データなし（JV-Link未取得のため）。parquet・モデルはそのまま。')
                sys.stdout, sys.stderr = orig_stdout, orig_stderr
                log_f.close()
                return
            if fetch_status == notify.STATUS_ERROR:
                notify.record_health('weekly_update', notify.STATUS_ERROR)
                raise UpdateFailure('fetch失敗（ターゲットFrontier未起動以外の原因）。ログを確認してください。')
            print('\n[1b/4] 海外競走データを取得...')
            run_fetch_overseas()  # 失敗しても続行
        else:
            print('\n[1/4] fetch スキップ')

        # Step 2: 変換
        print('\n[2/4] results → supplement 変換...')
        n = convert_results()
        print('\n[2b/4] overseas → overseas_supplement 変換...')
        n_overseas = convert_overseas()

        # Step 2.5: master_horse 更新（新馬の種牡馬/母父馬を UM_DATA から追記）
        print('\n[2.5/4] master_horse 新馬追記...')
        update_master_horse()

        # Step 2.6: 競走馬マスタ(UM)の生年月日を horse_birth.csv に追記（生後日数の特徴用）
        print('\n[2.6/4] 生年月日(競走馬マスタ)を更新...')
        update_horse_birth()

        # Step 3: parquet 再生成
        # n==0（新規データなし）でも、parquet自体が存在しない場合は再生成する
        # （--no-rebuildでの検証実行等でparquetが削除されたまま、というケースの自己修復）
        if n > 0 or not os.path.exists(PARQUET_PATH):
            print('\n[3/5] parquet 再生成...')
            if args.no_rebuild:
                delete_parquet()
            else:
                if not rebuild_parquet():
                    raise UpdateFailure('01_make_features.py が失敗しました。手動で確認してください。')

            # Step 4: モデル再学習
            if not args.no_train:
                print('\n[4/5] モデル再学習...')
                if not retrain_model():
                    print('  WARNING: モデル再学習失敗。前回モデルのまま継続。')
            else:
                print('\n[4/5] モデル再学習 スキップ')

            print('\n[5/5] 完了。')
            notify.record_health('weekly_update', notify.STATUS_OK, detail=f'+{n}行')
            notify.notify_discord(f'✅ 競馬AI 週次自動更新 成功\n新規{n:,}行 追加\nログ: {os.path.basename(log_path)}')
        else:
            notify.record_health('weekly_update', notify.STATUS_OK, detail='新規データなし')
            print('\n更新データなし。parquet・モデルはそのまま。')
            notify.notify_discord('ℹ️ 競馬AI 週次自動更新: 新規データなし（正常終了）')

    except UpdateFailure as e:
        print(f'\n[ERROR] {e}')
        notify.record_health('weekly_update', notify.STATUS_ERROR, detail=str(e))
        notify.notify_discord(f'🚨 競馬AI 週次自動更新 失敗\n{e}\nログ: {os.path.basename(log_path)}')
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        log_f.close()
        sys.exit(1)
    except Exception as e:
        print(f'\n[ERROR] 予期しない例外: {e}')
        notify.record_health('weekly_update', notify.STATUS_ERROR, detail=str(e))
        notify.notify_discord(f'🚨 競馬AI 週次自動更新 失敗（予期しない例外）\n{e}\nログ: {os.path.basename(log_path)}')
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        log_f.close()
        sys.exit(1)
    else:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        log_f.close()


if __name__ == '__main__':
    main()
