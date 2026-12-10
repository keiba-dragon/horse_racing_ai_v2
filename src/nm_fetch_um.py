# coding: utf-8
r"""nm_fetch_um.py - JV-Link の競走馬マスタ(UM, DIFN)から (血統登録番号, 馬名, 生年月日) を取り、 csv に書く(32bit python)。
  指定日以降に更新された馬だけが対象(出走した馬は更新される)。 位置: 血統登録番号[11:21] 生年月日[38:46] 馬名[46:82](全角18字) 。
  C:\Python312-32\python.exe src/nm_fetch_um.py 20260301 出力csv"""
import sys, time, csv
sys.path.insert(0, r'C:\horse_racing_ai_v2\src')
from jvlink_com import get_jvlink
frm = sys.argv[1]; out = sys.argv[2]; opt = int(sys.argv[3]) if len(sys.argv) > 3 else 1
jv = get_jvlink(); print('JVInit', jv.JVInit('UNKNOWN'), flush=True)
rc, readcnt, dldcnt, lts = jv.JVOpen('DIFN', frm + '000000', opt, 0, 0, '')
print('JVOpen rc', rc, 'readcnt', readcnt, 'dldcnt', dldcnt, flush=True)
if rc < 0:
    sys.exit(1)
buf = ' ' * 110000; rows = {}; n = 0; t0 = time.time(); last = time.time()
while True:
    ret, data, sz, fname = jv.JVRead(buf, 110000, '')
    if ret == 0: break
    if ret == -1: continue
    if ret == -3: time.sleep(0.05); continue
    if ret == -203: time.sleep(1); continue
    if ret < 0: print('JVRead', ret); break
    if data[:2] == 'UM':
        n += 1
        k = data[11:21]; b = data[38:46]
        if k.strip() and b.isdigit():
            rows[k] = (k, data[46:64].replace('\u3000', '').strip(), b, data[3:11])
    if time.time() - last > 30:
        print(f'  ... UM {n}件 ({time.time()-t0:.0f}s)', flush=True); last = time.time()
jv.JVClose()
with open(out, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f); w.writerow(['血統登録番号', '馬名S', '生年月日', 'UM作成日']); w.writerows(rows.values())
print('UM', n, '件 / 異なる馬', len(rows), f'({time.time()-t0:.0f}s)', flush=True)
