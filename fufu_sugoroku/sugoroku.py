"""2026年 夫婦の一年振り返りすごろく

遊び方:  python sugoroku.py
  スペース / Enter / クリック … サイコロを振る・次へ（操作はこれだけ）
  R … 最初から   Esc … 終了   A … オート進行の切り替え
  （デバッグ）1〜6 … その目を出す

マスのできごとは同じフォルダの events.txt を書き換えてください。
必要なもの: Python 3.9+ と pygame（pip install pygame）
"""
import array
import math
import os
import random
import sys

import pygame

# ============================================================
# 調整用パラメーター（ここを変えれば遊び心地が変わる）
# ============================================================
PLAYER_NAMES = ["夫", "妻"]                  # 【プレイヤー名】
PLAYER_COLORS = [(40, 120, 200), (230, 90, 110)]  # 【コマの色】
TITLE = "2026年 夫婦の一年振り返りすごろく"
SCREEN_W, SCREEN_H = 1280, 720
FPS = 60
COLS = 8                 # 【盤面の列数】
ROLL_FRAMES = 30         # 【サイコロが回る時間】（フレーム）
ROLL_HITSTOP = 10        # 【出目が決まった瞬間の止め】
HOP_FRAMES = 9           # 【1マス跳ぶ時間】
HOP_HEIGHT = 22          # 【跳ぶ高さ】
SQUASH_FRAMES = 7        # 【着地の潰れが戻る時間】
CARD_POP_FRAMES = 8      # 【カードが出る時間】
AUTO_WAIT = 35           # 【オート時の待ち】
FONT_PATH = None         # 日本語が□になる場合は、ここに .ttf/.ttc のパスを書く

FONT_CANDIDATES = [
    "meiryo", "yugothic", "yugothicui", "msgothic",        # Windows
    "hiraginosans", "hiraginokakugothicpron", "hiraginokakugothicpro",  # macOS
    "notosanscjkjp", "notosansjp", "ipagothic", "ipapgothic", "takaogothic",
]

# 色
BG = (250, 244, 232)
INK = (60, 50, 45)
SUB_INK = (130, 115, 105)
SEASON = {  # 月ごとの面の色（冬・春・夏・秋）
    1: (214, 228, 245), 2: (214, 228, 245), 12: (214, 228, 245),
    3: (250, 222, 230), 4: (250, 222, 230), 5: (250, 222, 230),
    6: (214, 238, 218), 7: (214, 238, 218), 8: (214, 238, 218),
    9: (250, 228, 205), 10: (250, 228, 205), 11: (250, 228, 205),
}
GOOD = (60, 160, 90)
BAD = (205, 85, 70)
REST = (120, 110, 170)
AGAIN = (220, 150, 30)
GOLD = (230, 180, 40)

HERE = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# データ
# ============================================================
class Square:
    def __init__(self, month, text, effect=""):
        self.month = month
        self.text = text
        self.effect = effect.strip()

    @property
    def kind(self):
        e = self.effect
        if e.startswith("+"):
            return "good"
        if e.startswith("-"):
            return "bad"
        if e == "休み":
            return "rest"
        if e == "もう1回":
            return "again"
        return "none"

    def effect_label(self):
        e = self.effect
        if e.startswith("+"):
            return f"{e[1:]}マス進む"
        if e.startswith("-"):
            return f"{e[1:]}マス戻る"
        if e == "休み":
            return "1回休み"
        if e == "もう1回":
            return "もう1回ふれる"
        return ""


def load_squares():
    path = os.path.join(HERE, "events.txt")
    squares = [Square(1, "1月1日 スタート！")]
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = (line.split("|") + ["", "", ""])[:3]
                try:
                    month = int(parts[0])
                except ValueError:
                    continue
                e = parts[2].strip().replace("＋", "+").replace("－", "-").replace("ー", "-")
                if e and e[0] in "+-" and not e[1:].isdigit():
                    e = ""
                squares.append(Square(month, parts[1].strip(), e))
    except FileNotFoundError:
        print("events.txt が見つかりません。空の盤面で始めます。")
    squares.append(Square(12, "12月31日 ゴール！"))
    return squares


# ============================================================
# 音（ファイル不要、その場で合成）
# ============================================================
class Sounds:
    def __init__(self):
        self.ok = False
        try:
            pygame.mixer.init(44100, -16, 1, 512)
            self.rate, _, self.ch = pygame.mixer.get_init()
            self.ok = True
        except Exception:
            return
        self.tick = self._tone([900], 0.03, 0.25)
        self.stop = self._tone([520, 780], 0.12, 0.45, crack=True)
        self.hop = self._tone([660], 0.05, 0.25)
        self.land = self._tone([330, 495], 0.08, 0.35, crack=True)
        self.good = self._seq([(784, .07), (988, .07), (1319, .16)], 0.4)
        self.bad = self._seq([(392, .1), (311, .2)], 0.4)
        self.rest = self._seq([(523, .12), (392, .22)], 0.35)
        self.again = self._seq([(880, .06), (880, .06), (1175, .14)], 0.4)
        self.card = self._tone([1047, 1568], 0.12, 0.25)
        self.goal = self._seq([(523, .1), (659, .1), (784, .1), (1047, .35)], 0.45)

    def _samples(self, freqs, dur, vol, crack=False):
        n = int(self.rate * dur)
        out = []
        for i in range(n):
            t = i / self.rate
            env = math.exp(-5 * t / dur)  # アタック強め、残響ほどほど
            v = sum(math.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)
            if crack and i < self.rate * 0.006:
                v += random.uniform(-1, 1) * 0.8
            out.append(int(max(-1, min(1, v * env * vol)) * 32767))
        return out

    def _make(self, samples):
        if self.ch == 2:
            samples = [s for s in samples for _ in (0, 1)]
        return pygame.mixer.Sound(buffer=array.array("h", samples).tobytes())

    def _tone(self, freqs, dur, vol, crack=False):
        return self._make(self._samples(freqs, dur, vol, crack))

    def _seq(self, notes, vol):
        s = []
        for f, d in notes:
            s += self._samples([f, f * 2], d, vol)
        return self._make(s)

    def play(self, name):
        if self.ok:
            getattr(self, name).play()


# ============================================================
# 見た目の小物
# ============================================================
def load_font(size):
    if FONT_PATH:
        return pygame.font.Font(FONT_PATH, size)
    for name in FONT_CANDIDATES:
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def wrap(font, text, width, max_lines=99):
    lines, cur = [], ""
    for ch in text:
        if font.size(cur + ch)[0] > width and ch not in "。、」）！？…ーっゃゅょ":
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and font.size(last + "…")[0] > width:
            last = last[:-1]
        lines[-1] = last + "…"
    return lines


def ease_out_back(t):
    c = 1.7
    t -= 1
    return 1 + (c + 1) * t ** 3 + c * t ** 2


class Particle:
    def __init__(self, x, y, color, power=1.0):
        a = random.uniform(0, math.tau)
        sp = random.uniform(2, 7) * power
        self.x, self.y = x, y
        self.vx, self.vy = math.cos(a) * sp, math.sin(a) * sp - 4 * power
        self.color = color
        self.life = random.randint(35, 70)
        self.size = random.randint(5, 9)
        self.rot = random.uniform(0, 360)

    def update(self):
        self.vy += 0.25
        self.vx *= 0.98
        self.x += self.vx
        self.y += self.vy
        self.rot += self.vx * 4
        self.life -= 1

    def draw(self, surf):
        w = max(1, int(self.size * abs(math.cos(math.radians(self.rot)))))
        r = pygame.Rect(0, 0, w, self.size)
        r.center = (int(self.x), int(self.y))
        pygame.draw.rect(surf, self.color, r)
        pygame.draw.rect(surf, INK, r, 1)


CONFETTI = [(240, 90, 110), (60, 150, 230), (250, 200, 50), (90, 190, 120), (170, 110, 220)]


# ============================================================
# ゲーム本体
# ============================================================
class Player:
    def __init__(self, idx):
        self.idx = idx
        self.name = PLAYER_NAMES[idx]
        self.color = PLAYER_COLORS[idx]
        self.reset()

    def reset(self):
        self.pos = 0
        self.rest = False
        self.finished = False
        self.rank = 0
        self.memories = 0
        self.draw_pos = None
        self.hop = None      # (from_xy, to_xy, frame)
        self.squash = 0


class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption(TITLE)
        self.clock = pygame.time.Clock()
        self.f_big = load_font(52)
        self.f_mid = load_font(30)
        self.f_card = load_font(34)
        self.f_small = load_font(20)
        self.f_cell = load_font(15)
        self.f_month = load_font(17)
        self.snd = Sounds()
        self.squares = load_squares()
        self.players = [Player(i) for i in range(len(PLAYER_NAMES))]
        self.auto = False
        self.layout()
        self.reset()

    # ---------- 盤面配置 ----------
    def layout(self):
        n = len(self.squares)
        rows = math.ceil(n / COLS)
        area = pygame.Rect(24, 24, 920, SCREEN_H - 48)
        gap = 10
        cw = (area.w - gap * (COLS - 1)) // COLS
        ch = min(130, (area.h - gap * (rows - 1)) // rows)
        top = area.y + (area.h - (ch * rows + gap * (rows - 1))) // 2
        self.cells = []
        for i in range(n):
            r, c = divmod(i, COLS)
            if r % 2:
                c = COLS - 1 - c
            self.cells.append(pygame.Rect(area.x + c * (cw + gap), top + r * (ch + gap), cw, ch))

    def cell_center(self, i, who=None):
        x, y = self.cells[i].center
        y += 12
        if who is not None:  # 同じマスに2人いたら少しずらす
            others = [p for p in self.players if p.pos == i and p.hop is None]
            if len(others) > 1:
                x += -16 if who == 0 else 16
        return (x, y)

    # ---------- 状態 ----------
    def reset(self):
        for p in self.players:
            p.reset()
        self.turn = 0
        self.state = "title"
        self.timer = 0
        self.dice = 1
        self.dice_pop = 0
        self.path = []
        self.after_move = None
        self.card = None
        self.toast = None
        self.particles = []
        self.shake = 0
        self.finish_count = 0
        self.forced = None

    @property
    def cur(self):
        return self.players[self.turn]

    def press(self):
        """スペース・Enter・クリック共通。どの場面でも何かが起きる。"""
        s = self.state
        if s == "title":
            self.state = "wait_roll"
            self.snd.play("card")
        elif s == "wait_roll":
            self.start_roll()
        elif s == "rolling":
            self.timer = max(self.timer, ROLL_FRAMES - 1)  # 早送り
        elif s == "moving":
            pass  # 移動は十分短いので待つ
        elif s == "card":
            if self.timer >= CARD_POP_FRAMES:
                self.close_card()
        elif s == "toast":
            self.next_turn()
        elif s == "ending":
            if self.timer > 40:
                self.reset()

    def start_roll(self):
        self.state = "rolling"
        self.timer = 0

    def finish_roll(self):
        self.dice = self.forced or random.randint(1, 6)
        self.forced = None
        self.dice_pop = ROLL_HITSTOP
        self.snd.play("stop")
        self.state = "hitstop"
        self.timer = 0

    def begin_move(self, steps, after):
        p = self.cur
        last = len(self.squares) - 1
        target = max(0, min(last, p.pos + steps))
        d = 1 if target > p.pos else -1
        self.path = list(range(p.pos + d, target + d, d)) if target != p.pos else []
        self.after_move = after
        self.state = "moving"
        self.timer = 0
        if not self.path:
            self.arrive()

    def arrive(self):
        p = self.cur
        if p.pos == len(self.squares) - 1 and not p.finished:
            p.finished = True
            self.finish_count += 1
            p.rank = self.finish_count
            self.snd.play("goal")
            self.burst(self.cell_center(p.pos), 60, 1.4)
            self.shake = 12
            self.open_card(goal=True)
        elif self.after_move == "event":
            self.open_card()
        else:  # 効果で動いた後は連鎖させない
            self.next_turn()

    def open_card(self, goal=False):
        p = self.cur
        sq = self.squares[p.pos]
        p.memories += 1
        self.card = (sq, goal)
        self.state = "card"
        self.timer = 0
        if goal:
            return
        k = sq.kind
        self.snd.play({"good": "good", "bad": "bad", "rest": "rest",
                       "again": "again"}.get(k, "card"))
        if k in ("good", "again"):
            self.burst(self.cell_center(p.pos), 18, 0.8)

    def close_card(self):
        sq, goal = self.card
        self.card = None
        p = self.cur
        if goal:
            self.next_turn()
            return
        k = sq.kind
        if k in ("good", "bad"):
            self.begin_move(int(sq.effect), "none")
        elif k == "rest":
            p.rest = True
            self.next_turn()
        elif k == "again":
            self.state = "wait_roll"
        else:
            self.next_turn()

    def next_turn(self):
        if all(p.finished for p in self.players):
            self.state = "ending"
            self.timer = 0
            for _ in range(3):
                self.burst((random.randint(200, 1080), 200), 50, 1.3)
            self.snd.play("goal")
            return
        n = len(self.players)
        for _ in range(n):
            self.turn = (self.turn + 1) % n
            p = self.cur
            if p.finished:
                continue
            if p.rest:
                p.rest = False
                self.toast = f"{p.name}は お休み…"
                self.state = "toast"
                self.timer = 0
                self.snd.play("rest")
                return
            self.state = "wait_roll"
            self.timer = 0
            return

    def burst(self, xy, n, power):
        for _ in range(n):
            self.particles.append(Particle(xy[0], xy[1], random.choice(CONFETTI), power))

    # ---------- 更新 ----------
    def update(self):
        self.timer += 1
        s = self.state
        if s == "rolling":
            if self.timer % 3 == 0:
                self.dice = random.randint(1, 6)
                self.snd.play("tick")
            if self.timer >= ROLL_FRAMES:
                self.finish_roll()
        elif s == "hitstop":
            if self.timer >= ROLL_HITSTOP:
                self.begin_move(self.dice, "event")
        elif s == "moving":
            p = self.cur
            if p.hop is None and self.path:
                nxt = self.path.pop(0)
                p.hop = [self.cell_center(p.pos), self.cell_center(nxt), 0]
                p.pos = nxt
                self.snd.play("hop")
            if p.hop:
                p.hop[2] += 1
                if p.hop[2] >= HOP_FRAMES:
                    p.hop = None
                    p.squash = SQUASH_FRAMES
                    if not self.path:
                        self.snd.play("land")
                        self.shake = 4
                        self.arrive()
        elif s == "toast" and self.timer > 50:
            self.next_turn()

        if self.auto and s in ("wait_roll", "card", "toast", "title") and self.timer > AUTO_WAIT:
            self.press()
        if self.auto and s == "ending" and self.timer > 180:
            self.reset()

        for p in self.players:
            if p.squash:
                p.squash -= 1
        if self.dice_pop:
            self.dice_pop -= 1
        if self.shake:
            self.shake -= 1
        for pt in self.particles:
            pt.update()
        self.particles = [pt for pt in self.particles if pt.life > 0]

    # ---------- 描画 ----------
    def text(self, font, s, color, center=None, topleft=None, surf=None):
        img = font.render(s, True, color)
        r = img.get_rect()
        if center:
            r.center = center
        if topleft:
            r.topleft = topleft
        (surf or self.screen).blit(img, r)
        return r

    def draw_board(self, surf):
        # 道（マスをつなぐ線）
        pts = [c.center for c in self.cells]
        pygame.draw.lines(surf, (215, 200, 180), False, pts, 14)
        prev_month = None
        last = len(self.squares) - 1
        for i, (sq, rect) in enumerate(zip(self.squares, self.cells)):
            if i == 0 or i == last:
                base = GOLD if i == last else (255, 250, 240)
            else:
                base = SEASON.get(sq.month, (235, 235, 235))
            pygame.draw.rect(surf, base, rect, border_radius=10)
            # 種類で縁の色を変える（判定のあるものを強調）
            edge = {"good": GOOD, "bad": BAD, "rest": REST, "again": AGAIN}.get(sq.kind, (170, 150, 130))
            pygame.draw.rect(surf, edge, rect, 3, border_radius=10)
            if i in (0, last):
                label = "スタート" if i == 0 else "ゴール"
                self.text(self.f_mid if i else self.f_small, label, INK, center=(rect.centerx, rect.y + 24), surf=surf)
                self.text(self.f_cell, "1月1日" if i == 0 else "12月31日", SUB_INK, center=(rect.centerx, rect.bottom - 16), surf=surf)
                continue
            if sq.month != prev_month:
                tag = pygame.Rect(rect.x - 4, rect.y - 8, 44, 22)
                pygame.draw.rect(surf, INK, tag, border_radius=6)
                self.text(self.f_month, f"{sq.month}月", (255, 255, 255), center=tag.center, surf=surf)
            prev_month = sq.month
            for j, line in enumerate(wrap(self.f_cell, sq.text, rect.w - 24, 3)):
                self.text(self.f_cell, line, INK, topleft=(rect.x + 6, rect.y + 18 + j * 18), surf=surf)
            lab = sq.effect_label()
            if lab:
                self.text(self.f_cell, lab, edge, center=(rect.centerx, rect.bottom - 14), surf=surf)

    def draw_piece(self, surf, p):
        if p.hop:
            a, b, f = p.hop
            t = f / HOP_FRAMES
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t - math.sin(math.pi * t) * HOP_HEIGHT
            sx, sy = 0.9, 1.15  # 跳んでいる間は縦に伸びる
        else:
            x, y = self.cell_center(p.pos, p.idx)
            k = p.squash / SQUASH_FRAMES
            sx, sy = 1 + 0.35 * k, 1 - 0.3 * k  # 着地で潰れる
        r = 17
        w, h = int(r * 2 * sx), int(r * 2 * sy)
        pygame.draw.ellipse(surf, (0, 0, 0, 60), (x - r, y + r - 6, r * 2, 10))
        body = pygame.Rect(0, 0, w, h)
        body.midbottom = (int(x), int(y + r))
        pygame.draw.ellipse(surf, p.color, body)
        pygame.draw.ellipse(surf, INK, body, 3)
        if self.state not in ("title", "ending") and p is self.cur and not p.finished:
            # 手番のコマに矢印
            bob = math.sin(pygame.time.get_ticks() / 150) * 3
            ax, ay = int(x), int(body.top - 10 + bob)
            pygame.draw.polygon(surf, p.color, [(ax - 8, ay - 10), (ax + 8, ay - 10), (ax, ay)])
            pygame.draw.polygon(surf, INK, [(ax - 8, ay - 10), (ax + 8, ay - 10), (ax, ay)], 2)
        self.text(self.f_small, p.name[0], (255, 255, 255), center=body.center, surf=surf)

    def draw_dice(self, surf, center, value, scale):
        size = int(110 * scale)
        r = pygame.Rect(0, 0, size, size)
        r.center = center
        pygame.draw.rect(surf, (255, 255, 255), r, border_radius=18)
        pygame.draw.rect(surf, INK, r, 4, border_radius=18)
        pips = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
                4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
                5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
                6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}[value]
        for dx, dy in pips:
            col = BAD if value == 1 else INK
            rad = int((13 if value == 1 else 9) * scale)
            pygame.draw.circle(surf, col, (r.centerx + int(dx * 28 * scale), r.centery + int(dy * 28 * scale)), rad)

    def draw_panel(self, surf):
        panel = pygame.Rect(968, 24, 288, SCREEN_H - 48)
        pygame.draw.rect(surf, (255, 252, 245), panel, border_radius=16)
        pygame.draw.rect(surf, (215, 200, 180), panel, 3, border_radius=16)
        self.text(self.f_small, "2026年 ふりかえり", SUB_INK, center=(panel.centerx, panel.y + 26), surf=surf)

        p = self.cur
        msg = {"wait_roll": "スペースで サイコロ", "rolling": "コロコロ…", "hitstop": f"{self.dice}！",
               "moving": "すすむ", "card": "スペースで つぎへ", "toast": "", "ending": "", "title": ""}.get(self.state, "")
        if self.state not in ("title", "ending"):
            self.text(self.f_mid, f"{p.name}の番", p.color, center=(panel.centerx, panel.y + 74), surf=surf)
        scale = 1.0
        if self.dice_pop:
            scale = 1 + 0.25 * (self.dice_pop / ROLL_HITSTOP)
        jitter = (random.randint(-3, 3), random.randint(-3, 3)) if self.state == "rolling" else (0, 0)
        self.draw_dice(surf, (panel.centerx + jitter[0], panel.y + 190 + jitter[1]), self.dice, scale)
        self.text(self.f_small, msg, INK, center=(panel.centerx, panel.y + 275), surf=surf)

        # プレイヤー状況
        y = panel.y + 330
        for pl in self.players:
            box = pygame.Rect(panel.x + 16, y, panel.w - 32, 76)
            pygame.draw.rect(surf, (255, 255, 255), box, border_radius=10)
            pygame.draw.rect(surf, pl.color, box, 3 if pl is not self.cur else 5, border_radius=10)
            self.text(self.f_mid, pl.name, pl.color, topleft=(box.x + 12, box.y + 8), surf=surf)
            sq = self.squares[pl.pos]
            where = "ゴール！" if pl.finished else ("スタート" if pl.pos == 0 else f"{sq.month}月")
            if pl.finished:
                where += f" {pl.rank}着"
            if pl.rest:
                where += "（休み）"
            self.text(self.f_small, where, INK, topleft=(box.x + 12, box.y + 46), surf=surf)
            self.text(self.f_small, f"思い出 {pl.memories}", SUB_INK, topleft=(box.right - 100, box.y + 14), surf=surf)
            y += 90

        help_ = ["スペース/クリック: すすめる", "R: さいしょから  Esc: おわる",
                 f"A: オート {'ON' if self.auto else 'OFF'}"]
        for j, h in enumerate(help_):
            self.text(self.f_cell, h, SUB_INK, center=(panel.centerx, panel.bottom - 70 + j * 20), surf=surf)

    def dim(self, alpha=140):
        s = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        s.fill((40, 30, 25, alpha))
        self.screen.blit(s, (0, 0))

    def draw_card(self):
        sq, goal = self.card
        p = self.cur
        t = min(1, self.timer / CARD_POP_FRAMES)
        sc = 0.6 + 0.4 * ease_out_back(t)
        w, h = int(620 * sc), int(330 * sc)
        card = pygame.Surface((620, 330), pygame.SRCALPHA)
        edge = GOLD if goal else {"good": GOOD, "bad": BAD, "rest": REST, "again": AGAIN}.get(sq.kind, (170, 150, 130))
        pygame.draw.rect(card, (255, 253, 248), card.get_rect(), border_radius=22)
        pygame.draw.rect(card, edge, card.get_rect(), 8, border_radius=22)
        head = "12月31日" if goal else f"{sq.month}月"
        self.text(self.f_mid, head, SUB_INK, center=(310, 46), surf=card)
        self.text(self.f_small, f"{p.name}の思い出", p.color, center=(310, 80), surf=card)
        if goal:
            body = [f"{p.name} ゴール！ {p.rank}着", "1年おつかれさま！"]
            font = self.f_card
        else:
            body = wrap(self.f_card, sq.text, 540, 3)
            font = self.f_card
        y0 = 165 - (len(body) - 1) * 22
        for j, line in enumerate(body):
            self.text(font, line, INK, center=(310, y0 + j * 44), surf=card)
        lab = "" if goal else sq.effect_label()
        if lab:
            badge = pygame.Rect(0, 0, 220, 48)
            badge.center = (310, 262)
            pygame.draw.rect(card, edge, badge, border_radius=24)
            self.text(self.f_mid, lab, (255, 255, 255), center=badge.center, surf=card)
        if t >= 1:
            blink = (pygame.time.get_ticks() // 400) % 2
            if blink:
                self.text(self.f_cell, "▼ スペース", SUB_INK, center=(560, 306), surf=card)
        img = pygame.transform.smoothscale(card, (w, h))
        self.screen.blit(img, img.get_rect(center=(484, SCREEN_H // 2)))

    def draw_title(self):
        self.dim(120)
        box = pygame.Rect(0, 0, 760, 330)
        box.center = (SCREEN_W // 2, SCREEN_H // 2)
        pygame.draw.rect(self.screen, (255, 253, 248), box, border_radius=26)
        pygame.draw.rect(self.screen, GOLD, box, 8, border_radius=26)
        self.text(self.f_mid, "2026年", SUB_INK, center=(box.centerx, box.y + 60))
        self.text(self.f_big, "夫婦の一年振り返りすごろく", INK, center=(box.centerx, box.y + 130))
        names = " と ".join(PLAYER_NAMES)
        self.text(self.f_small, f"{names}で 1月1日から12月31日まで すすもう", SUB_INK, center=(box.centerx, box.y + 200))
        if (pygame.time.get_ticks() // 450) % 2:
            self.text(self.f_mid, "スペースで はじめる", INK, center=(box.centerx, box.y + 270))

    def draw_ending(self):
        self.dim(150)
        box = pygame.Rect(0, 0, 760, 420)
        box.center = (SCREEN_W // 2, SCREEN_H // 2)
        pygame.draw.rect(self.screen, (255, 253, 248), box, border_radius=26)
        pygame.draw.rect(self.screen, GOLD, box, 8, border_radius=26)
        self.text(self.f_big, "2026年 おつかれさまでした！", INK, center=(box.centerx, box.y + 70))
        y = box.y + 150
        for p in sorted(self.players, key=lambda q: q.rank):
            self.text(self.f_mid, f"{p.rank}着  {p.name}   ふりかえった思い出 {p.memories}こ", p.color, center=(box.centerx, y))
            y += 50
        total = len(self.squares) - 2
        self.text(self.f_small, f"今年のできごと {total}マス", SUB_INK, center=(box.centerx, y + 10))
        self.text(self.f_mid, "来年もよろしくね", INK, center=(box.centerx, box.bottom - 70))
        if self.timer > 40 and (pygame.time.get_ticks() // 450) % 2:
            self.text(self.f_cell, "スペースで もういちど", SUB_INK, center=(box.centerx, box.bottom - 26))

    def draw(self):
        world = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        world.fill(BG)
        self.draw_board(world)
        for p in sorted(self.players, key=lambda q: q is self.cur):  # 手番を手前に
            self.draw_piece(world, p)
        self.draw_panel(world)
        off = (0, 0)
        if self.shake:
            m = self.shake * 0.6
            off = (int(random.uniform(-m, m)), int(random.uniform(-m, m) * 0.5))
        self.screen.fill(BG)
        self.screen.blit(world, off)

        if self.state == "card" and self.card:
            self.dim(90)
            self.draw_card()
        elif self.state == "toast" and self.toast:
            r = self.text(self.f_card, self.toast, (255, 255, 255), center=(484, SCREEN_H // 2))
            bg = r.inflate(60, 30)
            pygame.draw.rect(self.screen, REST, bg, border_radius=20)
            self.text(self.f_card, self.toast, (255, 255, 255), center=(484, SCREEN_H // 2))
        elif self.state == "title":
            self.draw_title()
        elif self.state == "ending":
            self.draw_ending()
        for pt in self.particles:
            pt.draw(self.screen)
        pygame.display.flip()

    # ---------- ループ ----------
    def handle(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                return False
            if e.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_z):
                self.press()
            elif e.key == pygame.K_r:
                self.reset()
            elif e.key == pygame.K_a:
                self.auto = not self.auto
                self.timer = 0
            elif pygame.K_1 <= e.key <= pygame.K_6 and self.state == "wait_roll":
                self.forced = e.key - pygame.K_0
                self.press()
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self.press()
        return True

    def run(self):
        running = True
        while running:
            for e in pygame.event.get():
                if not self.handle(e):
                    running = False
            self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()


if __name__ == "__main__":
    Game().run()
    sys.exit()
