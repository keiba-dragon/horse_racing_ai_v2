"""紙で遊ぶための盤面を作る（A4横、印刷用）

使い方:  python print_board.py
  → board.png と board.pdf ができます（PDF には Pillow が必要: pip install pillow）
ゲーム版（sugoroku.py）と同じ events.txt を使うので、紙とゲームの盤面は同じになります。
"""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

import sugoroku as S

DPI = 200
W, H = int(297 / 25.4 * DPI), int(210 / 25.4 * DPI)   # A4横
MARGIN = int(10 / 25.4 * DPI)                          # 余白 10mm
PAPER = (255, 255, 255)


def main():
    pygame.init()
    squares = S.load_squares()
    n = len(squares)
    cols = S.COLS
    rows = math.ceil(n / cols)

    surf = pygame.Surface((W, H))
    surf.fill(PAPER)
    f_title = S.load_font(64)
    f_cell = S.load_font(28)
    f_month = S.load_font(30)
    f_eff = S.load_font(23)
    f_big = S.load_font(48)
    f_rule = S.load_font(28)

    def text(font, s, color, center=None, topleft=None):
        img = font.render(s, True, color)
        r = img.get_rect()
        if center:
            r.center = center
        if topleft:
            r.topleft = topleft
        surf.blit(img, r)
        return r

    # タイトル
    text(f_title, S.TITLE, S.INK, topleft=(MARGIN, MARGIN))
    names = " と ".join(S.PLAYER_NAMES)
    text(f_rule, f"{names}で 1月1日から12月31日まで すすもう", S.SUB_INK,
         topleft=(MARGIN + 6, MARGIN + 82))

    # 盤面
    side_w = int(W * 0.21)
    area = pygame.Rect(MARGIN, MARGIN + 140, W - MARGIN * 3 - side_w, H - MARGIN * 2 - 140)
    gap = 18
    cw = (area.w - gap * (cols - 1)) // cols
    ch = (area.h - gap * (rows - 1)) // rows
    cells = []
    for i in range(n):
        r, c = divmod(i, cols)
        if r % 2:
            c = cols - 1 - c
        cells.append(pygame.Rect(area.x + c * (cw + gap), area.y + r * (ch + gap), cw, ch))

    pygame.draw.lines(surf, (215, 200, 180), False, [c.center for c in cells], 26)
    edge_of = {"good": S.GOOD, "bad": S.BAD, "rest": S.REST, "again": S.AGAIN}
    last = n - 1
    prev_month = None
    for i, (sq, rect) in enumerate(zip(squares, cells)):
        base = S.GOLD if i == last else (255, 250, 240) if i == 0 else S.SEASON.get(sq.month, (235, 235, 235))
        pygame.draw.rect(surf, base, rect, border_radius=18)
        edge = edge_of.get(sq.kind, (170, 150, 130))
        pygame.draw.rect(surf, edge, rect, 6, border_radius=18)
        if i in (0, last):
            text(f_rule if i == 0 else f_big, "スタート" if i == 0 else "ゴール", S.INK, center=(rect.centerx, rect.y + 70))
            text(f_cell, "1月1日" if i == 0 else "12月31日", S.SUB_INK, center=(rect.centerx, rect.bottom - 36))
            continue
        if sq.month != prev_month:
            tag = pygame.Rect(rect.x - 8, rect.y - 16, 84, 42)
            pygame.draw.rect(surf, S.INK, tag, border_radius=10)
            text(f_month, f"{sq.month}月", (255, 255, 255), center=tag.center)
        prev_month = sq.month
        for j, line in enumerate(S.wrap(f_cell, sq.text, rect.w - 48, 5)):
            text(f_cell, line, S.INK, topleft=(rect.x + 12, rect.y + 30 + j * 34))
        lab = sq.effect_label()
        if lab:
            text(f_eff, lab, edge, center=(rect.centerx, rect.bottom - 28))

    # 右側：あそびかた・マスの色・切り取りコマ
    side = pygame.Rect(W - MARGIN - side_w, MARGIN + 140, side_w, area.h)
    pygame.draw.rect(surf, (255, 252, 245), side, border_radius=20)
    pygame.draw.rect(surf, (215, 200, 180), side, 5, border_radius=20)
    y = side.y + 30
    text(f_big, "あそびかた", S.INK, topleft=(side.x + 28, y))
    y += 80
    rules = ["サイコロを ふって すすむ", "止まったマスの思い出を", "2人で ふりかえって話す",
             "効果で動いた先のマスは", "効果なし", "2人ともゴールしたら おわり"]
    for line in rules:
        text(f_rule, line, S.INK, topleft=(side.x + 28, y))
        y += 42
    y += 30
    legend = [(S.GOOD, "すすむ"), (S.BAD, "もどる"), (S.REST, "1回休み"), (S.AGAIN, "もう1回ふれる")]
    for col, lab in legend:
        box = pygame.Rect(side.x + 28, y, 48, 36)
        pygame.draw.rect(surf, (255, 255, 255), box, border_radius=8)
        pygame.draw.rect(surf, col, box, 6, border_radius=8)
        text(f_rule, lab, S.INK, topleft=(box.right + 16, y))
        y += 54
    y += 30
    text(f_rule, "コマ（切り取って使ってね）", S.SUB_INK, topleft=(side.x + 28, y))
    y += 60
    for idx, name in enumerate(S.PLAYER_NAMES):
        cx = side.x + side.w // 4 + idx * side.w // 2
        cut = pygame.Rect(0, 0, 150, 190)
        cut.midtop = (cx, y)
        # 点線の切り取り線
        for k in range(0, 2 * (cut.w + cut.h), 20):
            p = k
            if p < cut.w:
                a = (cut.x + p, cut.y)
            elif p < cut.w + cut.h:
                a = (cut.right, cut.y + p - cut.w)
            elif p < 2 * cut.w + cut.h:
                a = (cut.right - (p - cut.w - cut.h), cut.bottom)
            else:
                a = (cut.x, cut.bottom - (p - 2 * cut.w - cut.h))
            pygame.draw.circle(surf, S.SUB_INK, a, 2)
        pygame.draw.circle(surf, S.PLAYER_COLORS[idx], (cx, cut.centery), 58)
        pygame.draw.circle(surf, S.INK, (cx, cut.centery), 58, 5)
        text(f_big, name[0], (255, 255, 255), center=(cx, cut.centery))

    out_png = os.path.join(S.HERE, "board.png")
    pygame.image.save(surf, out_png)
    print("作成:", out_png)
    try:
        from PIL import Image
        out_pdf = os.path.join(S.HERE, "board.pdf")
        Image.open(out_png).convert("RGB").save(out_pdf, resolution=DPI)
        print("作成:", out_pdf)
    except ImportError:
        print("Pillow がないので PDF は作りませんでした（PNG を印刷してください）")


if __name__ == "__main__":
    main()
