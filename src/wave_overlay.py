# Индикатор диктовки: стеклянная капсула с переливающейся волной, которая качается от голоса.
# Окно прозрачное (попиксельно), не забирает фокус и пропускает клики насквозь.
import ctypes, math, queue, threading, time
from ctypes import wintypes as wt
import numpy as np

H = 92                 # высота окна вместе с запасом под свечение
PAD = 16               # поле вокруг капсулы
WAVE_W = 300           # ширина капсулы с волной
FPS = 60
#         цвет (R, G, B)      частота скорость сдвиг  высота
WAVES = [((64, 224, 255),     1.45,   5.2,   0.0,   1.00),     # низ голоса
         ((92, 122, 255),     2.05,  -4.4,   1.3,   0.92),
         ((190, 92, 255),     1.25,   6.3,   2.4,   0.96),
         ((255, 88, 168),     2.75,  -7.0,   4.0,   0.85)]     # шипящие и свистящие
BANDS = [(80, 350), (350, 900), (900, 2400), (2400, 7000)]      # Гц: какую часть голоса слушает каждая линия
ATTACK, RELEASE = 55, 15   # резкость взлёта и спада (больше – резче)
SPREAD = .20               # за сколько секунд всплеск добегает от центра до края


INTRO = .75                # длительность вспышки на старте записи, секунд
IW, IH = 460, 232          # окно на время вспышки: кругам нужно место


def pill(w, h, bw, bh):
    """Расстояние до края капсулы bw×bh в центре кадра w×h (минус – внутри)."""
    y, x = np.mgrid[0:h, 0:w].astype("float32")
    x, y = np.abs(x + .5 - w / 2), np.abs(y + .5 - h / 2)
    r = bh / 2
    return np.hypot(np.maximum(x - (bw / 2 - r), 0), y) - r


def glass(w, bw, bh):
    """Подложка: тень, тёмное стекло, тонкий светлый ободок. Возвращает цвет (premultiplied), альфу и маску."""
    d = pill(w, H, bw, bh)
    inside = np.clip(.5 - d, 0, 1)
    shadow = np.exp(-np.maximum(d, 0) ** 2 / 80) * .22
    a = shadow * (1 - inside) + inside * .86
    y = np.linspace(0, 1, H, dtype="float32")[:, None]
    base = np.stack([20 + 10 * (1 - y), 20 + 10 * (1 - y), 30 + 14 * (1 - y)], -1) / 255
    rgb = base * (inside * .86)[..., None]
    rim = np.exp(-(d + 1.1) ** 2 / .9) * inside * (.30 - .18 * y)
    return rgb + rim[..., None], np.clip(a + rim * .5, 0, 1), inside


class Painter:
    def __init__(self):
        self.w = WAVE_W + 2 * PAD
        self.bh = H - 2 * PAD
        self.rgb, self.a, self.mask = glass(self.w, WAVE_W, self.bh)
        x = (np.arange(self.w, dtype="float32") + .5 - self.w / 2) / (WAVE_W / 2)
        self.x = x
        self.env = np.clip(1 - np.abs(x / .93) ** 2.2, 0, 1) ** 1.5      # к краям волна затихает
        self.y = np.arange(H, dtype="float32")[:, None] + .5 - H / 2
        self.cache = {}

    def wave(self, t, levels, phases, think):
        """levels – громкость 0..1 каждой линии (число или массив по ширине), phases – их фазы,
        think 0..1 – переход в режим «распознаю»."""
        env = self.env
        if think > 0:                                    # огонёк бежит туда-обратно
            c = .62 * math.sin(t * 4.2)
            env = env * (1 - think) + think * np.exp(-((self.x - c) / .30) ** 2)
        light = np.zeros((H, self.w, 3), "float32")
        for (col, f, sp, ph, k), lv, phase in zip(WAVES, levels, phases):
            amp = (1.6 + 25.5 * lv) * (1 - think) + 5.5 * think
            s = np.sin(self.x * f * math.pi * 1.55 + phase)
            peak = np.arcsin(s * .985) / 1.4                   # острые вершины вместо круглых
            mix = np.clip(lv * 1.3, 0, .85) * (1 - think)      # чем громче, тем острее
            yc = amp * k * env * (s * (1 - mix) + peak * mix)
            d = np.abs(self.y - yc) / np.sqrt(1 + np.gradient(yc) ** 2)   # ровная толщина и на крутых склонах
            line = np.exp(-(d / 1.15) ** 2)
            glow = np.exp(-d / 6.5) * .30
            lo, hi = np.minimum(yc, 0), np.maximum(yc, 0)      # полупрозрачная заливка до оси
            fill = np.clip(np.minimum(self.y - lo, hi - self.y) / 7 + .1, 0, 1) * .22
            vis = np.clip(env * 1.7, 0, 1) if think < .5 else np.clip(env * 1.25, .06, 1) * np.clip(self.env * 4, 0, 1)
            light += ((line * .95 + glow + fill) * vis)[..., None] * (np.array(col, "float32") / 255)
        light = 1 - np.exp(-1.25 * light)                      # мягкое сложение без пересвета
        rgb = self.rgb + light * (self.mask * .97)[..., None]
        return np.clip(rgb, 0, 1), np.clip(np.maximum(self.a, rgb.max(-1)), 0, 1)

    def intro(self, t, rgb, a):
        """Старт записи: лазерная полоса -> из неё раскрывается капсула с волной (rgb, a) -> круги."""
        if not hasattr(self, "iy"):
            y, x = np.mgrid[0:IH, 0:IW].astype("float32")
            self.ix, self.iy = x + .5 - IW / 2, y + .5 - IH / 2
            self.rr = np.arange(0, 300, .25, dtype="float32")     # круги считаем по радиусу, а не по всем точкам
            self.ri = (np.hypot(self.ix, self.iy) * 4).astype("int32")
            self.haze = np.exp(-np.abs(self.iy) / 7) * .75
            self.thread = np.exp(-(self.iy / 1.5) ** 2) * 1.6
            mix = np.clip(self.ix / IW + .5, 0, 1)[..., None]
            self.tint = np.array(WAVES[0][0], "float32") / 255 * (1 - mix) + np.array(WAVES[3][0], "float32") / 255 * mix
            self.edge = (np.clip((IH / 2 - np.abs(self.iy)) / 10, 0, 1) * np.clip((IW / 2 - np.abs(self.ix)) / 10, 0, 1))[..., None]
        k = lambda a, b: min(1.0, max(0.0, (t - a) / (b - a)))
        soft = lambda v: 1 - (1 - v) ** 3
        # капсула раскрывается из полосы по вертикали
        out, al = np.zeros((IH, IW, 3), "float32"), np.zeros((IH, IW), "float32")
        op = soft(k(.13, .36))
        if op > 0:
            gap = pill(self.w, H, WAVE_W * (.55 + .45 * op) + 2 * PAD * op, max(2, self.bh * op) + 2 * PAD * op)
            m = np.clip(.5 - gap / (1 + 5 * op), 0, 1) if op < 1 else np.ones_like(gap)
            y0, x0 = (IH - H) // 2, (IW - self.w) // 2
            out[y0:y0 + H, x0:x0 + self.w] = rgb * m[..., None]
            al[y0:y0 + H, x0:x0 + self.w] = a * m
        radial = np.zeros((len(self.rr), 3), "float32")
        light = 0
        # лазер: белая нить с голубым и розовым ореолом вылетает из центра в обе стороны
        fade = 1 - k(.16, .42)
        if fade > 0:
            half = 6 + (IW / 2 - 22) * soft(k(0, .15))
            along = np.clip((half - np.abs(self.ix[:1])) / 26, 0, 1) * fade
            light = self.tint * (self.haze * along)[..., None] + (self.thread * along)[..., None]
            flash = np.exp(-(self.rr / 24) ** 2) * (1 - k(.05, .30)) * 1.3 * fade
            radial += flash[:, None] * np.array([1.2, 1.25, 1.4], "float32")
        # круги один за другим
        for i, (col, *_ ) in enumerate(WAVES):
            p = k(.12 + .07 * i, .54 + .07 * i)
            if 0 < p < 1:
                rad = 8 + (IH / 2 - 16) * soft(p)
                d = np.abs(self.rr - rad)
                ring = np.exp(-(d / (1.5 + p)) ** 2) + np.exp(-d / 6) * .35
                radial += (ring * (1 - p) ** 1.3 * 1.25)[..., None] * (np.array(col, "float32") / 255)
        light = (1 - np.exp(-1.3 * (light + radial[self.ri]))) * self.edge
        out = out + light * (1 - out)                          # свет поверх, без пересвета
        return np.clip(out, 0, 1), np.clip(np.maximum(al, out.max(-1)), 0, 1)

    def note(self, text, color):
        """Сообщение: та же капсула, цветная точка и текст."""
        if self.cache.get("note") == (text, color):
            return self.cache["frame"]
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("seguisb.ttf", 17)
        except OSError:
            font = ImageFont.load_default(17)
        tw = int(font.getlength(text))
        bh = 44
        bw = tw + 64
        w = bw + 2 * PAD
        rgb, a, _ = glass(w, bw, bh)
        im = Image.new("L", (w, H), 0)
        ImageDraw.Draw(im).text((PAD + 42, H / 2), text, font=font, fill=255, anchor="lm")
        m = (np.asarray(im, "float32") / 255)[..., None]
        rgb = rgb * (1 - m) + .96 * m
        y, x = np.mgrid[0:H, 0:w].astype("float32")
        r = np.hypot(x + .5 - PAD - 25, y + .5 - H / 2)
        c = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], "float32") / 255
        c = c * .55 + .45 * c / max(c.max(), .01)              # чуть ярче на тёмном стекле
        dot = np.clip(5.5 - r, 0, 1)[..., None]
        rgb = rgb * (1 - dot) + c * dot + c * (np.exp(-np.maximum(r - 5, 0) / 4) * .35)[..., None] * (1 - dot) * a[..., None]
        out = np.clip(rgb, 0, 1), np.clip(np.maximum(a, rgb.max(-1)), 0, 1)
        self.cache = {"note": (text, color), "frame": out}
        return out


    def learn(self, t, old, new, tail):
        """Обучение: старое слово -> по нему проходит луч -> новое слово, зелёная точка и подпись."""
        from PIL import Image, ImageDraw, ImageFont
        key = (old, new, tail)
        if self.cache.get("learn") != key:
            f = [ImageFont.truetype(n, z) for n, z in (("segoeui.ttf", 18), ("seguisb.ttf", 18), ("segoeui.ttf", 14))]
            a, b, c = f[0].getlength(old), f[1].getlength(new), f[2].getlength(tail)
            bw = int(max(a, b) + c + 92)
            w = bw + 2 * PAD
            def mask(x, text, font, strike=0):
                im = Image.new("L", (w, H), 0); d = ImageDraw.Draw(im)
                d.text((x, H / 2 - 1), text, font=font, fill=255, anchor="lm")
                if strike:
                    d.line((x - 3, H / 2 + 1, x + strike + 3, H / 2 + 1), fill=255, width=2)
                return (np.asarray(im, "float32") / 255)[..., None]
            x0 = PAD + 44
            y, x = np.mgrid[0:H, 0:w].astype("float32")
            self.cache = {"learn": key, "g": glass(w, bw, 48), "old": mask(x0, old, f[0], a), "new": mask(x0, new, f[1]),
                          "tail": mask(x0 + max(a, b) + 22, tail, f[2]), "x": x + .5, "y": y + .5 - H / 2,
                          "span": (x0 - 14, x0 + max(a, b) + 14), "dot": np.hypot(x + .5 - PAD - 25, y + .5 - H / 2)}
        C = self.cache
        k = lambda a, b: min(1.0, max(0.0, (t - a) / (b - a)))
        rgb, a, inside = C["g"]
        x1, x2 = C["span"]
        beam = x1 + (x2 - x1) * k(.55, 1.0)                      # луч стирает старое и открывает новое
        left = np.clip((beam - C["x"]) / 6 + .5, 0, 1)[..., None] if t > .55 else np.zeros_like(C["old"])
        red, green, white = (np.array(c, "float32") for c in ((1, .45, .45), (.45, 1, .66), (.96, .96, .96)))
        fresh = 1 - k(1.0, 1.7)
        out = rgb * 1
        for m, col in ((C["old"] * (1 - left) * .9, red), (C["new"] * left, green * fresh + white * (1 - fresh)),
                       (C["tail"] * k(1.0, 1.25) * .75, white)):
            out = out * (1 - m) + col * m
        if .55 < t < 1.12:
            glow = (np.exp(-np.abs(C["x"] - beam) / 7) * .7 + np.exp(-((C["x"] - beam) / 1.6) ** 2)) * np.exp(-(C["y"] / 17) ** 4) * (1 - k(1.0, 1.12))
            out = out + (glow * inside)[..., None] * np.array([.55, .95, 1], "float32")
        c = np.array([.35, .95, .55], "float32") if t > 1.0 else np.array([.55, .6, 1], "float32")
        dot = np.clip(5.5 - C["dot"], 0, 1)[..., None]
        halo = (np.exp(-np.maximum(C["dot"] - 5, 0) / 4) * (.35 + .6 * (1 - k(1.0, 1.5)) * (t > 1.0)))[..., None]
        out = out * (1 - dot) + c * dot + c * halo * (1 - dot) * inside[..., None]
        return np.clip(out, 0, 1), np.clip(np.maximum(a, out.max(-1).clip(0, 1)), 0, 1)


# ---------- окно Windows ----------

class BLEND(ctypes.Structure):
    _fields_ = [("op", ctypes.c_byte), ("flags", ctypes.c_byte), ("alpha", ctypes.c_ubyte), ("fmt", ctypes.c_byte)]


class BMI(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("w", wt.LONG), ("h", wt.LONG), ("planes", wt.WORD), ("bits", wt.WORD),
                ("comp", wt.DWORD), ("img", wt.DWORD), ("xp", wt.LONG), ("yp", wt.LONG), ("used", wt.DWORD), ("imp", wt.DWORD)]


class Window:
    def __init__(self):
        self.u = u = ctypes.WinDLL("user32", use_last_error=True)
        self.g = g = ctypes.WinDLL("gdi32", use_last_error=True)
        P = ctypes.c_void_p
        u.CreateWindowExW.restype = P
        u.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD] + [ctypes.c_int] * 4 + [P] * 4
        u.UpdateLayeredWindow.argtypes = [P, P, P, P, P, P, wt.DWORD, P, wt.DWORD]
        u.ShowWindow.argtypes = [P, ctypes.c_int]
        u.SetWindowPos.argtypes = [P, P] + [ctypes.c_int] * 4 + [wt.UINT]
        g.CreateCompatibleDC.restype = P; g.CreateCompatibleDC.argtypes = [P]
        g.CreateDIBSection.restype = P; g.CreateDIBSection.argtypes = [P, P, wt.UINT, P, P, wt.DWORD]
        g.SelectObject.restype = P; g.SelectObject.argtypes = [P, P]
        g.DeleteObject.argtypes = [P]
        # LAYERED | TRANSPARENT (клики насквозь) | NOACTIVATE | TOOLWINDOW | TOPMOST
        ex = 0x80000 | 0x20 | 0x08000000 | 0x80 | 0x08
        self.hwnd = u.CreateWindowExW(ex, "Static", "Диктовка", 0x80000000, 0, 0, 10, 10, None, None, None, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self.dc = g.CreateCompatibleDC(None)
        self.bmp = self.size = None
        self.visible = False

    def _canvas(self, w, h):
        if self.size == (w, h):
            return
        bits = ctypes.c_void_p()
        bi = BMI(ctypes.sizeof(BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        new = self.g.CreateDIBSection(self.dc, ctypes.byref(bi), 0, ctypes.byref(bits), None, 0)
        self.g.SelectObject(self.dc, new)
        if self.bmp:
            self.g.DeleteObject(self.bmp)
        self.bmp, self.size = new, (w, h)
        self.buf = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_ubyte)), (h, w, 4))

    def draw(self, rgb, a, alpha, dy):
        h, w = a.shape
        self._canvas(w, h)
        self.buf[..., :3] = rgb[..., ::-1] * 255
        self.buf[..., 3] = a * 255
        sw, sh = self.u.GetSystemMetrics(0), self.u.GetSystemMetrics(1)
        pos = wt.POINT((sw - w) // 2, sh - 74 - H // 2 - h // 2 + int(dy))
        size, src = wt.SIZE(w, h), wt.POINT(0, 0)
        bl = BLEND(0, 0, int(255 * alpha), 1)
        self.u.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(pos), ctypes.byref(size), self.dc,
                                   ctypes.byref(src), 0, ctypes.byref(bl), 2)
        if not self.visible:
            self.u.ShowWindow(self.hwnd, 8)                                   # показать без фокуса
            self.u.SetWindowPos(self.hwnd, -1, 0, 0, 0, 0, 0x1 | 0x2 | 0x10)  # поверх всех окон
            self.visible = True

    def hide(self):
        if self.visible:
            self.u.ShowWindow(self.hwnd, 0)
            self.visible = False

    def pump(self):
        m = wt.MSG()
        while self.u.PeekMessageW(ctypes.byref(m), None, 0, 0, 1):
            self.u.TranslateMessage(ctypes.byref(m)); self.u.DispatchMessageW(ctypes.byref(m))


class Overlay:
    """show(текст, цвет, секунды) – сообщение; listen() – волна от голоса; think() – распознаю; hide()."""

    def __init__(self, log=print):
        self.q = queue.Queue()
        self.level = np.zeros(len(WAVES))      # громкость частот голоса, пишет микрофон
        self.top = np.full(len(WAVES), 1e-3)   # недавний максимум – подстройка под микрофон и голос
        self.log = log

    def show(self, text, color, seconds=None): self.q.put(("note", text, color, seconds))
    def learn(self, old, new, tail, seconds): self.q.put(("learn", (old, new, tail), None, seconds))
    def listen(self): self.q.put(("wave", 0))
    def think(self): self.q.put(("wave", 1))
    def hide(self): self.q.put(None)

    def reset(self):
        self.level = np.zeros(len(WAVES))

    def feed(self, block, sr=16000):
        """Разложить кусок звука на частоты: каждая линия волны получает свою громкость 0..1."""
        n = len(block)
        p = np.abs(np.fft.rfft(block * np.hanning(n))) / n
        hz = np.fft.rfftfreq(n, 1 / sr)
        e = np.array([np.sqrt((p[(hz >= a) & (hz < b)] ** 2).sum()) for a, b in BANDS])
        self.top = np.maximum(np.maximum(self.top * .997, e), 1e-3)
        self.level = np.clip(e / self.top * 1.15 - .04, 0, 1) ** .75

    def run(self):
        """Цикл рисования, занимает главный поток."""
        win, art = Window(), Painter()
        t0 = time.perf_counter()
        cur, alpha, think, until = None, 0.0, 0.0, None
        since = 0.0
        born = None                        # когда началась вспышка
        n = len(WAVES)
        lvl, phase = np.zeros(n), np.array([w[3] for w in WAVES])
        speed = np.array([w[2] for w in WAVES])
        delay = np.abs(art.x) * SPREAD
        hist = [(-1.0, lvl)]               # (время, громкость) – чтобы всплеск бежал к краям
        frame = None
        last = time.perf_counter()
        while True:
            try:
                idle = cur is None and alpha <= 0
                item = self.q.get(timeout=.5) if idle else self.q.get_nowait()
                if item is None:
                    cur = None
                else:
                    if item[0] == "wave" and (cur is None or cur[0] != "wave"):
                        lvl, think, hist = np.zeros(n), float(item[1]), [(-1.0, np.zeros(n))]
                        born = time.perf_counter() if item[1] == 0 else None
                    cur = item
                    until = time.perf_counter() + item[3] if item[0] != "wave" and item[3] else None
                    since = time.perf_counter()
                if idle:
                    last = time.perf_counter()
                continue
            except queue.Empty:
                pass
            win.pump()
            now = time.perf_counter()
            dt, last = min(now - last, .1), now
            if until and now > until:
                cur = until = None
            alpha = min(1.0, alpha + dt / .16) if cur else max(0.0, alpha - dt / .20)
            if alpha <= 0:
                win.hide(); frame = None
                continue
            try:
                if cur and cur[0] == "note":
                    frame = art.note(cur[1], cur[2]), None
                elif cur and cur[0] == "learn":
                    frame = art.learn(now - since, *cur[1]), None
                elif cur:
                    think += (cur[1] - think) * min(1, dt * 9)
                    goal = self.level if cur[1] == 0 else np.zeros(n)
                    lvl = lvl + (goal - lvl) * np.minimum(1, dt * np.where(goal > lvl, ATTACK, RELEASE))
                    phase = (phase + dt * speed * (.55 + 1.1 * lvl)) % (2 * math.pi)   # громче – быстрее
                    t = now - t0
                    hist = [h for h in hist if h[0] > t - SPREAD * 1.5] + [(t, lvl)]
                    ts, ls = np.array([h[0] for h in hist]), np.array([h[1] for h in hist])
                    lv = [np.interp(t - delay, ts, ls[:, i]).astype("float32") for i in range(n)]
                    frame = art.wave(t, lv, phase, think), None
                    if born is not None and now - born < INTRO:
                        frame = art.intro(now - born, *frame[0]), None
                        alpha = 1.0            # вспышка сама себе появление
                    else:
                        born = None
                ease = 1 - (1 - alpha) ** 3
                win.draw(*frame[0], ease, (1 - ease) * 14)
            except Exception as e:
                self.log("индикатор:", e); cur, alpha = None, 0.0; win.hide()
            time.sleep(max(0, 1 / FPS - (time.perf_counter() - now)))
