# Диктовка – русский голосовой ввод в любое окно (браузер, мессенджеры, документы).
# F8 – начать запись, F8 ещё раз – распознать и вставить текст туда, где стоит курсор.
# Shift+F8 – научить: выдели неверное слово, нажми и впиши, как правильно. Ещё раз Shift+F8 – забыть.
# Распознаёт локально: GigaAM на процессоре, прямо по ходу речи; запасной движок – Whisper (faster-whisper).

import os, sys, json, time, threading, ctypes, traceback

EXE = getattr(sys, "frozen", False)      # собранная программа для раздачи
BASE = os.path.dirname(os.path.abspath(sys.executable if EXE else __file__))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")  # без пугающего «unauthenticated requests»
import warnings; warnings.filterwarnings("ignore")
LOG = os.path.join(BASE, "diktovka.log")
CFG_PATH = os.path.join(BASE, "config.json")

DEFAULT_CFG = {
    "hotkey": "f8",              # клавиша вкл/выкл записи
    "learn_hotkey": "shift+f8",  # запомнить исправление
    "engine": "gigaam",          # gigaam / whisper (запасной)
    "language": "ru",            # дальше до device – только для whisper
    "model": "large-v3-turbo",   # на слабом ноутбуке без видеокарты можно "small"
    "device": "auto",            # auto / cuda / cpu
    "style": "minimal",          # вид волны: minimal / laser
    "beep": True,                # звук при старте и остановке записи
    "space_after": True,         # пробел после текста, чтобы диктовки подряд не слипались
    "log_text": False,           # писать в лог сам надиктованный текст
    "auto_send": False,          # True – после вставки нажать Enter (сразу отправить)
    "prompt": "Привет. Это голосовое сообщение на русском языке, с точками и запятыми.",
}


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, encoding="utf-8-sig") as f:
                cfg.update(json.load(f))
        except Exception as e:
            log("config.json не прочитан:", e)
    else:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CFG, f, ensure_ascii=False, indent=2)
    return cfg


def save_cfg(key, value):
    """Поменять одну настройку в config.json, остальные не трогать."""
    try:
        with open(CFG_PATH, encoding="utf-8-sig") as f:
            cfg = json.load(f)
        cfg[key] = value
        with open(CFG_PATH + ".new", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        os.replace(CFG_PATH + ".new", CFG_PATH)
    except Exception as e:
        log("config.json не записан:", e)


MODEL = "gigaam-multilingual-v2"
MODEL_URL = "https://github.com/padrefalcon2011-code/dictovka/releases/download/model-gigaam-v2/Diktovka-model.zip"


def model_dir():
    """Папка модели рядом с программой. Проводник любит распаковать архив в лишнюю папку – смотрим и там."""
    import glob
    for d in [os.path.join(BASE, "models", MODEL), *glob.glob(os.path.join(glob.escape(BASE), "*", "models", MODEL))]:
        if os.path.exists(os.path.join(d, "encoder.int8.onnx")):
            return d


def no_model():
    """Программу скачали без модели: объяснить и предложить открыть загрузку."""
    log("нет папки models с моделью")
    if ctypes.windll.user32.MessageBoxW(
            None, "Рядом с программой нет модели распознавания. Она лежит в отдельном архиве Diktovka-model.zip, "
            "качать его нужно один раз.\n\nРаспакуй его в папку, где лежит Diktovka.exe, и запусти «Диктовку» снова."
            f"\n\n{BASE}\n\nСкачать модель сейчас (около 750 МБ)?", "Диктовка", 0x4 | 0x40 | 0x40000) == 6:
        os.startfile(MODEL_URL)


def add_cuda_dlls():
    # Библиотеки CUDA ставятся pip-пакетами nvidia-* – подсказываем Windows, где их искать
    try:
        import site
        roots = site.getsitepackages() + [site.getusersitepackages()]
    except Exception:
        roots = []
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    for r in roots:
        for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            d = os.path.join(r, "nvidia", sub, "bin")
            if os.path.isdir(d):
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass


def load_engine(cfg):
    """Вернуть (модель, где считает, имя). GigaAM не завелась – берём Whisper."""
    if cfg.get("engine", "gigaam") != "whisper":
        try:
            from gigaam_engine import GigaAM
            return GigaAM(model_dir() or os.path.join(BASE, "models", MODEL)), "процессор", "GigaAM"
        except Exception:
            log("GigaAM не завелась, беру Whisper:", traceback.format_exc())
    m, where = load_model(cfg)
    return m, where, "Whisper"


def load_model(cfg):
    add_cuda_dlls()
    import ctranslate2
    from faster_whisper import WhisperModel
    dev = cfg["device"]
    if dev == "auto":
        try:
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            dev = "cpu"
    if dev == "cuda":
        try:
            m = WhisperModel(cfg["model"], device="cuda", compute_type="float16")
            warm(m, cfg)
            return m, "видеокарта"
        except Exception as e:
            log("CUDA не завелась, перехожу на процессор:", e)
    threads = max(2, (os.cpu_count() or 4) - 1)
    m = WhisperModel(cfg["model"], device="cpu", compute_type="int8", cpu_threads=threads)
    return m, "процессор"


def warm(model, cfg):
    import numpy as np
    list(model.transcribe(np.zeros(16000, dtype="float32"), language=cfg["language"])[0])


def transcribe(model, audio, cfg):
    if hasattr(model, "decode"):         # GigaAM
        return model.transcribe(audio)
    segs, _ = model.transcribe(
        audio, language=cfg["language"], beam_size=5, vad_filter=True,
        initial_prompt=cfg.get("prompt") or None, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segs).strip()


# ---------- основная логика ----------

class App:
    def __init__(self, cfg, overlay):
        self.cfg = cfg
        self.ov = overlay
        self.model = None
        self.recording = False
        self.busy = False
        self.chunks = []
        self.stream = None
        self.live = None
        self.target = None
        self.lock = threading.Lock()
        self.key = cfg["hotkey"].upper()
        self.learn_key = cfg["learn_hotkey"].upper().replace("SHIFT", "Shift")
        self.undo = None                 # (до какого времени можно отменить, прежний словарь)
        self.learning = threading.Lock()
        from popup import Popup
        self.popup = Popup(log)
        from slovar import Slovar
        self.slovar = Slovar(os.path.join(BASE, "slovar.json"), past_texts(), os.path.join(BASE, "my_terms.json"))

    def beep(self, f, ms):
        if self.cfg.get("beep"):
            import winsound
            threading.Thread(target=winsound.Beep, args=(f, ms), daemon=True).start()

    def toggle(self):
        with self.lock:
            if self.busy:
                return
            if self.model is None:
                self.ov.show("Модель ещё загружается, секунду…", "#8A6D1F", 2)
                return
            if not self.recording:
                self.start()
            else:
                self.recording = False
                self.busy = True
                threading.Thread(target=self.finish, daemon=True).start()

    def start(self):
        import sounddevice as sd
        self.target = ctypes.windll.user32.GetForegroundWindow()
        self.chunks = chunks = []
        self.live = None
        self.ov.reset()

        def cb(indata, frames, t, status):
            block = indata[:, 0].copy()
            chunks.append(block)
            self.ov.feed(block)

        try:
            self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32",
                                         blocksize=512, callback=cb)
            self.stream.start()
        except Exception as e:
            log("микрофон:", e)
            self.ov.show("Не вижу микрофон – проверь его в Windows", "#B3261E", 4)
            return
        self.recording = True
        if hasattr(self.model, "decode"):     # GigaAM начинает распознавать сразу
            from gigaam_engine import Live
            self.live = Live(self.model, lambda: chunks).start()
        log("запись началась")
        self.beep(880, 90)
        self.ov.listen()

    def finish(self):
        import numpy as np
        try:
            self.stream.stop(); self.stream.close()
            self.beep(660, 90)
            audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype="float32")
            log(f"запись остановлена, {len(audio)/16000:.1f} с")
            if len(audio) < 16000 * 0.3:
                self.ov.show("Пусто – ничего не записалось", "#555555", 2)
                return
            self.ov.think()
            t0 = time.time()
            text = self.live.finish() if self.live else transcribe(self.model, audio, self.cfg)
            log(f"{len(audio)/16000:.1f} с речи → {time.time()-t0:.1f} с: {text if self.cfg.get('log_text') else len(text)}")
            if not text:
                self.ov.show("Не расслышал, попробуй ещё раз", "#555555", 2)
                return
            fixed = self.slovar.fix(text)
            if fixed != text and self.cfg.get("log_text"):
                log("словарь:", fixed)
            self.paste(fixed + (" " if self.cfg.get("space_after") and not self.cfg.get("auto_send") else ""))
            self.slovar.remember(fixed)
            self.ov.hide()
        except Exception:
            log(traceback.format_exc())
            self.ov.show("Ошибка – подробности в diktovka.log", "#B3261E", 4)
        finally:
            if self.live:
                self.live.stop.set()
            self.busy = False

    def paste(self, text, send=True):
        import pyperclip
        u = ctypes.windll.user32
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
        pyperclip.copy(text)
        if self.target and u.GetForegroundWindow() != self.target:
            u.SetForegroundWindow(self.target)
            time.sleep(0.15)
        time.sleep(0.05)
        press([0x11, 0x56])          # Ctrl+V
        if send and self.cfg.get("auto_send"):
            time.sleep(0.15)
            press([0x0D])            # Enter
        time.sleep(0.4)
        if old is not None:
            try:
                pyperclip.copy(old)
            except Exception:
                pass

    def teach(self):
        """Shift+F8: выделено неверное слово – спросить, как правильно; выделена уже исправленная фраза – найти разницу."""
        if self.recording or self.busy or not self.learning.acquire(blocking=False):
            return
        try:
            if self.undo and time.time() < self.undo[0]:
                self.slovar.restore(self.undo[1])
                self.undo = None
                log("словарь: отменено")
                self.ov.show("Забыл – оставил как было", "#8A6D1F", 2)
                return
            u = ctypes.windll.user32
            window = u.GetForegroundWindow()
            raw = selected_text()
            text = raw.strip()
            if not text:
                self.ov.show(f"Выдели неправильное слово и нажми {self.learn_key}", "#8A6D1F", 4)
                return
            if len(text) > 1500:
                self.ov.show("Слишком много текста – выдели слово или фразу", "#8A6D1F", 4)
                return
            pairs = self.slovar.compare(text) if self.slovar.recent else None
            if not pairs:                          # текст ещё не исправлен – спросить, как правильно
                new = self.popup.ask(text)
                if new is None or new == text:
                    return
                pairs = self.slovar.correct(text, new)
                name = ctypes.create_unicode_buffer(64)
                u.GetClassNameW(window, name, 64)
                if name.value not in TERMINALS:    # в терминале вставка не заменяет выделенное
                    self.target = window
                    self.paste(raw.replace(text, new), send=False)
                text = new
            if not pairs:
                self.ov.show("Исправил, но не запомнил: выдели слово вместе с соседним", "#555555", 4)
            else:
                pairs = pairs[:5]
                self.undo = time.time() + 5.5, self.slovar.learn(pairs)
                for x, y in pairs if self.cfg.get("log_text") else ():
                    log(f"словарь: запомнил «{x}» → «{y}»")
                self.slovar.recent[0:0] = [text]       # правка уже учтена
                cut = lambda s: s if len(s) < 34 else s[:32] + "…"
                more = f"  и ещё {len(pairs) - 1}" if len(pairs) > 1 else ""
                if getattr(self, "icon", None):
                    self.icon.update_menu()
                self.ov.learn(cut(pairs[0][0]), cut(pairs[0][1]), "Запомнил" + more, 5)
        except Exception:
            log(traceback.format_exc())
            self.ov.show("Ошибка – подробности в diktovka.log", "#B3261E", 4)
        finally:
            self.learning.release()

    def load(self):
        try:
            self.ov.show("Диктовка: загружаю модель…", "#555555")
            t0 = time.time()
            self.model, where, name = load_engine(self.cfg)
            log(f"модель {name} загружена на {where} за {time.time()-t0:.1f} с")
            self.ov.show(f"Диктовка готова – жми {self.key}  ({name}, {where})", "#2E7D32", 4)
        except Exception:
            log(traceback.format_exc())
            self.ov.show("Модель не загрузилась – смотри diktovka.log", "#B3261E", 8)


TERMINALS = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "mintty", "PseudoConsoleWindow"}


def past_texts():
    """Прошлые диктовки из лога – чтобы отличать обычные слова от ошибок."""
    import re
    try:
        with open(LOG, encoding="utf-8", errors="replace") as f:
            return re.findall(r"с речи → [\d.]+ с: (.*)", f.read())
    except OSError:
        return []


def selected_text():
    """Выделенный текст активного окна. Буфер обмена возвращаем как был."""
    import pyperclip
    u = ctypes.windll.user32
    for _ in range(100):                 # ждём, пока человек отпустит Shift+F8
        if not any(u.GetAsyncKeyState(k) & 0x8000 for k in (0x10, 0x11, 0x12, 0x5B, 0x77)):
            break
        time.sleep(.02)
    try:
        old = pyperclip.paste()
    except Exception:
        old = None
    seq = u.GetClipboardSequenceNumber()
    u.keybd_event(0x11, 0, 0, 0)         # Ctrl+Insert: копирует везде, а в терминале не прерывает команду
    u.keybd_event(0x2D, 0, 1, 0); u.keybd_event(0x2D, 0, 3, 0)
    u.keybd_event(0x11, 0, 2, 0)
    for _ in range(35):
        time.sleep(.02)
        if u.GetClipboardSequenceNumber() != seq:
            break
    else:
        return ""
    time.sleep(.05)
    text = pyperclip.paste()
    if old is not None:
        pyperclip.copy(old)
    return text


def press(vks):
    # нажать и отпустить сочетание клавиш (виртуальные коды Windows)
    kb = ctypes.windll.user32.keybd_event
    for vk in vks:
        kb(vk, 0, 0, 0)
    for vk in reversed(vks):
        kb(vk, 0, 2, 0)  # KEYEVENTF_KEYUP


MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
NAMED = {"space": 0x20, "pause": 0x13, "insert": 0x2D, "home": 0x24, "end": 0x23,
         "pageup": 0x21, "pagedown": 0x22, "scrolllock": 0x91, "capslock": 0x14,
         "`": 0xC0, "tab": 0x09, "enter": 0x0D}


def parse_hotkey(s):
    mods, vk = 0, None
    for part in s.lower().replace(" ", "").split("+"):
        if part in MODS:
            mods |= MODS[part]
        elif part in NAMED:
            vk = NAMED[part]
        elif len(part) >= 2 and part[0] == "f" and part[1:].isdigit():
            vk = 0x6F + int(part[1:])          # F1 = 0x70
        elif len(part) == 1 and part.isalnum():
            vk = ord(part.upper())
    if vk is None:
        raise ValueError(f"Не понял клавишу «{s}» в config.json")
    return mods, vk


def hotkey_loop(app):
    # Системная горячая клавиша Windows: в отличие от перехвата клавиатуры,
    # не отключается после сна, блокировки экрана или подвисания.
    from ctypes import wintypes
    u = ctypes.windll.user32
    try:
        mods, vk = parse_hotkey(app.cfg["hotkey"])
    except Exception as e:
        log(e); app.ov.show(str(e), "#B3261E", 8); return
    if not u.RegisterHotKey(None, 1, mods | 0x4000, vk):   # 0x4000 – без автоповтора
        log("RegisterHotKey не удалось, клавиша занята:", app.cfg["hotkey"])
        app.ov.show(f"{app.key} занята другой программой – смени клавишу в config.json", "#B3261E", 10)
        return
    try:
        mods, vk = parse_hotkey(app.cfg["learn_hotkey"])
        if not u.RegisterHotKey(None, 2, mods | 0x4000, vk):
            log("клавиша обучения занята:", app.cfg["learn_hotkey"])
    except Exception as e:
        log(e)
    msg = wintypes.MSG()
    while u.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
        if msg.message == 0x0312:  # WM_HOTKEY
            if msg.wParam == 2:
                threading.Thread(target=app.teach, daemon=True).start()
            else:
                app.toggle()


def tray(app):
    try:
        import pystray
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((2, 2, 62, 62), fill="#567FE8")
        d.rounded_rectangle((24, 12, 40, 40), 8, fill="white")
        d.arc((16, 22, 48, 48), 0, 180, fill="white", width=4)
        d.line((32, 48, 32, 54), fill="white", width=4)

        def open_cfg(icon, item):
            os.startfile(CFG_PATH)

        def quit_(icon, item):
            icon.stop()
            os._exit(0)

        def forget(rule):
            def click(icon, item):
                app.slovar.forget(rule)
                icon.update_menu()
            return click

        def learned():                   # выученные слова; щелчок – забыть
            rules = list(reversed(app.slovar.learned))[:25]
            if not rules:
                yield pystray.MenuItem(f"Пока пусто: выдели слово, {app.learn_key}", None, enabled=False)
            for r in rules:
                yield pystray.MenuItem(f"{r['from']} → {r['to']}   (забыть)", forget(r))

        def look(key):                   # вид волны меняется сразу, без перезапуска
            def click(icon, item):
                app.ov.style = key
                save_cfg("style", key)
                if not (app.recording or app.busy):
                    app.ov.show(f"Вид: {STYLES[key][0].lower()}", "#2E7D32", 2)
            return click

        from wave_overlay import STYLES
        icon = pystray.Icon("diktovka", img, f"Диктовка ({app.key})", menu=pystray.Menu(
            pystray.MenuItem(f"Запись: {app.key}", lambda i, it: app.toggle(), default=True),
            pystray.MenuItem("Выученные слова", pystray.Menu(learned)),
            pystray.MenuItem("Вид волны", pystray.Menu(*(
                pystray.MenuItem(name, look(key), checked=lambda it, key=key: app.ov.style == key, radio=True)
                for key, (name, _) in STYLES.items()))),
            pystray.MenuItem("Запускать вместе с Windows", lambda i, it: autostart(not autostart()),
                             checked=lambda it: autostart(), visible=EXE),
            pystray.MenuItem("Настройки (config.json)", open_cfg),
            pystray.MenuItem("Выход", quit_),
        ))
        icon.run_detached()
        app.icon = icon
    except Exception as e:
        log("трей:", e)


def autostart(on=None):
    """Автозапуск собранной программы: без аргумента – узнать, с аргументом – включить или выключить."""
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as k:
        if on:
            winreg.SetValueEx(k, "Diktovka", 0, winreg.REG_SZ, f'"{sys.executable}"')
        elif on is False:
            winreg.DeleteValue(k, "Diktovka")
        try:
            return winreg.QueryValueEx(k, "Diktovka")[0] == f'"{sys.executable}"'
        except OSError:
            return False


def single_instance():
    ctypes.windll.kernel32.CreateMutexW(None, False, "Global\\Diktovka_exe" if EXE else "Global\\Diktovka_AIM")
    return ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS


def main():
    cfg = load_cfg()
    threading.excepthook = lambda e: log("сбой в потоке:", "".join(traceback.format_exception(e.exc_type, e.exc_value, e.exc_traceback)))

    if "--download" in sys.argv:          # вызывается установщиком: скачать модель и проверить
        m, where, name = load_engine(cfg)
        print(f"OK: модель {name} работает, считает {where}")
        return
    if "--test" in sys.argv:              # проверка на файле: --test file.wav [итог.txt]
        import numpy as np, wave
        i = sys.argv.index("--test")
        with wave.open(sys.argv[i + 1]) as w:      # 16 кГц, моно, 16 бит
            audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768
        m, where, name = load_engine(cfg)
        t0 = time.time()
        text = transcribe(m, audio, cfg)
        out = f"{name}, {where}, {len(audio)/16000:.1f} с речи распознано за {time.time()-t0:.1f} с: {text}"
        if len(sys.argv) > i + 2:                  # у собранной программы нет консоли – пишем в файл
            with open(sys.argv[i + 2], "w", encoding="utf-8") as f:
                f.write(out)
        else:
            print(out)
        return

    if EXE and cfg["engine"] != "whisper" and not model_dir():
        no_model()
        return

    if not single_instance():
        ctypes.windll.user32.MessageBoxW(None, "Диктовка уже запущена – значок микрофона возле часов.", "Диктовка", 0x40)
        return

    from wave_overlay import Overlay
    ov = Overlay(log, cfg["style"])
    app = App(cfg, ov)
    threading.Thread(target=hotkey_loop, args=(app,), daemon=True).start()
    threading.Thread(target=app.load, daemon=True).start()
    tray(app)
    log("запущена, клавиша", cfg["hotkey"])
    ov.run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
