# GigaAM Multilingual v2 (Сбер, MIT) через sherpa-onnx, на процессоре.
# Live распознаёт речь, пока человек ещё говорит: режет запись по паузам и считает куски в фоне.
import os, threading, time
import numpy as np

SR = 16000
MIN_S, MAX_S, PAUSE_S = 12, 20, .45     # кусок не короче, не длиннее; пауза, на которой можно резать
STEP = SR // 20                         # 50 мс


class GigaAM:
    def __init__(self, folder, threads=8):
        import sherpa_onnx
        f = lambda n: os.path.join(folder, n)
        for n in ("encoder.int8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
            if not os.path.exists(f(n)):
                raise FileNotFoundError(f(n))
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f("encoder.int8.onnx"), decoder=f("decoder.onnx"), joiner=f("joiner.onnx"),
            tokens=f("tokens.txt"), model_type="nemo_transducer",
            num_threads=min(threads, os.cpu_count() or 4))
        self.decode(np.zeros(SR, "float32"))            # прогрев

    def decode(self, audio):
        if len(audio) < SR * .1:
            return ""
        s = self.rec.create_stream()
        s.accept_waveform(SR, audio)
        self.rec.decode_stream(s)
        return s.result.text.strip()

    def transcribe(self, audio):
        """Готовая запись целиком (файл)."""
        live = Live(self, lambda: [audio])
        return live.finish()


def find_cut(a):
    """Где отрезать готовый кусок: (позиция, настоящая ли пауза) или None, если рано."""
    if len(a) < MIN_S * SR:
        return None
    n = min(len(a), MAX_S * SR) // STEP
    e = np.sqrt((a[:n * STEP].reshape(n, STEP) ** 2).mean(1))
    k = int(PAUSE_S * SR / STEP)
    speech = np.percentile(e, 90)
    quiet = e < max(speech * .12, .0008)
    run = 0
    for i, q in enumerate(quiet):                       # первая настоящая пауза после MIN_S
        run = run + 1 if q else 0
        if run >= k and i * STEP >= MIN_S * SR:
            return (i + 1 - k // 2) * STEP, True
    if len(a) < MAX_S * SR:
        return None
    lo = MIN_S * SR // STEP                             # пауз нет – режем в самом тихом месте
    w = np.convolve(e, np.ones(6) / 6, "same")
    return (lo + int(w[lo:].argmin())) * STEP + STEP // 2, False


class Live:
    def __init__(self, model, chunks):
        """chunks() – текущий список кусков звука; он только растёт."""
        self.model, self.chunks = model, chunks
        self.used = 0
        self.rest = np.zeros(0, "float32")
        self.parts = []                                 # (текст, закончился ли на паузе)
        self.stop = threading.Event()
        self.thread = self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _pull(self):
        new = self.chunks()[self.used:]
        self.used += len(new)
        if new:
            self.rest = np.concatenate([self.rest, *new])

    def _step(self):
        cut = find_cut(self.rest)
        if not cut:
            return False
        text = self.model.decode(self.rest[:cut[0]])
        self.rest = self.rest[cut[0]:]
        self.parts.append((text, cut[1]))
        return True

    def _loop(self):
        try:
            while not self.stop.is_set():
                self._pull()
                if not self._step():
                    self.stop.wait(.2)
        except Exception as e:
            self.error = e

    def finish(self):
        """Запись закончена: досчитать остаток и склеить текст."""
        self.stop.set()
        if self.thread:
            self.thread.join()
        if self.error:
            raise self.error
        self._pull()
        while self._step():
            pass
        self.parts.append((self.model.decode(self.rest), True))
        out, glue = "", False
        for text, pause in self.parts:
            if text:
                if glue and out:                        # разрезали посреди фразы – убрать лишнюю точку и заглавную
                    out = out.rstrip(".")
                    w = text.split()[0]
                    if w[1:] == w[1:].lower() and not w.isascii():
                        text = text[0].lower() + text[1:]
                out = f"{out} {text}".strip()
                glue = not pause
        return out
