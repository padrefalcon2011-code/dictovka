# Словарь диктовки: исправляет готовый текст и учится на правках человека.
# learned – выученное по клавише (slovar.json), TERMS – рабочие термины, которые модель пишет вразнобой.
import difflib, json, os, re, threading

#        как писать       как модель это слышит                                     искать похожее на слух
TERMS = [("Hugging Face", ["хаггинг фейс", "хагинг фейс", "hacking face"],           "huggingface"),
         ("DeepSeek",     ["дип сик", "дипсик", "deep seek"],                         None),
         ("pull request", ["пул request", "пул реквест", "пул-реквест", "пол реквест", "пол-реквест", "пулреквест"], None),
         ("config.json",  ["конфиг точка json", "config точка json", "конфиг точка джейсон", "конфиг json", "конфиг джейсон"], None),
         (".json",        [" точка json", " точка джейсон"],                          None),
         ("VPN",          ["випиэн", "ви пи эн", "ви-пи-эн", "випиен", "вэпээн", "впн"], None),
         ("CPU",          ["цпу"],                                                    None),
         ("GPU",          ["гпу"],                                                    None),
         ("SQL-запрос",   ["скл запрос", "скуль запрос", "эскуэль запрос"], None),
         ("Клод",         ["клод", "клоуд", "клауд", "клот", "клуд"],                         None),
         ("Клода",        ["клода", "клоуда", "клауда", "клуда"],                     None),
         ("Клоду",        ["клоду", "клоуду", "клауду", "клуду"],                              None),
         ("Клодом",       ["клодом", "клоудом", "клаудом", "клудом"],                           None)]
# обращение («Клод, напиши…») в начале фразы модель иногда слышит как «Вот, напиши…»; имя – в my_terms.json
def call_rule():
    return re.compile(r"^(?:вот|клад|код|плот|клуб|флот), (?=(?:пожалуйста, )?(?:напиши|проверь|сделай|найди|скажи|открой|запусти|"
                      r"поправь|исправь|добавь|покажи|подумай|расскажи|убери|создай|прочитай|удали|объясни|переделай|спроси|сравни)\b)", re.I)


# частые слова: их меняем только вместе с соседним, иначе одна правка испортит всю речь
COMMON = set("""а без более больше будет будут будь бы был была были было быть в вам вас ведь весь вместе вниз во вообще вопрос вот время все всегда
всего всем всех всё всю вы где говорить говорю год года году да давай давайте даже два дело делать день для до должен должно должны друг другой ещё
если есть еще же за завтра здесь и из или именно иногда их к каждый как какая какие какой когда кого код которая которые который кто куда лет ли лучше
людей люди место меня мне много может можно мой моя мы на над надо например нам нас наш не него нее ней некоторые нельзя нет неё ни никто ничего но
новый ну нужно о об один одна одно около он она они оно опять от очень перед план по под пожалуйста пока понял после потом потому почему почти при про
просто проверь работа работает работать раз с сам самый свой сделай сделать себе себя сегодня сейчас скажи сколько слово слушай смотри снова со совсем
спасибо сразу так также такая такие такой там твой тебе тебя тем теперь то тогда того тоже той только том тот три ту тут ты у уже хорошо хотел хочу
хоть чего чем через что чтобы чуть эта эти это этого этой этом этот эту я текст письмо файл дома дом город привет напиши написать посмотри открой""".split())
TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
              "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sch  y  e yu ya".split(" ")))
WORD = r"[\w]+(?:[-.][\w]+)*"


def words(s):
    return re.findall(WORD, s)


def sound(s):
    return re.sub(r"[^a-z]", "", "".join(TR.get(c, c) for c in s.lower()))


def pattern(phrase):
    """Фраза без учёта регистра, ё/е и знаков препинания между словами."""
    lead = r"\s*" if phrase.startswith(" ") else r"(?<![\w.-])"
    body = r"[\s,.:;!?–-]+".join(re.escape(w).replace("ё", "е").replace("е", "[её]") for w in re.findall(r"[\w]+", phrase.lower()))
    return re.compile(lead + body + r"(?![\w])", re.I)


class Slovar:
    def __init__(self, path, history=(), personal=None):
        self.path, self.lock = path, threading.Lock()
        self.learned = []                                    # [{"from": ..., "to": ...}]
        try:
            with open(path, encoding="utf-8") as f:
                self.learned = json.load(f)
        except FileNotFoundError:
            pass
        except Exception:                                    # битый файл не теряем
            os.replace(path, path + ".bad")
        self.usual = {}                                      # как часто слово встречалось в диктовках
        for t in history:
            self.count(t)
        self.recent = []
        mine = {}
        try:                                                 # личные термины: {"call": имя, "terms": [[как писать, [варианты], на слух]]}
            with open(personal or "", encoding="utf-8") as f:
                mine = json.load(f)
        except OSError:
            pass
        terms = [tuple(t) for t in mine.get("terms", [])] + TERMS
        self.names, self.call, self.call_rx = {t[0] for t in terms}, mine.get("call"), call_rule()
        if self.call:
            self.names.add(self.call)
        self.names_low = {n.lower() for n in self.names}
        self.terms = [(pattern(a), to) for to, al, _ in terms for a in sorted(al, key=len, reverse=True)]
        self.alike = [(k, to) for to, _, k in terms if k]
        self._compile()

    def _compile(self):
        self.rules = [(pattern(r["from"]), r["to"]) for r in sorted(self.learned, key=lambda r: -len(r["from"]))]
        self.own = {r["from"].lower(): r["to"] for r in self.learned}   # «клоуд» -> «Клод» -> как научил человек

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.learned, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)
        self._compile()

    def count(self, text):
        for w in set(words(text.lower())):
            self.usual[w] = self.usual.get(w, 0) + 1

    def fix(self, text):
        def put(to):
            def f(m):
                start = not re.search(r"\w", text_now[:m.start()]) or re.search(r"[.!?]\s*$", text_now[:m.start()])
                return to[0].upper() + to[1:] if start and to.islower() and m.group(0).strip()[:1].isupper() else to
            return f
        text_now = text
        for rx, to in self.rules + [(rx, self.own.get(to.lower(), to)) for rx, to in self.terms]:
            text_now = rx.sub(put(to), text_now)
        if self.call:
            text_now = self.call_rx.sub(self.own.get(self.call.lower(), self.call).replace("\\", r"\\") + ", ", text_now)
        # длинные названия узнаём на слух: Suginface, Signface…
        for key, to in self.alike:
            text_now = self._alike(text_now, key, self.own.get(to.lower(), to))
        return text_now

    @staticmethod
    def _alike(text, key, to):
        ws = list(re.finditer(r"(?<![\w.])[^\W\d_]+(?![\w])", text))
        found = []                                           # (сходство, начало, конец)
        for i, m in enumerate(ws):
            s = sound(m.group(0))
            face = key.endswith("face") and s.endswith("face") and len(s) >= 7 and s not in ("interface", "surface", "typeface", "boldface")
            score = difflib.SequenceMatcher(None, s, key).ratio()
            if face or score >= .72 and abs(len(s) - len(key)) <= 3:
                found.append((max(score, .72), m.start(), m.end()))
            if i + 1 < len(ws) and text[m.end():ws[i + 1].start()] in (" ", "-") and min(len(m.group(0)), len(ws[i + 1].group(0))) >= 3:
                pair = difflib.SequenceMatcher(None, s + sound(ws[i + 1].group(0)), key).ratio()
                if pair >= .72 and pair > score:
                    found.append((pair, m.start(), ws[i + 1].end()))
        done = len(text) + 1
        for _, a, b in sorted(found, key=lambda f: (-f[2], f[1])):   # с конца, широкие раньше
            if b <= done:
                text, done = text[:a] + to + text[b:], a
        return text

    def remember(self, text):
        """Последние вставленные диктовки – с ними сравниваем правку."""
        self.recent = [text] + self.recent[:4]
        self.count(text)

    def source(self, part):
        """Последняя диктовка, из которой взят этот кусок, или None."""
        return next((t for t in self.recent if part.lower() in t.lower()), None)

    def correct(self, old, new):
        """Человек прямо указал: old надо писать как new. Вернуть пары для запоминания."""
        t = self.source(old)
        if t:                                                # вся диктовка нужна, чтобы взять соседнее слово
            i = t.lower().index(old.lower())
            return self.compare(t[:i] + new + t[i + len(old):], [t], True) or []
        return self.compare(new, [old], True) or ([(old, new)] if len(words(old)) <= 5 and not self.common(old) else [])

    def common(self, w):
        w = w.lower()                                        # имена и термины соседа не требуют, даже если звучат часто
        return w not in self.names_low and (w in COMMON or self.usual.get(w, 0) >= 5)

    def compare(self, fixed, recent=None, sure=False):
        """Найти в правке заменённые слова. Вернуть [(как было, как надо)] или None, если это другая фраза.
        sure – человек прямо сказал, что это исправление, а не смена формулировки."""
        b = list(re.finditer(WORD, fixed))
        best = None
        for t in recent or self.recent:
            a = list(re.finditer(WORD, t))
            sm = difflib.SequenceMatcher(None, [m.group(0).lower() for m in a], [m.group(0).lower() for m in b], autojunk=False)
            hit, ops = sum(k.size for k in sm.get_matching_blocks()), sm.get_opcodes()
            if len(a) == len(b):                             # слов столько же: сверяем по местам, иначе путают повторы («Claude, Клуд, Claude»)
                same = [x.group(0).lower() == y.group(0).lower() for x, y in zip(a, b)]
                if sum(same) >= hit:
                    cuts = [0] + [i for i in range(1, len(a)) if same[i] != same[i - 1]] + [len(a)]
                    ops = [("equal" if same[i] else "replace", i, j, i, j) for i, j in zip(cuts, cuts[1:]) if i < j]
            if (hit and hit >= len(b) * .4 or sure) and (best is None or hit > best[0]):
                best = hit, t, a, ops
        if not best:
            return None
        _, t, a, ops = best
        out = []
        for op, i1, i2, j1, j2 in ops:
            if op == "equal":                                # одинаковые слова, но другой регистр: клод -> Клод
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    x, y = a[i].group(0), b[j].group(0)
                    if x != y and i and y[1:] != y[1:].lower():
                        out.append((x, y))
                continue
            if op != "replace" or i2 - i1 > 4 or j2 - j1 > 4:
                continue
            # выделили часть диктовки: лишние слова по краям – не правка
            if (i1 == 0 and j1 == 0 or i2 == len(a) and j2 == len(b)) and i2 - i1 > (j2 - j1) + 2:
                continue
            new = {m.group(0) for m in b[j1:j2]}
            if len(new) == 1 and i2 - i1 == j2 - j1 > 1:      # «Клуд, Клот» -> «Claude, Claude»: это разные ошибки в одном слове
                out += [(w, *new) for w in dict.fromkeys(m.group(0) for m in a[i1:i2]) if not self.common(w)]
                continue
            x, y = " ".join(m.group(0) for m in a[i1:i2]), fixed[b[j1].start():b[j2 - 1].end()]
            # оба слова обычные и звучат по-разному – человек сменил формулировку, а не исправил ошибку
            if not sure and (all(w.lower() in COMMON or self.usual.get(w.lower(), 0) >= 2 for w in words(x) + words(y)) and y not in self.names
                    and difflib.SequenceMatcher(None, sound(x), sound(y)).ratio() < .6):
                continue
            if i2 - i1 == 1 and self.common(x):      # обычное слово меняем только вместе с соседом
                if i2 < len(a) and j2 < len(b):
                    x, y = t[a[i1].start():a[i2].end()], fixed[b[j1].start():b[j2].end()]
                elif i1 and j1:
                    x, y = t[a[i1 - 1].start():a[i2 - 1].end()], fixed[b[j1 - 1].start():b[j2 - 1].end()]
                else:
                    continue
            out.append((x, y))
        return out

    def learn(self, pairs):
        with self.lock:
            before = list(self.learned)
            for x, y in pairs:
                self.learned = [r for r in self.learned if r["from"].lower() != x.lower()] + [{"from": x, "to": y}]
            self._save()
            return before

    def restore(self, before):
        with self.lock:
            self.learned = before
            self._save()

    def forget(self, rule):
        self.restore([r for r in self.learned if r != rule])
