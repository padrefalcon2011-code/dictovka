# python tests/test_slovar.py – словарь: замены, обучение, защита частых слов
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from slovar import Slovar

s = Slovar(os.path.join(tempfile.gettempdir(), "diktovka-test-slovar.json"))
s.learned = []
s._compile()
for said, want in [("Поправь пул реквест через ви пи эн.", "Поправь pull request через VPN."),
                   ("Скачай модель Suginface.", "Скачай модель Hugging Face."),
                   ("Поменяй в конфиг точка json параметр.", "Поменяй в config.json параметр."),
                   ("Нашли карту клада.", "Нашли карту клада."),
                   ("Простой интерфейс и surface.", "Простой интерфейс и surface.")]:
    assert s.fix(said) == want, s.fix(said)

s._save = s._compile                                  # тест ничего не пишет на диск
s.remember("Обнови таблицу репманс нал.")
before = s.learn(s.correct("репманс нал", "RepMonthNull"))
assert s.fix("Проверь Репманс Нал!") == "Проверь RepMonthNull!"
s.restore(before)
assert s.fix("Проверь репманс нал") == "Проверь репманс нал"

s.remember("Вот, напиши письмо.")
assert s.correct("Вот", "Олег") == [("Вот, напиши", "Олег, напиши")]    # частое слово – только с соседом
s.remember("Сделай короткий отчёт.")
assert s.compare("Напиши короткий отчёт.") == []                        # смена формулировки – не ошибка

for _ in range(9):                                                      # имя звучит часто, но сосед ему не нужен
    s.remember("Клод, я хочу проверить.")
assert s.correct("Клод", "Claude") == [("Клод", "Claude")]
before = s.learn([("Клод", "Claude")])
assert s.fix("Твоё имя: Клод, клоуд, клауд.") == "Твоё имя: Claude, Claude, Claude."
assert s.fix("Спроси у Клода.") == "Спроси у Клода."
s.remember("Claude, Клюд, Claude.")                                    # повторы вокруг не мешают
assert s.correct("Клюд", "Claude") == [("Клюд", "Claude")]
assert s.compare("Claude, Claude, Claude.") == [("Клюд", "Claude")]
s.remember("Клюд, Клюд, Кулод, посмотрим.")
assert s.correct("Клюд, Клюд, Кулод", "Claude, Claude, Claude") == [("Клюд", "Claude"), ("Кулод", "Claude")]
s.restore(before)
assert s.fix("Привет, клоуд.") == "Привет, Клод."
print("ок")
