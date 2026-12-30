# Окошко исправления: показывает, что услышала диктовка, и даёт вписать правильный вариант.
# Живёт в своём потоке постоянно (Tk нельзя создавать и удалять в разных потоках).
import ctypes, queue, threading

BG, FIELD, TEXT, DIM, RED, EDGE = "#1B1B27", "#2A2A3B", "#F5F5F7", "#8E8EA6", "#FF7C7C", "#7C6CFF"


class Popup:
    def __init__(self, log=print):
        self.log, self.q = log, queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def ask(self, old):
        """Спросить правильный вариант. Вернёт текст или None, если передумали."""
        answer = queue.Queue()
        self.q.put((old, answer))
        return answer.get()

    def _run(self):
        try:
            import tkinter as tk
            self.root = r = tk.Tk()
            r.withdraw(); r.overrideredirect(True); r.attributes("-topmost", True); r.configure(bg=BG)
            top = tk.Frame(r, bg=BG); top.pack(fill="x", padx=18, pady=(13, 7))
            self.was = tk.Label(top, bg=BG, fg=RED, font=("Segoe UI", 12, "overstrike"))
            self.head = tk.Label(top, bg=BG, fg=DIM, font=("Segoe UI", 11))
            self.was.pack(side="left"); self.head.pack(side="left")
            box = tk.Frame(r, bg=FIELD); box.pack(fill="both", padx=16)
            self.t = tk.Text(box, bg=FIELD, fg=TEXT, insertbackground=TEXT, selectbackground="#5A4FCF", selectforeground=TEXT,
                             inactiveselectbackground="#5A4FCF", font=("Segoe UI", 14), bd=0, highlightthickness=0,
                             wrap="word", undo=True, padx=11, pady=7)
            self.t.pack(fill="both", expand=True)
            tk.Label(r, text="Enter – заменить и запомнить     Esc – отмена", bg=BG, fg=DIM, font=("Segoe UI", 9)).pack(pady=(7, 11))
            self.t.bind("<Return>", lambda e: self._close(True))
            self.t.bind("<Escape>", lambda e: self._close(False))
            self.t.bind("<Control-KeyPress>", self._ctrl)
            self.answer = None
            r.update_idletasks()
            self.hwnd = ctypes.windll.user32.GetParent(r.winfo_id()) or r.winfo_id()
            dwm = ctypes.windll.dwmapi.DwmSetWindowAttribute     # скруглённые углы и цветной ободок (Windows 11)
            rgb = int(EDGE[5:7] + EDGE[3:5] + EDGE[1:3], 16)
            for attr, val in ((33, 2), (34, rgb)):
                dwm(self.hwnd, attr, ctypes.byref(ctypes.c_int(val)), 4)
            r.after(80, self._poll)
            r.mainloop()
        except Exception as e:
            self.log("окошко исправления:", e)
            while True:                                          # не подвешивать того, кто спросил
                self.q.get()[1].put(None)

    def _ctrl(self, e):
        # на русской раскладке Tk не узнаёт Ctrl+V и соседей – смотрим на саму клавишу
        do = {86: "<<Paste>>", 67: "<<Copy>>", 88: "<<Cut>>", 65: "<<SelectAll>>", 90: "<<Undo>>"}.get(e.keycode)
        if do:
            self.t.event_generate(do)
            return "break"

    def _poll(self):
        try:
            old, answer = self.q.get_nowait()
            self._open(old, answer)
        except queue.Empty:
            pass
        if self.answer and self.ready and ctypes.windll.user32.GetForegroundWindow() != self.hwnd:
            self._close(False)                                   # щёлкнули мимо – отмена
        self.root.after(80, self._poll)

    def _open(self, old, answer):
        import tkinter.font as tkf
        r, t = self.root, self.t
        self.answer, self.ready = answer, False
        short = len(old.split()) <= 5 and len(old) <= 48
        self.was.configure(text=old if short else "")
        self.head.configure(text="  →  как правильно?" if short else "Исправь слова, которые услышаны неверно")
        t.delete("1.0", "end"); t.insert("1.0", old); t.edit_reset()
        need = tkf.Font(font=t["font"]).measure(old)
        width = max(400, min(820, need + 80))
        t.configure(width=1, height=min(8, 1 + need * 11 // 10 // (width - 62)))
        t.tag_remove("sel", "1.0", "end")
        if short:
            t.tag_add("sel", "1.0", "end-1c")                    # сразу печатай поверх
        t.mark_set("insert", "end-1c" if short else "1.0")
        r.geometry(f"{width}x10"); r.update_idletasks()
        h = r.winfo_reqheight()
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.geometry(f"{width}x{h}+{(sw - width) // 2}+{sh - 176 - h}")
        r.deiconify(); r.lift(); r.attributes("-topmost", True)
        u = ctypes.windll.user32
        u.SetForegroundWindow(self.hwnd)
        if u.GetForegroundWindow() != self.hwnd:                 # Windows не отдала фокус – приём с Alt
            u.keybd_event(0x12, 0, 0, 0); u.SetForegroundWindow(self.hwnd); u.keybd_event(0x12, 0, 2, 0)
        t.focus_force()
        r.after(400, lambda: setattr(self, "ready", True))

    def _close(self, ok):
        if self.answer:
            text = self.t.get("1.0", "end-1c").replace("\n", " ").strip()
            self.root.withdraw()
            a, self.answer = self.answer, None
            a.put(text if ok and text else None)
        return "break"
