import ctypes, json, os, queue, re, socket, subprocess, sys, threading, winsound
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT = ROOT / 'output'
LOG = ROOT / 'logs/last.log'
OUT.mkdir(exist_ok=True)
LOG.parent.mkdir(exist_ok=True)

import roles
from coordinator import BusyError, GpuLock, build_bert_env, build_gsv5_env, evict_other_residents, register_resident_pid

# Refined Studio Palette
BG = '#eef2fa'
CARD = '#ffffff'
PANEL_BG = '#f6f8fd'
SLOT = '#e2e8f5'
BORDER = '#d5dfef'
TEXT = '#131b33'
MUTED = '#5e6b87'
ACCENT = '#4355d6'
ACCENT_HOVER = '#3444b8'
ACCENT_SOFT = '#ebefff'
BTN_BG = '#e6ecf7'
BTN_HOVER = '#d6e0f2'
OK_COLOR = '#15803d'
RUN_COLOR = '#2563eb'
ERR_COLOR = '#dc2626'

FONT = ('Microsoft YaHei UI', 10)
FONT_SM = ('Microsoft YaHei UI', 9)
FONT_BOLD = ('Microsoft YaHei UI', 10, 'bold')
FONT_TITLE = ('Microsoft YaHei UI', 17, 'bold')

app = tk.Tk()
app.title('声线工作台')
app.configure(bg=BG)
app.resizable(False, False)
app.option_add('*Font', FONT)
DPI_SCALE = max(1.0, app.winfo_fpixels('1i') / 96.0)


def px(v):
    return int(round(v * DPI_SCALE))


style = ttk.Style()
style.theme_use('clam')
style.configure('.', font=FONT, background=CARD, foreground=TEXT)
style.configure('Page.TFrame', background=CARD)
style.configure('Bg.TFrame', background=BG)
style.configure('Card.TLabel', background=CARD, foreground=TEXT)
style.configure('Muted.TLabel', background=CARD, foreground=MUTED, font=FONT_SM)
style.configure('Bg.TLabel', background=BG, foreground=TEXT)
style.configure('BgMuted.TLabel', background=BG, foreground=MUTED, font=FONT_SM)
style.configure('TRadiobutton', background=CARD, foreground=TEXT, font=FONT)
style.map('TRadiobutton', background=[('active', CARD)], foreground=[('disabled', MUTED)])

style.configure(
    'Primary.TButton',
    font=FONT_BOLD,
    background=ACCENT,
    foreground='#ffffff',
    borderwidth=0,
    focusthickness=0,
    padding=(22, 9),
)
style.map(
    'Primary.TButton',
    background=[('disabled', '#9aa7d4'), ('pressed', ACCENT_HOVER), ('active', ACCENT_HOVER)],
    foreground=[('disabled', '#eef2ff')],
)

style.configure(
    'Secondary.TButton',
    font=FONT,
    background=BTN_BG,
    foreground=TEXT,
    borderwidth=0,
    focusthickness=0,
    padding=(13, 8),
)
style.map(
    'Secondary.TButton',
    background=[('disabled', '#edf0f6'), ('pressed', BTN_HOVER), ('active', BTN_HOVER)],
    foreground=[('disabled', '#94a3b8')],
)

style.configure(
    'AccentSoft.TButton',
    font=FONT_BOLD,
    background=ACCENT_SOFT,
    foreground=ACCENT,
    borderwidth=0,
    focusthickness=0,
    padding=(13, 8),
)
style.map(
    'AccentSoft.TButton',
    background=[('disabled', '#edf0f6'), ('pressed', '#dce3ff'), ('active', '#dce3ff')],
    foreground=[('disabled', '#94a3b8')],
)

style.configure(
    'Ghost.TButton',
    font=FONT_SM,
    background=CARD,
    foreground=MUTED,
    borderwidth=0,
    focusthickness=0,
    padding=(8, 4),
)
style.map('Ghost.TButton', background=[('active', ACCENT_SOFT)], foreground=[('active', ACCENT)])

style.configure(
    'Modern.TEntry',
    fieldbackground=PANEL_BG,
    foreground=TEXT,
    bordercolor=BORDER,
    lightcolor=BORDER,
    darkcolor=BORDER,
    padding=(10, 7),
)
style.map('Modern.TEntry', bordercolor=[('focus', ACCENT)], lightcolor=[('focus', ACCENT)])

style.configure(
    'Modern.TCombobox',
    fieldbackground='#ffffff',
    background='#ffffff',
    foreground=TEXT,
    bordercolor=BORDER,
    lightcolor=BORDER,
    darkcolor=BORDER,
    arrowsize=13,
    padding=(8, 5),
)
style.map(
    'Modern.TCombobox',
    fieldbackground=[('readonly', '#ffffff'), ('disabled', '#f1f5f9')],
    bordercolor=[('focus', ACCENT)],
)

style.configure(
    'Modern.TSpinbox',
    fieldbackground='#ffffff',
    foreground=TEXT,
    bordercolor=BORDER,
    arrowsize=12,
    padding=(6, 4),
)
style.map('Modern.TSpinbox', bordercolor=[('focus', ACCENT)])

style.configure(
    'Thin.Horizontal.TProgressbar',
    troughcolor='#dfe7f6',
    background=ACCENT,
    bordercolor='#dfe7f6',
    lightcolor=ACCENT,
    darkcolor=ACCENT,
    thickness=6,
)

# Outer layout container
shell = tk.Frame(app, bg=BG, padx=24, pady=18)
shell.pack(fill='both', expand=True)

# Header
header = tk.Frame(shell, bg=BG)
header.pack(fill='x', pady=(0, 12))
title_row = tk.Frame(header, bg=BG)
title_row.pack(fill='x')
tk.Label(title_row, text='声线工作台', font=FONT_TITLE, bg=BG, fg=TEXT).pack(side='left')

saved = {key: roles.selected(key) for key in roles.FILES}
role_name = tk.StringVar()
role_type = tk.StringVar()

ENGINES = {
    'GPT-SoVITS v5': 'gsv5',
    'BertVITS2pp v1.1': 'bert',
    'GPT-SoVITS v2': 'tts',
}
VC_ENGINES = {
    'DDSP 6.1': 'vc',
    'DDSP 6.3': 'vc63',
}
engine_name = tk.StringVar(
    value=next((k for k, v in ENGINES.items() if v == roles.selected('engine')), 'GPT-SoVITS v5')
)
vc_engine_name = tk.StringVar(
    value=next((k for k, v in VC_ENGINES.items() if v == roles.selected('vc_engine')), 'DDSP 6.1')
)


def family():
    return ENGINES[engine_name.get()] if current_tab.get() == 0 else VC_ENGINES[vc_engine_name.get()]


def show_roles():
    key = family()
    choices = list(roles.catalog(key))
    role_combo.configure(values=choices)
    role_name.set(saved.get(key) if saved.get(key) in choices else next(iter(choices), ''))
    role_type.set('配音引擎  ·  ' + engine_name.get() if key not in ('vc', 'vc63') else '翻唱与实时变声共用  ·  ' + vc_engine_name.get())
    app.title('声线工作台 · ' + (role_name.get() or '请导入角色'))


def switch_vc_engine(event=None):
    show_roles()
    if event:
        try:
            roles.remember('vc_engine', VC_ENGINES[vc_engine_name.get()])
        except OSError as exc:
            messagebox.showwarning('无法保存引擎选择', str(exc))


def remember_role(event=None):
    key = family()
    saved[key] = role_name.get()
    app.title('声线工作台 · ' + role_name.get())
    if key == 'bert':
        update_speakers(None)
    try:
        roles.remember(key, role_name.get())
    except OSError as exc:
        messagebox.showwarning('本次已切换', f'无法保存选择，下次启动需要重新选择。\n{exc}')


def open_web_studio():
    try:
        with socket.create_connection(('127.0.0.1', 7865), timeout=0.3):
            os.startfile('http://127.0.0.1:7865/')
            set_status('已打开声线工作台网页端 (127.0.0.1:7865)。', 'ok')
            return
    except OSError:
        pass
    pyw = Path(sys.executable).with_name('pythonw.exe')
    py = pyw if pyw.is_file() else Path(sys.executable)
    try:
        subprocess.Popen(
            [str(py), '-X', 'utf8', str(ROOT / 'web_studio.py'), '--open-browser'],
            cwd=ROOT,
            env=dict(os.environ, PYTHONUTF8='1'),
        )
        set_status('正在启动网页工作台 (127.0.0.1:7865)，就绪后将自动打开浏览器…', 'run')
    except OSError as exc:
        messagebox.showerror('无法启动网页工作台', str(exc))


def import_role():
    if job or bert_busy or gsv5_busy:
        return
    key = family()
    tts = key == 'tts'
    bert = key == 'bert'
    gsv5 = key == 'gsv5'
    is_vc = key in ('vc', 'vc63')
    win = tk.Toplevel(app)
    win.title('导入翻唱与变声角色 · ' + vc_engine_name.get() if is_vc else '导入配音角色 · ' + engine_name.get())
    win.transient(app)
    win.resizable(False, False)
    win.configure(bg=CARD, padx=20, pady=18)
    win.grab_set()
    name = tk.StringVar()
    ref_lang = tk.StringVar(value='中文')
    prompt = tk.StringVar()
    if bert:
        fields = ('参考录音', '专用权重')
    elif gsv5:
        fields = ('SoVITS v5 权重', '参考录音', 'GPT 权重(可选)')
    elif tts:
        fields = ('GPT 权重', 'SoVITS 权重', '参考录音')
    else:
        fields = ('DDSP 权重', '模型配置')
    paths = [tk.StringVar() for _ in fields]

    def field(label, var, row):
        ttk.Label(win, text=label, style='Card.TLabel').grid(row=row, column=0, sticky='w', padx=(0, 12))
        entry = ttk.Entry(win, textvariable=var, width=38, style='Modern.TEntry')
        entry.grid(row=row, column=1, pady=4, sticky='ew')
        return entry

    def fill(i, path):
        p = Path(path)
        paths[i].set(str(p))
        if is_vc and i == 0 and (p.parent / 'config.yaml').is_file():
            paths[1].set(str(p.parent / 'config.yaml'))
        ref_idx = 1 if gsv5 else 2
        if (tts or gsv5) and i == ref_idx and not prompt.get() and '参考音频' in p.stem:
            prompt.set(p.stem.split('参考音频', 1)[1].strip())

    def pick_file(i):
        ext = Path(roles.FILES[key][i]).suffix
        fn = filedialog.askopenfilename(parent=win, title='选择' + fields[i], filetypes=[(fields[i], '*' + ext)])
        if fn:
            fill(i, fn)

    def scan():
        folder = filedialog.askdirectory(parent=win, title='选择已解压的角色文件夹')
        if not folder:
            return
        base = Path(folder)
        name.set(base.name.removeprefix('AI') or base.name)
        prompt.set('')
        for i, f in enumerate(roles.FILES[key]):
            paths[i].set('')
            pat = 'config.yaml' if f == 'config.yaml' else '*' + Path(f).suffix
            found = [p for level in ('', '*/', '*/*/') for p in base.glob(level + pat) if p.is_file()]
            if len(found) == 1:
                fill(i, found[0])
        if key in ('vc', 'vc63', 'bert') and paths[0].get():
            fill(0, paths[0].get())
        note.set('已填入匹配的文件。有多个候选或缺失的项目，请手动选择。')

    head = tk.Frame(win, bg=CARD)
    head.grid(row=0, columnspan=3, sticky='ew', pady=(0, 10))
    ttk.Label(head, text='翻唱与实时变声角色' if is_vc else '配音角色', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
    ttk.Button(head, text='从文件夹识别…', style='Secondary.TButton', command=scan).pack(side='right')
    field('角色名称', name, 1).focus_set()
    for i, label in enumerate(fields):
        ext = Path(roles.FILES[key][i]).suffix
        entry = field(label, paths[i], i + 2)
        paths[i].trace_add('write', lambda *_, e=entry: win.after_idle(lambda: e.xview_moveto(1)))
        ttk.Button(win, text='选择 ' + ext, command=lambda i=i: pick_file(i), style='Secondary.TButton').grid(
            row=i + 2, column=2, padx=(8, 0)
        )
    if tts or gsv5:
        ttk.Label(win, text='参考语言', style='Card.TLabel').grid(row=5, column=0, sticky='w')
        line = tk.Frame(win, bg=CARD)
        line.grid(row=5, column=1, sticky='w', pady=7)
        lang_choices = ('中文', '日文', '英文') if gsv5 else ('中文', '日文')
        for label in lang_choices:
            ttk.Radiobutton(line, text=label, variable=ref_lang, value=label).pack(side='left', padx=(0, 16))
        field('参考台词', prompt, 6).grid(columnspan=2)

    if gsv5:
        hint = '请选择 v5 (.pth) 权重和 3–10 秒干净 WAV，台词须与录音一致；微调 .ckpt 可留空（默认复用 s1v3.ckpt）。'
    elif tts:
        hint = '请选择同一角色的 v2 权重和 3–10 秒的干净 WAV，台词须与录音一致。'
    elif bert:
        hint = '可只选 3–10 秒的 WAV 使用内置模型，也可导入 BertVITS2pp 的 .pt 权重。无需参考台词。'
    elif key == 'vc63':
        hint = '请配对选择 DDSP 6.3 的 .pt 和 config.yaml（含 n_aux_layers、44.1 kHz、PC-NSF-HiFiGAN）。'
    else:
        hint = '请配对选择 DDSP 6.1 的 .pt 和 config.yaml，支持 ContentVec 768 L12、44.1 kHz、NSF-HiFiGAN。'

    ttk.Label(
        win,
        text=hint + '\n仅导入可信且有权使用的模型。文件将复制到工作台的 roles 目录。',
        wraplength=px(500),
        style='Muted.TLabel',
    ).grid(row=7, columnspan=3, sticky='w', pady=(10, 4))
    note = tk.StringVar(value='可以识别整个文件夹，也可以逐项选择。')
    tk.Label(win, textvariable=note, fg=ACCENT, font=FONT_SM, bg=CARD, anchor='w', justify='left', wraplength=px(490)).grid(
        row=8, columnspan=3, sticky='ew', pady=(4, 12)
    )
    foot = tk.Frame(win, bg=CARD)
    foot.grid(row=9, columnspan=3, sticky='ew')
    process = None

    def finish():
        nonlocal process
        if process.poll() is None:
            win.after(250, finish)
            return
        ok = process.returncode == 0
        process = None
        if not ok:
            err = (ROOT / 'logs/import.log').read_text(encoding='utf8', errors='replace')
            msg = err.rsplit('导入失败：', 1)[-1].strip()[:220] if '导入失败：' in err else '请检查模型文件。详情见 logs/import.log。'
            win.attributes('-disabled', False)
            win.grab_set()
            note.set('导入失败，修正后可重试。')
            messagebox.showerror('导入失败', msg, parent=win)
            return
        saved[key] = name.get().strip()
        win.destroy()
        show_roles()
        remember_role()
        set_status('已导入并选中「' + role_name.get() + '」', 'ok')

    def submit():
        nonlocal process
        if process:
            return
        title = name.get().strip()
        if not title or len(title) > 40 or title in roles.catalog(key):
            return messagebox.showinfo('检查角色名称', '请填写 1 到 40 字的角色名，同类模型不能重名。', parent=win)
        if bert and not any(p.get().strip() for p in paths):
            return messagebox.showinfo('资料不完整', '请至少选择一个 WAV 或 BertVITS2pp 权重文件。', parent=win)
        if gsv5 and (not paths[0].get().strip() or not paths[1].get().strip() or not prompt.get().strip()):
            return messagebox.showinfo('资料不完整', '请选择 SoVITS v5 权重、参考录音并填好参考台词。', parent=win)
        if (tts or is_vc) and (not all(p.get().strip() for p in paths) or (tts and not prompt.get().strip())):
            return messagebox.showinfo('资料不完整', '请选齐模型文件并填好参考台词。' if tts else '请选择权重和配套配置文件。', parent=win)
        data = dict(name=title)
        if tts or gsv5:
            data.update(language=ref_lang.get(), prompt=prompt.get().strip())
        req = dict(kind=key, data=data, paths=[p.get().strip() for p in paths])
        try:
            with (ROOT / 'logs/import.log').open('wb') as f:
                process = subprocess.Popen(
                    [sys.executable, '-X', 'utf8', 'roles.py'],
                    stdin=subprocess.PIPE,
                    stdout=f,
                    stderr=f,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    env=dict(os.environ, PYTHONUTF8='1', STUDIO_ROLES_LIB=str(roles.LIB)),
                )
            process.stdin.write(json.dumps(req, ensure_ascii=False).encode())
            process.stdin.close()
        except OSError as exc:
            process = None
            return messagebox.showerror('无法启动导入', str(exc), parent=win)
        note.set('正在复制并检查模型，请稍候…')
        win.attributes('-disabled', True)
        win.after(250, finish)

    ttk.Button(foot, text='导入并选中', style='Primary.TButton', command=submit).pack(side='right')
    ttk.Button(foot, text='取消', style='Secondary.TButton', command=win.destroy).pack(side='right', padx=8)
    win.update_idletasks()
    win.geometry(
        f'+{max(0, app.winfo_rootx() + (app.winfo_width() - win.winfo_width()) // 2)}'
        f'+{max(0, app.winfo_rooty() + (app.winfo_height() - win.winfo_height()) // 2)}'
    )
    return win


ttk.Label(title_row, text='角色', style='Bg.TLabel', font=FONT_BOLD).pack(side='left', padx=(18, 6))
role_combo = ttk.Combobox(title_row, textvariable=role_name, state='readonly', width=22, font=FONT, style='Modern.TCombobox')
role_combo.pack(side='left', fill='x', expand=True, ipady=2)
role_combo.bind('<<ComboboxSelected>>', remember_role)

web_studio_btn = ttk.Button(title_row, text='网页工作台', style='AccentSoft.TButton', command=open_web_studio)
web_studio_btn.pack(side='right', padx=(8, 0))
import_btn = ttk.Button(title_row, text='+ 导入角色…', style='Secondary.TButton', command=import_role)
import_btn.pack(side='right', padx=(10, 0))

sub_row = tk.Frame(header, bg=BG)
sub_row.pack(fill='x', pady=(5, 0))
tk.Label(sub_row, textvariable=role_type, font=FONT_SM, bg=ACCENT_SOFT, fg=ACCENT, padx=9, pady=2).pack(side='left')
tk.Label(sub_row, text='双端共享 roles 角色库与 output 输出目录', font=FONT_SM, bg=BG, fg=MUTED).pack(side='right')

# Segmented navigation bar
TAB_TITLES = ('角色配音', 'AI 翻唱与变声', '实时变声')
ACTION_LABELS = ('生成配音', '开始转换', '打开变声面板')
current_tab = tk.IntVar(value=0)

nav_bar = tk.Frame(shell, bg=SLOT, padx=4, pady=4)
nav_bar.pack(fill='x', pady=(0, 10))
nav_buttons = []

# Main white card
card_border = tk.Frame(shell, bg=BORDER, padx=1, pady=1)
card_border.pack(fill='both', expand=True)
card = tk.Frame(card_border, bg=CARD, padx=20, pady=16)
card.pack(fill='both', expand=True)

pages_host = tk.Frame(card, bg=CARD)
pages_host.pack(fill='both', expand=True)
pages_host.grid_rowconfigure(0, weight=1)
pages_host.grid_columnconfigure(0, weight=1)

pages = []
for _ in TAB_TITLES:
    p = tk.Frame(pages_host, bg=CARD)
    p.grid(row=0, column=0, sticky='nsew')
    pages.append(p)
page_tts, page_vc, page_live = pages

# --- Tab 0: 角色配音 ---
lang = tk.StringVar(value='中文')
tts_top = tk.Frame(page_tts, bg=CARD)
tts_top.pack(fill='x', pady=(0, 9))
ttk.Label(tts_top, text='配音引擎', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
engine_box = ttk.Combobox(
    tts_top, values=list(ENGINES), textvariable=engine_name, state='readonly', width=17, font=FONT, style='Modern.TCombobox'
)
engine_box.pack(side='left', padx=(8, 14), ipady=2)
ttk.Label(tts_top, text='语言', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
lang_box = ttk.Combobox(tts_top, textvariable=lang, state='readonly', width=11, font=FONT, style='Modern.TCombobox')
lang_box.pack(side='left', padx=(8, 0), ipady=2)

speaker_lbl = ttk.Label(tts_top, text='说话人', style='Card.TLabel', font=FONT_BOLD)
speaker_var = tk.StringVar(value='0')
speaker_box = ttk.Combobox(tts_top, textvariable=speaker_var, state='readonly', width=10, font=FONT, style='Modern.TCombobox')
speaker_map = {}


def update_speakers(speakers):
    speaker_map.clear()
    if family() == 'bert' and isinstance(speakers, dict) and len(speakers) > 1:
        labels = []
        for sid, sname in sorted(speakers.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            label = f'{sid}: {sname}' if sname and str(sname) != str(sid) else str(sid)
            speaker_map[label] = int(sid) if str(sid).isdigit() else sid
            labels.append(label)
        speaker_box.configure(values=labels)
        if speaker_var.get() not in speaker_map:
            speaker_var.set(labels[0])
        if not speaker_lbl.winfo_manager():
            speaker_lbl.pack(side='left', padx=(12, 0))
            speaker_box.pack(side='left', padx=(6, 0), ipady=2)
    else:
        speaker_var.set('0')
        speaker_lbl.pack_forget()
        speaker_box.pack_forget()


def clear_script():
    script.delete('1.0', 'end')
    update_script_meta()
    script.focus_set()


def open_bert_webui():
    try:
        with socket.create_connection(('127.0.0.1', 7860), timeout=0.3):
            os.startfile('http://127.0.0.1:7860/')
            set_status('已打开运行中的 BertVITS2pp 原生页 (7860)。', 'ok')
            return
    except OSError:
        pass
    bert_worker.stop()
    gsv5_worker.stop()
    update_vram_btn()
    pyw = roles.BERT / 'runtime/python/pythonw.exe'
    py = pyw if pyw.is_file() else (roles.BERT / 'runtime/python/python.exe')
    try:
        subprocess.Popen([str(py), '-X', 'utf8', str(roles.BERT / 'runtime/launch.py')], cwd=roles.BERT, env=build_bert_env())
        set_status('正在启动 BertVITS2pp 原生页，就绪后将自动打开浏览器…', 'run')
    except OSError as exc:
        messagebox.showerror('无法启动原生页', str(exc))


ttk.Button(tts_top, text='清空文本', style='Ghost.TButton', command=clear_script).pack(side='right')
webui_btn = ttk.Button(tts_top, text='Bert 原生页', style='Ghost.TButton', command=open_bert_webui)
webui_btn.pack(side='right', padx=(0, 4))

text_wrap = tk.Frame(page_tts, bg=BORDER, padx=1, pady=1)
text_wrap.pack(fill='x')
text_inner = tk.Frame(text_wrap, bg='#fcfdff')
text_inner.pack(fill='both', expand=True)
script = tk.Text(
    text_inner,
    height=5,
    width=56,
    wrap='char',
    bg='#fcfdff',
    fg=TEXT,
    insertbackground=ACCENT,
    selectbackground=ACCENT_SOFT,
    selectforeground=TEXT,
    font=FONT,
    padx=11,
    pady=9,
    relief='flat',
    undo=True,
)
script_scroll = ttk.Scrollbar(text_inner, orient='vertical', command=script.yview)
script.configure(yscrollcommand=script_scroll.set)
script.pack(side='left', fill='both', expand=True)
script_scroll.pack(side='right', fill='y')
script.insert('1.0', '早上好，今天也要好好照顾自己。')

script.bind('<FocusIn>', lambda _e: text_wrap.configure(bg=ACCENT))
script.bind('<FocusOut>', lambda _e: text_wrap.configure(bg=BORDER))
script.bind('<Control-Return>', lambda _e: (launch(), 'break')[1])

tts_meta = tk.Frame(page_tts, bg=CARD)
tts_meta.pack(fill='x', pady=(5, 0))
tts_hint = tk.Label(tts_meta, text='', font=FONT_SM, bg=CARD, fg=MUTED)
tts_hint.pack(side='left')
tts_count = tk.Label(tts_meta, text='0 / 2000', font=FONT_SM, bg=CARD, fg=MUTED)
tts_count.pack(side='right')


def _spin(parent, label, var, lo, hi, inc=0.05, fmt='%.2f', width=5):
    tk.Label(parent, text=label, font=FONT_SM, bg=PANEL_BG, fg=MUTED).pack(side='left', padx=(0, 4))
    kw = dict(from_=lo, to=hi, increment=inc, textvariable=var, width=width, style='Modern.TSpinbox')
    if fmt:
        kw['format'] = fmt
    sb = ttk.Spinbox(parent, **kw)
    sb.pack(side='left', padx=(0, 10))
    return sb


# --- GPT-SoVITS v5 synthesis controls ---
gsv5_cfg = roles.load_gsv5_params()
g5_speed = tk.StringVar(value=f"{float(gsv5_cfg['speed_factor']):.2f}")
g5_steps = tk.StringVar(value=str(int(gsv5_cfg['sample_steps'])))
g5_temp = tk.StringVar(value=f"{float(gsv5_cfg['temperature']):.2f}")
g5_topk = tk.StringVar(value=str(int(gsv5_cfg['top_k'])))
g5_autoplay = tk.BooleanVar(value=bool(gsv5_cfg.get('autoplay', True)))

gsv5_panel = tk.Frame(page_tts, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
g5_row = tk.Frame(gsv5_panel, bg=PANEL_BG)
g5_row.pack(fill='x')
_spin(g5_row, '语速', g5_speed, 0.50, 2.00, 0.05, '%.2f', 5)
_spin(g5_row, 'CFM 步数', g5_steps, 8, 64, 4, None, 4)
_spin(g5_row, '温度', g5_temp, 0.10, 1.50, 0.05, '%.2f', 5)
_spin(g5_row, 'Top-K', g5_topk, 1, 50, 1, None, 4)
tk.Checkbutton(
    g5_row, text='自动试听', variable=g5_autoplay, bg=PANEL_BG, activebackground=PANEL_BG, fg=TEXT, selectcolor='#ffffff', font=FONT_SM
).pack(side='left', padx=(4, 0))


def collect_gsv5_params(strict=False):
    def fnum(var, key, lo, hi):
        try:
            v = float(var.get().strip())
        except ValueError:
            if strict:
                raise ValueError(f'{key} 需为有效数字（{lo} ~ {hi}）。')
            return float(roles.GSV5_DEFAULTS[key])
        if not lo <= v <= hi:
            if strict:
                raise ValueError(f'{key} 超出范围（{lo} ~ {hi}）。')
            return max(lo, min(hi, v))
        return round(v, 3)

    def inum(var, key, lo, hi):
        try:
            v = int(float(var.get().strip()))
        except ValueError:
            if strict:
                raise ValueError(f'{key} 需为整数（{lo} ~ {hi}）。')
            return int(roles.GSV5_DEFAULTS[key])
        if not lo <= v <= hi:
            if strict:
                raise ValueError(f'{key} 超出范围（{lo} ~ {hi}）。')
            return max(lo, min(hi, v))
        return v

    return {
        'speed_factor': fnum(g5_speed, 'speed_factor', 0.5, 2.0),
        'sample_steps': inum(g5_steps, 'sample_steps', 8, 64),
        'temperature': fnum(g5_temp, 'temperature', 0.1, 1.5),
        'top_k': inum(g5_topk, 'top_k', 1, 50),
        'autoplay': bool(g5_autoplay.get()),
    }


def persist_gsv5_params(*_args):
    try:
        roles.save_gsv5_params(collect_gsv5_params(strict=False))
    except OSError:
        pass


def reset_gsv5_params():
    d = roles.GSV5_DEFAULTS
    g5_speed.set(f"{d['speed_factor']:.2f}")
    g5_steps.set(str(int(d['sample_steps'])))
    g5_temp.set(f"{d['temperature']:.2f}")
    g5_topk.set(str(int(d['top_k'])))
    g5_autoplay.set(bool(d['autoplay']))
    persist_gsv5_params()


ttk.Button(g5_row, text='重置', style='Ghost.TButton', command=reset_gsv5_params).pack(side='right')
for _gv in (g5_speed, g5_steps, g5_temp, g5_topk, g5_autoplay):
    _gv.trace_add('write', persist_gsv5_params)

# --- BertVITS2pp synthesis controls ---
bert_cfg = roles.load_bert_params()
bp_length = tk.StringVar(value=f"{float(bert_cfg['length_scale']):.2f}")
bp_noise = tk.StringVar(value=f"{float(bert_cfg['noise_scale']):.2f}")
bp_noise_w = tk.StringVar(value=f"{float(bert_cfg['noise_scale_w']):.2f}")
bp_sdp = tk.StringVar(value=f"{float(bert_cfg['sdp_ratio']):.2f}")
bp_sent_pause = tk.StringVar(value=f"{float(bert_cfg['sentence_pause']):.2f}")
bp_clause_pause = tk.StringVar(value=f"{float(bert_cfg['clause_pause']):.2f}")
bp_seed = tk.StringVar(value=str(bert_cfg.get('seed', '') or ''))
bp_seed_lock = tk.BooleanVar(value=bool(bert_cfg.get('seed_locked', False)))
bp_quality = tk.BooleanVar(value=bool(bert_cfg['quality_b']))
bp_autoplay = tk.BooleanVar(value=bool(bert_cfg.get('autoplay', True)))
EXCLUDE_CHOICES = (('中文', 'chinese'), ('日文', 'japanese'), ('英文', 'english'), ('韩文', 'korean'))
saved_excludes = set(bert_cfg.get('exclude_languages') or [])
bp_excludes = {code: tk.BooleanVar(value=(code in saved_excludes)) for _, code in EXCLUDE_CHOICES}

bert_panel = tk.Frame(page_tts, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)

bp_row1 = tk.Frame(bert_panel, bg=PANEL_BG)
bp_row1.pack(fill='x')
_spin(bp_row1, '语速', bp_length, 0.50, 2.00)
noise_box = _spin(bp_row1, '情感', bp_noise, 0.00, 1.50)
noise_w_box = _spin(bp_row1, '时长', bp_noise_w, 0.00, 1.50)
sdp_box = _spin(bp_row1, 'SDP', bp_sdp, 0.00, 1.00)

quality_fields = (
    (noise_box, bp_noise, 'noise_scale', 0.39),
    (noise_w_box, bp_noise_w, 'noise_scale_w', 0.48),
    (sdp_box, bp_sdp, 'sdp_ratio', 0.35),
)


def show_quality(*_):
    enabled = bp_quality.get()
    for box, var, _, value in quality_fields:
        box.configure(textvariable='' if enabled else var, state='normal')
        if enabled:
            box.set(f'{value:.2f}')
            box.configure(state='disabled')


bp_quality.trace_add('write', show_quality)
show_quality()
tk.Checkbutton(
    bp_row1, text='B 版音质优化', variable=bp_quality, bg=PANEL_BG, activebackground=PANEL_BG, fg=TEXT, selectcolor='#ffffff', font=FONT_SM
).pack(side='left')


def reset_bert_params():
    d = roles.BERT_DEFAULTS
    bp_length.set(f"{d['length_scale']:.2f}")
    bp_noise.set(f"{d['noise_scale']:.2f}")
    bp_noise_w.set(f"{d['noise_scale_w']:.2f}")
    bp_sdp.set(f"{d['sdp_ratio']:.2f}")
    bp_sent_pause.set(f"{d['sentence_pause']:.2f}")
    bp_clause_pause.set(f"{d['clause_pause']:.2f}")
    bp_seed.set('')
    bp_seed_lock.set(False)
    bp_quality.set(False)
    for v in bp_excludes.values():
        v.set(False)
    persist_bert_params()


ttk.Button(bp_row1, text='重置', style='Ghost.TButton', command=reset_bert_params).pack(side='right')

bp_row2 = tk.Frame(bert_panel, bg=PANEL_BG)
bp_row2.pack(fill='x', pady=(6, 0))
_spin(bp_row2, '句停顿', bp_sent_pause, 0.00, 2.00)
_spin(bp_row2, '逗停顿', bp_clause_pause, 0.00, 1.00)
tk.Label(bp_row2, text='种子', font=FONT_SM, bg=PANEL_BG, fg=MUTED).pack(side='left', padx=(0, 4))
seed_entry = ttk.Entry(bp_row2, textvariable=bp_seed, width=10, style='Modern.TEntry')
seed_entry.pack(side='left', padx=(0, 4))
tk.Checkbutton(
    bp_row2, text='锁定', variable=bp_seed_lock, bg=PANEL_BG, activebackground=PANEL_BG, fg=TEXT, selectcolor='#ffffff', font=FONT_SM
).pack(side='left', padx=(0, 6))
tk.Checkbutton(
    bp_row2, text='自动试听', variable=bp_autoplay, bg=PANEL_BG, activebackground=PANEL_BG, fg=TEXT, selectcolor='#ffffff', font=FONT_SM
).pack(side='right')

exclude_row = tk.Frame(bert_panel, bg=PANEL_BG)
tk.Label(exclude_row, text='自动混读排除语种', font=FONT_SM, bg=PANEL_BG, fg=MUTED).pack(side='left', padx=(0, 8))
for lbl, code in EXCLUDE_CHOICES:
    tk.Checkbutton(
        exclude_row, text=lbl, variable=bp_excludes[code], bg=PANEL_BG, activebackground=PANEL_BG, fg=TEXT, selectcolor='#ffffff', font=FONT_SM
    ).pack(side='left', padx=(0, 8))


def collect_bert_params(strict=False):
    def num(var, name, lo, hi):
        if strict and bp_quality.get():
            for _, _, key, value in quality_fields:
                if key == name:
                    return value
        try:
            v = float(var.get().strip())
        except ValueError:
            if strict:
                raise ValueError(f'{name}需为有效数字（{lo} ~ {hi}）。')
            return float(roles.BERT_DEFAULTS[name])
        if not lo <= v <= hi:
            if strict:
                raise ValueError(f'{name}超出范围（{lo} ~ {hi}）。')
            return max(lo, min(hi, v))
        return round(v, 3)

    seed_txt = bp_seed.get().strip()
    seed_val = None
    if bp_seed_lock.get() and seed_txt:
        try:
            seed_val = int(seed_txt)
        except ValueError:
            if strict:
                raise ValueError('随机种子须为整数。')
    return {
        'length_scale': num(bp_length, 'length_scale', 0.5, 2.0),
        'noise_scale': num(bp_noise, 'noise_scale', 0.0, 1.5),
        'noise_scale_w': num(bp_noise_w, 'noise_scale_w', 0.0, 1.5),
        'sdp_ratio': num(bp_sdp, 'sdp_ratio', 0.0, 1.0),
        'sentence_pause': num(bp_sent_pause, 'sentence_pause', 0.0, 2.0),
        'clause_pause': num(bp_clause_pause, 'clause_pause', 0.0, 1.0),
        'seed': seed_val,
        'seed_text': seed_txt,
        'seed_locked': bool(bp_seed_lock.get()),
        'quality_b': bp_quality.get(),
        'autoplay': bool(bp_autoplay.get()),
        'exclude_languages': [code for _, code in EXCLUDE_CHOICES if bp_excludes[code].get()],
        'speaker_id': speaker_map.get(speaker_var.get(), 0),
    }


def persist_bert_params(*_args):
    try:
        p = collect_bert_params(strict=False)
        roles.save_bert_params({**p, 'seed': p['seed_text']})
    except OSError:
        pass


for _v in (bp_length, bp_noise, bp_noise_w, bp_sdp, bp_sent_pause, bp_clause_pause, bp_seed_lock, bp_autoplay, bp_quality, *bp_excludes.values()):
    _v.trace_add('write', persist_bert_params)


def refresh_engine_panels():
    fam = family()
    if fam == 'bert':
        gsv5_panel.pack_forget()
        if not webui_btn.winfo_manager():
            webui_btn.pack(side='right', padx=(0, 4))
        if not bert_panel.winfo_manager():
            bert_panel.pack(fill='x', pady=(8, 0))
        if lang.get() == '自动混读':
            if not exclude_row.winfo_manager():
                exclude_row.pack(fill='x', pady=(6, 0))
        else:
            exclude_row.pack_forget()
    elif fam == 'gsv5':
        webui_btn.pack_forget()
        bert_panel.pack_forget()
        update_speakers(None)
        if not gsv5_panel.winfo_manager():
            gsv5_panel.pack(fill='x', pady=(8, 0))
    else:
        webui_btn.pack_forget()
        bert_panel.pack_forget()
        gsv5_panel.pack_forget()
        update_speakers(None)
    app.geometry('')


def switch_engine(event=None):
    fam = family()
    if fam == 'gsv5':
        languages = list(roles.GSV5_LANGS)
    elif fam == 'bert':
        languages = list(roles.LANGS)
    else:
        languages = ['中文', '日文']
    lang_box.configure(values=languages)
    if lang.get() not in languages:
        lang.set('中文')
    show_roles()
    refresh_engine_panels()
    update_script_meta()
    if fam != 'bert' and 'bert_worker' in globals():
        bert_worker.stop()
    if fam != 'gsv5' and 'gsv5_worker' in globals():
        gsv5_worker.stop()
    update_vram_btn()
    if event:
        try:
            roles.remember('engine', fam)
        except OSError as exc:
            messagebox.showwarning('无法保存引擎选择', str(exc))


engine_box.bind('<<ComboboxSelected>>', switch_engine)


def update_script_meta(*_args):
    content = script.get('1.0', 'end-1c').strip()
    n = len(content)
    fam = family()
    limit = 20000 if fam == 'bert' else (2000 if fam == 'gsv5' else 600)
    has_ascii = (fam == 'tts') and lang.get() == '中文' and bool(re.search(r'[A-Za-z]', content))
    tts_count.configure(text=f'{n} / {limit}', fg=ERR_COLOR if n > limit else MUTED)
    if n > limit:
        tts_hint.configure(text=f'字数已超过 {limit} 字上限，请精简后再生成。', fg=ERR_COLOR)
    elif has_ascii:
        tts_hint.configure(text='v2 中文模式检测到英文字母，请改为中文读音或切到 GPT-SoVITS v5。', fg=ERR_COLOR)
    elif fam == 'gsv5':
        tts_hint.configure(text='GPT-SoVITS v5 (48kHz 常驻显存) · 支持中英日跨语种自然混读，Ctrl+Enter 快捷生成。', fg=MUTED)
    elif fam == 'bert':
        tts_hint.configure(text='支持自动分句与常驻秒出，按 Ctrl+Enter 快捷生成。', fg=MUTED)
    else:
        tts_hint.configure(text='每次最多 600 字，中文模式请把英文写成中文读音。', fg=MUTED)


script.bind('<KeyRelease>', update_script_meta)
lang.trace_add('write', lambda *_: (refresh_engine_panels(), update_script_meta()))
update_script_meta()

# --- Tab 1: AI 翻唱与变声 ---
file_var = tk.StringVar()


def choose_audio():
    path = filedialog.askopenfilename(
        filetypes=[('本地音频', '*.wav *.flac *.mp3 *.ogg *.m4a *.aac'), ('全部文件', '*.*')]
    )
    if path:
        file_var.set(path)


vc_top = tk.Frame(page_vc, bg=CARD)
vc_top.pack(fill='x', pady=(0, 8))
ttk.Label(vc_top, text='翻唱引擎', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
vc_engine_box = ttk.Combobox(
    vc_top, values=list(VC_ENGINES), textvariable=vc_engine_name, state='readonly', width=13, font=FONT, style='Modern.TCombobox'
)
vc_engine_box.pack(side='left', padx=(8, 10), ipady=2)
vc_engine_box.bind('<<ComboboxSelected>>', switch_vc_engine)
tk.Label(vc_top, text='6.1 与 6.3 权重互不兼容，按角色版本选择', font=FONT_SM, bg=CARD, fg=MUTED).pack(side='left')

ttk.Label(page_vc, text='源音频文件', style='Card.TLabel', font=FONT_BOLD).pack(anchor='w', pady=(0, 6))
file_row = tk.Frame(page_vc, bg=CARD)
file_row.pack(fill='x')
ttk.Entry(file_row, textvariable=file_var, style='Modern.TEntry').pack(side='left', fill='x', expand=True, padx=(0, 8))
ttk.Button(file_row, text='选择音频…', style='Secondary.TButton', command=choose_audio).pack(side='right')

file_note = tk.Label(
    page_vc,
    text='支持 WAV / FLAC / MP3 / OGG / M4A / AAC，仅选择有权使用的录音（1 秒至 10 分钟）。',
    font=FONT_SM,
    bg=CARD,
    fg=MUTED,
)
file_note.pack(anchor='w', pady=(5, 12))

kind = tk.StringVar(value='song')
mode_box = tk.Frame(page_vc, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=9)
mode_box.pack(fill='x', pady=(0, 12))
tk.Radiobutton(
    mode_box,
    text='完整歌曲  ·  分离人声、转换音色后混回原伴奏',
    variable=kind,
    value='song',
    bg=PANEL_BG,
    activebackground=PANEL_BG,
    fg=TEXT,
    selectcolor='#ffffff',
    font=FONT,
).pack(anchor='w', pady=(0, 4))
tk.Radiobutton(
    mode_box,
    text='纯人声  ·  直接转换干声录音或清唱',
    variable=kind,
    value='voice',
    bg=PANEL_BG,
    activebackground=PANEL_BG,
    fg=TEXT,
    selectcolor='#ffffff',
    font=FONT,
).pack(anchor='w')

pitch_row = tk.Frame(page_vc, bg=CARD)
pitch_row.pack(fill='x')
ttk.Label(pitch_row, text='人声移调（半音）', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
pitch = tk.StringVar(value='0')
ttk.Spinbox(
    pitch_row,
    from_=-24,
    to=24,
    textvariable=pitch,
    width=6,
    state='readonly',
    style='Modern.TSpinbox',
).pack(side='left', padx=(10, 6))
ttk.Button(pitch_row, text='归零', style='Ghost.TButton', command=lambda: pitch.set('0')).pack(side='left')
tk.Label(pitch_row, text='0 为原调，±12 为升降八度', font=FONT_SM, bg=CARD, fg=MUTED).pack(side='right')

# --- Tab 2: 实时变声 ---
live_top = tk.Frame(page_live, bg=CARD)
live_top.pack(fill='x', pady=(0, 8))
ttk.Label(live_top, text='实时引擎', style='Card.TLabel', font=FONT_BOLD).pack(side='left')
live_engine_box = ttk.Combobox(
    live_top, values=list(VC_ENGINES), textvariable=vc_engine_name, state='readonly', width=13, font=FONT, style='Modern.TCombobox'
)
live_engine_box.pack(side='left', padx=(8, 10), ipady=2)
live_engine_box.bind('<<ComboboxSelected>>', switch_vc_engine)
tk.Label(live_top, text='支持 DDSP 6.1 与 6.3 双版本并存', font=FONT_SM, bg=CARD, fg=MUTED).pack(side='left')

steps = (
    '先戴上耳机，避免扬声器声音回授到麦克风。',
    '打开变声面板，选择同一音频接口下的物理麦克风和耳机。',
    '保留 FCPE 和模型预设的时间起点，点击「开始音频转换」。',
    '用完先点击「停止音频转换」，再关闭面板即可返回。',
)
for idx, text in enumerate(steps, 1):
    row = tk.Frame(page_live, bg=CARD)
    row.pack(fill='x', pady=5)
    tk.Label(
        row,
        text=str(idx),
        font=('Microsoft YaHei UI', 9, 'bold'),
        bg=ACCENT_SOFT,
        fg=ACCENT,
        width=2,
        pady=1,
    ).pack(side='left', anchor='n', padx=(0, 10))
    tk.Label(row, text=text, font=FONT, bg=CARD, fg=TEXT, justify='left', wraplength=px(450)).pack(side='left', anchor='w')

tip_box = tk.Frame(page_live, bg=ACCENT_SOFT, padx=12, pady=9)
tip_box.pack(fill='x', pady=(10, 0))
tk.Label(
    tip_box,
    text='提示：要让 QQ 或游戏收到变声，请将面板输出改为虚拟声卡输入端（CABLE Input）。',
    font=FONT_SM,
    bg=ACCENT_SOFT,
    fg=ACCENT,
    justify='left',
    wraplength=px(470),
).pack(anchor='w')

# Status & progress panel
status_frame = tk.Frame(shell, bg=BG)
status_frame.pack(fill='x', pady=(12, 10))

status_line = tk.Frame(status_frame, bg=BG)
status_line.pack(fill='x')
status_dot = tk.Label(status_line, text='●', font=('Microsoft YaHei UI', 9), bg=BG, fg=OK_COLOR)
status_dot.pack(side='left', padx=(0, 6))
status_var = tk.StringVar(value='准备就绪  ·  生成的 WAV 文件将自动保存至 output 目录')
status_label = tk.Label(
    status_line,
    textvariable=status_var,
    font=FONT_SM,
    bg=BG,
    fg=TEXT,
    anchor='w',
    justify='left',
    wraplength=px(520),
)
status_label.pack(side='left', fill='x', expand=True)

progress = ttk.Progressbar(status_frame, style='Thin.Horizontal.TProgressbar', mode='determinate', maximum=100, value=0)
progress.pack(fill='x', pady=(7, 0))


def set_status(msg, tone='idle'):
    colors = {'idle': OK_COLOR, 'run': RUN_COLOR, 'ok': OK_COLOR, 'err': ERR_COLOR}
    status_dot.configure(fg=colors.get(tone, MUTED))
    status_label.configure(fg=ERR_COLOR if tone == 'err' else TEXT)
    status_var.set(msg)


def set_progress(mode=None, value=0):
    if mode is None:
        progress.stop()
        progress.configure(mode='determinate', value=0)
        return
    if mode == 'indeterminate':
        if str(progress.cget('mode')) != 'indeterminate':
            progress.configure(mode='indeterminate')
            progress.start(14)
    else:
        progress.stop()
        progress.configure(mode='determinate', value=max(0, min(100, value)))


# Recent Outputs Bar
recent_bar = tk.Frame(shell, bg=BG)
recent_bar.pack(fill='x', pady=(0, 10))
tk.Label(recent_bar, text='最近生成', font=FONT_SM, bg=BG, fg=MUTED).pack(side='left', padx=(0, 8))
recent_var = tk.StringVar()
recent_combo = ttk.Combobox(recent_bar, textvariable=recent_var, state='readonly', width=34, font=FONT_SM, style='Modern.TCombobox')
recent_combo.pack(side='left', fill='x', expand=True)

# Action bar
actions = tk.Frame(shell, bg=BG)
actions.pack(fill='x')


class _ResidentWorker:
    """Async stdin/stdout JSONL resident subprocess manager for Tkinter event loop."""
    def __init__(self, cmd_fn, cwd_fn, env_fn, label):
        self.cmd_fn = cmd_fn
        self.cwd_fn = cwd_fn
        self.env_fn = env_fn
        self.label = label
        self.proc = None
        self.log = None
        self.inbox = queue.Queue()
        self.post_hook = None

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _reader(self, proc):
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get('event') == 'ready':
                    continue
                if msg.get('ok') and self.post_hook is not None:
                    try:
                        self.post_hook()
                    except Exception as exc:
                        msg = {'ok': False, 'error': f'后处理失败，原音已保留。{exc}'}
                self.inbox.put(msg)
        finally:
            if self.proc is proc:
                self.inbox.put({'ok': False, 'event': 'eof', 'error': f'{self.label} 常驻进程已退出，请点击「日志」查看详情。'})

    def start(self):
        if self.alive():
            return False
        self.stop()
        while not self.inbox.empty():
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                break
        self.log = LOG.open('wb')
        self.proc = subprocess.Popen(
            self.cmd_fn(),
            cwd=self.cwd_fn(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            encoding='utf8',
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env=self.env_fn(),
        )
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        register_resident_pid(self.proc.pid, self.label)
        return True

    def send(self, payload, post_hook=None):
        cold = self.start()
        self.post_hook = post_hook
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        return cold

    def stop(self):
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except OSError:
                        pass
        if self.log is not None:
            try:
                self.log.close()
            except OSError:
                pass
            self.log = None


bert_worker = _ResidentWorker(
    lambda: [str(roles.BERT / 'runtime/python/python.exe'), '-X', 'utf8', '-u', str(ROOT / 'bert_voice.py'), '--serve'],
    lambda: roles.BERT,
    build_bert_env,
    'BertVITS2pp',
)
gsv5_worker = _ResidentWorker(
    lambda: [sys.executable, '-X', 'utf8', '-u', str(ROOT / 'gsv5_voice.py'), '--serve'],
    lambda: roles.GSV5_ROOT,
    build_gsv5_env,
    'GPT-SoVITS v5',
)

job = None
bert_busy = False
gsv5_busy = False
active_gpu_lock = None
dest = None
last_file = None


def _release_gpu_lock():
    global active_gpu_lock
    if active_gpu_lock is not None:
        active_gpu_lock.release()
        active_gpu_lock = None


def update_vram_btn():
    if 'vram_btn' in globals():
        has_res = bert_worker.alive() or gsv5_worker.alive()
        busy = bool(job or bert_busy or gsv5_busy)
        vram_btn.configure(state='normal' if (has_res and not busy) else 'disabled')


def release_vram():
    if job or bert_busy or gsv5_busy:
        return
    try:
        with GpuLock():
            bert_worker.stop()
            gsv5_worker.stop()
            evict_other_residents(keep_pids=set())
    except BusyError as exc:
        messagebox.showinfo('GPU 任务忙碌', str(exc))
        return
    update_vram_btn()
    set_status('已释放常驻模型显存。', 'idle')


def refresh_recent_outputs(select_name=None):
    global last_file
    wavs = sorted(OUT.glob('*.wav'), key=lambda p: p.stat().st_mtime, reverse=True)[:30] if OUT.is_dir() else []
    names = [p.name for p in wavs]
    recent_combo.configure(values=names)
    chosen = select_name if select_name in names else (recent_var.get() if recent_var.get() in names else (names[0] if names else ''))
    recent_var.set(chosen)
    if chosen and (OUT / chosen).is_file():
        last_file = OUT / chosen
        if 'play_btn' in globals():
            play_btn.configure(state='normal')
    elif 'play_btn' in globals():
        play_btn.configure(state='disabled')


def _on_recent_selected(_event=None):
    global last_file
    chosen = recent_var.get()
    if chosen and (OUT / chosen).is_file():
        last_file = OUT / chosen
        play_btn.configure(state='normal')


recent_combo.bind('<<ComboboxSelected>>', _on_recent_selected)
ttk.Button(recent_bar, text='刷新列表', style='Ghost.TButton', command=refresh_recent_outputs).pack(side='right', padx=(6, 0))


def play_last():
    if last_file and last_file.is_file():
        winsound.PlaySound(str(last_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        stop_btn.configure(state='normal')


def stop_audio():
    winsound.PlaySound(None, 0)
    stop_btn.configure(state='disabled')


def open_log():
    if LOG.is_file():
        os.startfile(LOG)
    else:
        messagebox.showinfo('暂无日志', '目前还没有生成运行日志。')


def _set_busy(busy):
    state = 'disabled' if busy else 'normal'
    combo_state = 'disabled' if busy else 'readonly'
    go_btn.configure(state=state)
    role_combo.configure(state=combo_state)
    engine_box.configure(state=combo_state)
    vc_engine_box.configure(state=combo_state)
    live_engine_box.configure(state=combo_state)
    import_btn.configure(state=state)
    webui_btn.configure(state=state)
    update_vram_btn()


def poll_gsv5():
    global gsv5_busy
    if not gsv5_busy:
        return
    try:
        res = gsv5_worker.inbox.get_nowait()
    except queue.Empty:
        app.after(150, poll_gsv5)
        return
    gsv5_busy = False
    _release_gpu_lock()
    set_progress(None)
    if res.get('event') == 'eof':
        gsv5_worker.stop()
    _set_busy(False)
    if not res.get('ok'):
        err = res.get('error') or '生成失败，请点击「日志」查看详情。'
        set_status('生成失败：' + err[:80], 'err')
        if messagebox.askyesno('处理失败', f'{err}\n\n是否打开运行日志查看详情？'):
            open_log()
        return
    refresh_recent_outputs(select_name=dest.name)
    dur = res.get('duration')
    sr = res.get('sample_rate')
    info = f'  ({dur}s · {round(sr / 1000, 1)}kHz)' if (dur and sr) else ''
    set_status(f'已生成  {dest.name}{info}', 'ok')
    if g5_autoplay.get():
        play_last()


def poll_bert():
    global bert_busy
    if not bert_busy:
        return
    try:
        res = bert_worker.inbox.get_nowait()
    except queue.Empty:
        app.after(150, poll_bert)
        return
    bert_busy = False
    _release_gpu_lock()
    set_progress(None)
    if res.get('event') == 'eof':
        bert_worker.stop()
    _set_busy(False)
    if not res.get('ok'):
        err = res.get('error') or '生成失败，请点击「日志」查看详情。'
        set_status('生成失败：' + err[:80], 'err')
        if messagebox.askyesno('处理失败', f'{err}\n\n是否打开运行日志查看详情？'):
            open_log()
        return
    if res.get('seed') is not None:
        bp_seed.set(str(res['seed']))
        persist_bert_params()
    if res.get('speakers'):
        update_speakers(res['speakers'])
    refresh_recent_outputs(select_name=dest.name)
    dur = res.get('duration')
    dev = res.get('device', '')
    info = f'  ({dur}s · seed {res.get("seed")} · {dev})' if dur else ''
    set_status(f'已生成  {dest.name}{info}', 'ok')
    if bp_autoplay.get():
        play_last()


def poll():
    global job
    if job is None:
        return
    if job.poll() is None:
        if dest:
            try:
                tail = LOG.read_bytes()[-1000:].decode('utf8', 'ignore')
            except OSError:
                tail = ''
            if '正在转换音色' in tail:
                set_status('正在转换音色，请稍候…', 'run')
                set_progress('indeterminate')
            elif '分离伴奏' in tail:
                seg = tail.rsplit('分离伴奏', 1)[1].splitlines()[0].strip()
                m = re.search(r'(\d+)\s*%', seg)
                if m:
                    pct = int(m.group(1))
                    set_status(f'正在分离伴奏  {pct}%', 'run')
                    set_progress('determinate', pct)
                else:
                    set_status(f'正在分离伴奏  {seg}', 'run')
        app.after(600, poll)
        return

    ok = job.returncode == 0
    job = None
    _release_gpu_lock()
    set_progress(None)
    _set_busy(False)
    if not ok:
        set_status('处理失败，请点击「日志」查看具体原因。', 'err')
        if messagebox.askyesno('处理失败', '任务执行失败，是否打开运行日志查看具体原因？'):
            open_log()
    elif dest:
        refresh_recent_outputs(select_name=dest.name)
        set_status(f'已生成  {dest.name}', 'ok')
    else:
        set_status('变声面板已关闭，准备就绪。', 'idle')


def launch():
    global job, bert_busy, gsv5_busy, active_gpu_lock, dest
    if job or bert_busy or gsv5_busy:
        return
    idx = current_tab.get()
    fam = family()
    selected_role = roles.catalog(fam).get(role_name.get())
    if not selected_role or any(isinstance(p, Path) and not p.is_file() for p in selected_role.values()):
        messagebox.showinfo('模型文件不完整', '请重新选择角色，或点击「+ 导入角色…」添加模型。')
        show_roles()
        return
    mode = ('tts', kind.get(), 'live')[idx]
    text = script.get('1.0', 'end').strip()
    is_bert = idx == 0 and fam == 'bert'
    is_gsv5 = idx == 0 and fam == 'gsv5'
    if idx == 0:
        limit = 20000 if is_bert else (2000 if is_gsv5 else 600)
        if not text or len(text) > limit or ((fam == 'tts') and lang.get() == '中文' and re.search(r'[A-Za-z]', text)):
            messagebox.showinfo(
                '检查文本',
                f'请输入 1 到 {limit} 字台词' + ('。' if (is_bert or is_gsv5) else '，v2 中文模式请将英文换成中文读音。'),
            )
            return
    if idx == 1 and not Path(file_var.get()).is_file():
        choose_audio()
        return

    try:
        active_gpu_lock = GpuLock().acquire()
    except BusyError as exc:
        messagebox.showinfo('GPU 任务忙碌', str(exc))
        return

    stamp = datetime.now().strftime('_%Y%m%d_%H%M%S.wav')
    dest = OUT / (dict(tts='配音', voice='变声', song='翻唱')[mode] + stamp) if idx != 2 else None

    if is_gsv5:
        try:
            params = collect_gsv5_params(strict=True)
        except ValueError as exc:
            _release_gpu_lock()
            messagebox.showinfo('检查合成参数', str(exc))
            return
        bert_worker.stop()
        keep = {gsv5_worker.proc.pid} if (gsv5_worker.alive() and gsv5_worker.proc is not None) else set()
        evict_other_residents(keep_pids=keep)
        stop_audio()
        payload = {
            'cmd': 'synth',
            'target': str(dest),
            'text': text,
            'text_lang': roles.GSV5_LANGS[lang.get()],
            'gpt': str(selected_role['gpt']),
            'sovits': str(selected_role['sovits']),
            'reference': str(selected_role['reference']),
            'prompt': selected_role['prompt'],
            'prompt_lang': roles.GSV5_REF_LANGS[selected_role['language']],
            'speed_factor': params['speed_factor'],
            'sample_steps': params['sample_steps'],
            'temperature': params['temperature'],
            'top_k': params['top_k'],
        }
        try:
            cold = gsv5_worker.send(payload)
        except OSError as exc:
            gsv5_worker.stop()
            _release_gpu_lock()
            messagebox.showerror('无法启动 GSV v5 推理进程', str(exc))
            return
        gsv5_busy = True
        _set_busy(True)
        set_status('正在首次加载 GPT-SoVITS v5 常驻模型（约 20 秒），后续将秒出…' if cold else '正在合成配音…', 'run')
        set_progress('indeterminate')
        app.after(150, poll_gsv5)
        return

    if is_bert:
        try:
            params = collect_bert_params(strict=True)
        except ValueError as exc:
            _release_gpu_lock()
            messagebox.showinfo('检查合成参数', str(exc))
            return
        gsv5_worker.stop()
        keep = {bert_worker.proc.pid} if (bert_worker.alive() and bert_worker.proc is not None) else set()
        evict_other_residents(keep_pids=keep)
        stop_audio()
        payload = {
            'cmd': 'synth',
            'target': str(dest),
            'text': text,
            'language': roles.LANGS[lang.get()],
            'checkpoint': str(selected_role['checkpoint']),
            'reference': str(selected_role.get('reference', '')),
            'speaker_id': params['speaker_id'],
            'exclude_languages': params['exclude_languages'] if lang.get() == '自动混读' else [],
            'length_scale': params['length_scale'],
            'noise_scale': params['noise_scale'],
            'noise_scale_w': params['noise_scale_w'],
            'sdp_ratio': params['sdp_ratio'],
            'sentence_pause': params['sentence_pause'],
            'clause_pause': params['clause_pause'],
            'seed': params['seed'],
        }
        target_snapshot = dest

        def _quality_hook():
            from quality_b import enhance
            enhance(target_snapshot)

        try:
            cold = bert_worker.send(payload, _quality_hook if params['quality_b'] else None)
        except OSError as exc:
            bert_worker.stop()
            _release_gpu_lock()
            messagebox.showerror('无法启动推理进程', str(exc))
            return
        bert_busy = True
        _set_busy(True)
        set_status('正在首次加载 BertVITS2pp 常驻模型，后续生成将秒出…' if cold else '正在合成配音…', 'run')
        set_progress('indeterminate')
        app.after(150, poll_bert)
        return

    # Release resident VRAM before launching GPT-SoVITS v2 / DDSP
    bert_worker.stop()
    gsv5_worker.stop()
    evict_other_residents(keep_pids=set())
    update_vram_btn()

    args = [sys.executable, '-X', 'utf8', '-u', 'engine.py', mode]
    if idx == 0:
        args.extend([str(dest), lang.get()])
    elif idx == 1:
        args.extend([str(dest), file_var.get(), pitch.get()])

    stop_audio()
    try:
        job_env = dict(os.environ, PYTHONUTF8='1', STUDIO_ROLES_LIB=str(roles.LIB), **{'STUDIO_' + fam.upper(): role_name.get()})
        if fam == 'vc':
            job_env.pop('STUDIO_VC63', None)
        elif fam == 'vc63':
            job_env.pop('STUDIO_VC', None)
        with LOG.open('wb') as f:
            job = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=f,
                stderr=f,
                creationflags=subprocess.CREATE_NO_WINDOW,
                env=job_env,
            )
        if idx == 0:
            job.stdin.write(text.encode('utf-8'))
        job.stdin.close()
    except OSError as exc:
        job = None
        _release_gpu_lock()
        messagebox.showerror('无法启动任务', str(exc))
        return

    _set_busy(True)
    start_msgs = (
        '正在生成配音，首次加载模型可能需要一到两分钟…',
        '正在读取并预处理音频…',
        '变声面板运行中，关闭面板即可返回。',
    )
    set_status(start_msgs[idx], 'run')
    set_progress('indeterminate')
    app.after(600, poll)


go_btn = ttk.Button(actions, text=ACTION_LABELS[0], style='Primary.TButton', command=launch)
go_btn.pack(side='left')
play_btn = ttk.Button(actions, text='▶ 试听', style='Secondary.TButton', state='disabled', command=play_last)
play_btn.pack(side='left', padx=(8, 0))
stop_btn = ttk.Button(actions, text='■ 停止', style='Secondary.TButton', state='disabled', command=stop_audio)
stop_btn.pack(side='left', padx=(6, 0))

ttk.Button(actions, text='输出目录', style='Secondary.TButton', command=lambda: os.startfile(OUT)).pack(side='right')
ttk.Button(actions, text='日志', style='Secondary.TButton', command=open_log).pack(side='right', padx=(0, 6))
vram_btn = ttk.Button(actions, text='释放显存', style='Ghost.TButton', state='disabled', command=release_vram)
vram_btn.pack(side='right', padx=(0, 6))

refresh_recent_outputs()


def select_tab(idx):
    current_tab.set(idx)
    if idx == 0:
        switch_engine()
    else:
        show_roles()
    pages[idx].tkraise()
    go_btn.configure(text=ACTION_LABELS[idx])
    for i, btn in enumerate(nav_buttons):
        active = i == idx
        btn.configure(
            bg=CARD if active else SLOT,
            fg=ACCENT if active else MUTED,
            font=FONT_BOLD if active else FONT,
        )


for i, title in enumerate(TAB_TITLES):
    b = tk.Button(
        nav_bar,
        text=title,
        relief='flat',
        bd=0,
        highlightthickness=0,
        cursor='hand2',
        activebackground=CARD,
        activeforeground=ACCENT,
        pady=8,
        command=lambda idx=i: select_tab(idx),
    )
    b.pack(side='left', fill='x', expand=True, padx=2)
    nav_buttons.append(b)

select_tab(0)

# Center window on screen
app.update_idletasks()
w, h = app.winfo_reqwidth(), app.winfo_reqheight()
x = max(0, (app.winfo_screenwidth() - w) // 2)
y = max(0, (app.winfo_screenheight() - h) // 3)
app.geometry(f'{w}x{h}+{x}+{y}')


def close():
    if job or bert_busy or gsv5_busy:
        messagebox.showinfo('任务进行中', '请先关闭变声面板或等待本次转换完成。')
    else:
        stop_audio()
        bert_worker.stop()
        gsv5_worker.stop()
        _release_gpu_lock()
        app.destroy()


app.protocol('WM_DELETE_WINDOW', close)

if '--check' in sys.argv:
    set_progress('determinate', 42)
    set_progress('indeterminate')
    set_progress(None)
    for i in range(len(pages)):
        select_tab(i)
        app.update()
        assert role_name.get() in roles.catalog(family())
        dialog = import_role()
        dialog.update()
        assert dialog.winfo_height() <= app.winfo_screenheight()
        dialog.destroy()
        print(i, pages[i].winfo_reqheight(), pages[i].winfo_height(), app.winfo_geometry())
        assert pages[i].winfo_reqheight() <= pages[i].winfo_height()
    select_tab(0)
    for label, key in ENGINES.items():
        engine_name.set(label)
        switch_engine()
        app.update()
        assert family() == key and role_name.get() in roles.catalog(key)
        assert len(lang_box['values']) == (6 if key == 'gsv5' else (5 if key == 'bert' else 2))
        if key == 'bert':
            assert bert_panel.winfo_manager() and not gsv5_panel.winfo_manager()
            lang.set('自动混读')
            app.update()
            assert exclude_row.winfo_manager()
            assert pages[0].winfo_reqheight() <= pages[0].winfo_height()
            lang.set('中文')
            app.update()
            assert not exclude_row.winfo_manager()
            assert collect_bert_params(strict=True)['length_scale'] >= 0.5
        elif key == 'gsv5':
            assert gsv5_panel.winfo_manager() and not bert_panel.winfo_manager()
            assert pages[0].winfo_reqheight() <= pages[0].winfo_height()
            assert collect_gsv5_params(strict=True)['sample_steps'] >= 8
        else:
            assert not bert_panel.winfo_manager() and not gsv5_panel.winfo_manager()
        assert actions.winfo_y() + actions.winfo_height() <= shell.winfo_height()
        dialog = import_role()
        dialog.update()
        dialog.destroy()
    assert actions.winfo_y() + actions.winfo_height() <= shell.winfo_height()
    app.destroy()
else:
    app.mainloop()
