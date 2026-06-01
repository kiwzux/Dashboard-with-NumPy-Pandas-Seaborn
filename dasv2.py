import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os 

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", palette="muted")

df_raw   = None  
df_work  = None   
fig      = plt.Figure(figsize=(10, 5.5), dpi=100)
canvas   = None
current_chart = "line"

def load_and_extend_data(path: str, nrows: int = 50_000) -> pd.DataFrame:
    """
    Читает CSV, добавляет 4 новых категориальных/временных признака:
      1. datetime  — дата-время замера (из Unix ts)
      2. risk_level — текстовая категория риска по spo2
      3. activity   — категория активности по steps
      4. age_group  — возрастная группа пациента (синтетическая)
    """
    df = pd.read_csv(path, nrows=nrows)

    rng_noise = np.random.default_rng(seed=7)
    outlier_idx = rng_noise.choice(df.index, size=int(len(df) * 0.02), replace=False)
    df.loc[outlier_idx, 'hr']   = rng_noise.uniform(210, 280, size=len(outlier_idx))
    df.loc[outlier_idx, 'spo2'] = rng_noise.uniform(20,  65,  size=len(outlier_idx))

    df['datetime'] = pd.to_datetime(df['ts'], unit='s')
    df['hour']     = df['datetime'].dt.hour
    df['weekday']  = df['datetime'].dt.day_name()

    spo2_clipped = df['spo2'].clip(lower=70, upper=100)
    df['risk_level'] = pd.cut(
        spo2_clipped,
        bins=[70, 90, 95, 100],
        labels=['Высокий', 'Средний', 'Низкий'],
        right=True
    ).astype(str)

    steps_clipped = df['steps'].clip(lower=0)
    df['activity'] = pd.cut(
        steps_clipped,
        bins=[-0.001, 10, 50, 120, 65535],
        labels=['Покой', 'Низкая', 'Средняя', 'Высокая']
    ).astype(str)

    rng = np.random.default_rng(seed=42)
    unique_pids  = df['patient_id'].unique()
    pid_to_age   = dict(zip(
        unique_pids,
        rng.choice(['18–30', '31–45', '46–60', '60+'],
                   size=len(unique_pids))
    ))
    df['age_group'] = df['patient_id'].map(pid_to_age)

    return df


def preprocess_data() -> pd.DataFrame:
    """
    Фильтрация по условию варианта, clip выбросов, IQR-очистка.
    Возвращает рабочую копию — df_raw не изменяется.
    """
    df = df_raw.copy()

    df['hr']   = df['hr'].clip(lower=40, upper=200)
    df['spo2'] = df['spo2'].clip(lower=70, upper=100)
    df['steps'] = df['steps'].clip(lower=0)
    df ['risk_level'] = pd.cut(
        df['spo2'],
        bins = [70, 90, 95, 100],
        labels = ['Высокий', 'Средний', 'Низкий'],
        right = True 
    ).astype(str)
    df['activity'] = pd.cut(
        df['steps'],
        bins = [-0.001, 10, 50, 120, 65535],
        labels = ['Покой', 'Низкая', 'Средняя', 'Высокая']
    ).astype(str)

    df = df[(df['hr'] > 40) & (df['spo2'] > 70)].copy()
    df['cardio_load'] = (df['steps'] * df['hr'] / 100).round(2)
    for pid in df['patient_id'].unique()[:200]:
        mask = df['patient_id'] == pid
        vals = df.loc[mask, 'hr']
        q1, q3 = np.percentile(vals, [25, 75])
        iqr    = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        median = vals.median()
        df.loc[mask, 'hr'] = vals.clip(lower=lo, upper=hi).fillna(median)

    selected_risk = risk_var.get() if risk_var else 'Все'
    selected_act  = act_var.get()  if act_var  else 'Все'
    selected_age  = age_var.get()  if age_var  else 'Все'

    if selected_risk != 'Все':
        df = df[df['risk_level'] == selected_risk].copy()
    if selected_act != 'Все':
        df = df[df['activity'] == selected_act].copy()
    if selected_age != 'Все':
        df = df[df['age_group'] == selected_age].copy()

    return df

def clear_figure():
    """Полная очистка фигуры перед новой отрисовкой."""
    fig.clear()


def plot_line():
    global current_chart
    current_chart = "line"
    clear_figure()

    df_dirty = df_raw.copy()
    df_clean = df_work.copy()

    ax = fig.add_subplot(111)

    sns.kdeplot(
        data=df_dirty, x='hr',
        color='#e05c5c', fill=True, alpha=0.3,
        linewidth=2.0, label='До очистки (с выбросами)',
        ax=ax, clip=(0, 300)
    )
    sns.kdeplot(
        data=df_clean, x='hr',
        color='#4caf50', fill=True, alpha=0.3,
        linewidth=2.0, label='После очистки',
        ax=ax, clip=(0, 300)
    )

    ax.set_title('Сравнение распределения пульса: до и после очистки',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Пульс, уд/мин')
    ax.set_ylabel('Плотность')
    ax.legend()

    fig.tight_layout()
    canvas.draw_idle()


def plot_bar():
    """
    Столбчатая диаграмма: средний пульс и медиана spo2 по группам риска.
    Использует groupby + agg.
    """
    global current_chart
    current_chart = "bar"
    clear_figure()

    df = df_work.copy().dropna(subset=['hr', 'spo2', 'risk_level'])
    agg_df = (df.groupby('risk_level', observed=True)
                .agg(mean_hr=('hr', 'mean'), median_spo2=('spo2', 'median'),
                     count=('hr', 'count'))
                .reset_index())

    ax1 = fig.add_subplot(121)
    sns.barplot(data=agg_df, x='risk_level', y='mean_hr',
                hue='risk_level', palette='Purples_r',
                ax=ax1, legend=False)
    ax1.set_title('Средний пульс по уровню риска', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Уровень риска')
    ax1.set_ylabel('Средний HR, уд/мин')
    for bar in ax1.patches:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                 f'{h:.1f}', ha='center', va='bottom', fontsize=9)

    ax2 = fig.add_subplot(122)
    sns.barplot(data=agg_df, x='risk_level', y='median_spo2',
                hue='risk_level', palette='Greens_r',
                ax=ax2, legend=False)
    ax2.set_title('Медиана SpO2 по уровню риска', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Уровень риска')
    ax2.set_ylabel('Медиана SpO2, %')
    for bar in ax2.patches:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                 f'{h:.1f}', ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    canvas.draw_idle()


def plot_scatter():
    """
    Точечная диаграмма: зависимость cardio_load от hr,
    цвет — уровень риска, размер — steps.
    """
    global current_chart
    current_chart = "scatter"
    clear_figure()

    df = df_work.copy().dropna(subset=['hr', 'cardio_load', 'risk_level'])
    df = df.sample(min(2000, len(df)), random_state=42)

    ax = fig.add_subplot(111)
    palette = {'Высокий': '#6c5ce7', 'Средний': '#00cec9', 'Низкий': '#fd79a8'}
    for risk, grp in df.groupby('risk_level', observed=True):
        ax.scatter(grp['hr'], grp['cardio_load'],
                   c=palette.get(risk, '#999'),
                   label=risk, alpha=0.5, s=15, edgecolors='none')

    ax.set_title('Cardio Load vs Пульс (по уровню риска)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Пульс, уд/мин')
    ax.set_ylabel('Индекс кардионагрузки')
    ax.legend(title='Уровень риска')

    fig.tight_layout()
    canvas.draw_idle()


def plot_heatmap():
    """
    Тепловая карта: средний пульс по возрастной группе и активности.
    Использует pivot_table для подготовки матрицы.
    """
    global current_chart
    current_chart = "heatmap"
    clear_figure()

    df = df_work.copy().dropna(subset=['age_group', 'activity', 'hr'])
    order_act = ['Покой', 'Низкая', 'Средняя', 'Высокая']
    order_age = ['18–30', '31–45', '46–60', '60+']
    pivot = df.pivot_table(
        values='hr', index='age_group', columns='activity',
        aggfunc='mean', observed=True
    ).reindex(index=order_age, columns=order_act)

    ax = fig.add_subplot(111)
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='BuPu',
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Средний HR, уд/мин'}, ax=ax)
    ax.set_title('Средний пульс: возраст × активность',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Уровень активности')
    ax.set_ylabel('Возрастная группа')
    ax.tick_params(axis='x', rotation=0)

    fig.tight_layout()
    canvas.draw_idle()


def refresh_data():
    """Пересчитывает df_work по текущим фильтрам и перерисовывает график."""
    global df_work
    df_work = preprocess_data()
    n = len(df_work)
    status_var.set(f"Записей после фильтрации: {n:,}")
    redraw_current()


def redraw_current():
    """Перерисовывает текущий тип графика."""
    if   current_chart == "line":    plot_line()
    elif current_chart == "bar":     plot_bar()
    elif current_chart == "scatter": plot_scatter()
    elif current_chart == "heatmap": plot_heatmap()


def export_plot():
    """Сохраняет текущую фигуру в PNG или PDF."""
    filepath = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
        title="Экспорт графика"
    )
    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        messagebox.showinfo("Экспорт", f"График сохранён:\n{filepath}")


def reset_filters():
    """Сбрасывает все фильтры в «Все»."""
    risk_var.set('Все')
    act_var.set('Все')
    age_var.set('Все')
    refresh_data()

def build_gui():
    global canvas, risk_var, act_var, age_var, status_var

    root = tk.Tk()
    root.title("Дашборд: Медицинские трекеры")
    root.geometry("1610x900")
    root.configure(bg="#f0f2f5")

    header = tk.Frame(root, bg="#2c3e50", pady=8)
    header.pack(fill=tk.X)
    tk.Label(header, text="Вариант 3 · ПономарёвКА · ИВТб-1304",
             font=("Arial", 9), bg="#2c3e50", fg="#aab7c4").pack()

    btn_frame = tk.Frame(root, bg="#dfe6e9", pady=5)
    btn_frame.pack(fill=tk.X, padx=10, pady=(6, 0))

    style = {"font": ("Arial", 10), "width": 16, "relief": tk.FLAT,
             "cursor": "hand2", "padx": 6, "pady": 4}

    tk.Button(btn_frame, text="Линейный",
              command=plot_line, bg="#3498db", fg="white", **style).pack(side=tk.LEFT, padx=3)
    tk.Button(btn_frame, text="Столбчатый",
              command=plot_bar,  bg="#2ecc71", fg="white", **style).pack(side=tk.LEFT, padx=3)
    tk.Button(btn_frame, text="Точечный",
              command=plot_scatter, bg="#9b59b6", fg="white", **style).pack(side=tk.LEFT, padx=3)
    tk.Button(btn_frame, text="Тепловая карта",
              command=plot_heatmap, bg="#e67e22", fg="white", **style).pack(side=tk.LEFT, padx=3)

    tk.Button(btn_frame, text="Обновить",
              command=refresh_data, bg="#7f8c8d", fg="white", **style).pack(side=tk.RIGHT, padx=3)
    tk.Button(btn_frame, text="Экспорт",
              command=export_plot,  bg="#c0392b", fg="white", **style).pack(side=tk.RIGHT, padx=3)
    tk.Button(btn_frame, text="Сброс",
              command=reset_filters, bg="#95a5a6", fg="white", **style).pack(side=tk.RIGHT, padx=3)
    
    main_frame = tk.Frame(root, bg="#f0f2f5")
    main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

    plot_frame = tk.Frame(main_frame, bg="white", relief=tk.SUNKEN, bd=1)
    plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    canvas_widget = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas_widget.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar = NavigationToolbar2Tk(canvas_widget, plot_frame)
    toolbar.update()
    toolbar.pack(side=tk.TOP, fill=tk.X)

    sidebar = tk.Frame(main_frame, bg="#ecf0f1", width=500,
                       relief=tk.RIDGE, bd=1, padx=12, pady=12)
    sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
    sidebar.pack_propagate(False)

    tk.Label(sidebar, text="ФИЛЬТРЫ", font=("Arial", 16, "bold"),
             bg="#ecf0f1", fg="#2c3e50").pack(anchor=tk.W, pady=(0, 8))
    tk.Label(sidebar, text="Уровень риска:", font=("Arial", 12, "bold"),
             bg="#ecf0f1").pack(anchor=tk.W)
    risk_var = tk.StringVar(value='Все')
    risk_opts = ['Все', 'Высокий', 'Средний', 'Низкий']
    ttk.Combobox(sidebar, textvariable=risk_var, values=risk_opts,
                 state='readonly', width=22).pack(pady=(2, 10))
    tk.Label(sidebar, text="Активность:", font=("Arial", 12, "bold"),
             bg="#ecf0f1").pack(anchor=tk.W)
    act_var = tk.StringVar(value='Все')
    act_opts = ['Все', 'Покой', 'Низкая', 'Средняя', 'Высокая']
    ttk.Combobox(sidebar, textvariable=act_var, values=act_opts,
                 state='readonly', width=22).pack(pady=(2, 10))
    tk.Label(sidebar, text="Возрастная группа:", font=("Arial", 12, "bold"),
             bg="#ecf0f1").pack(anchor=tk.W)
    age_var = tk.StringVar(value='Все')
    age_opts = ['Все', '18–30', '31–45', '46–60', '60+']
    ttk.Combobox(sidebar, textvariable=age_var, values=age_opts,
                 state='readonly', width=22).pack(pady=(2, 10))

    tk.Button(sidebar, text="Применить фильтры",
              command=refresh_data, bg="#3498db", fg="white",
              font=("Arial", 12), relief=tk.FLAT, cursor="hand2",
              padx=6, pady=4).pack(fill=tk.X, pady=(4, 0))
    tk.Label(sidebar, text="─" * 24, bg="#ecf0f1",
             fg="#bdc3c7").pack(pady=(14, 4))
    tk.Label(sidebar, text="Поля данных:", font=("Arial", 16, "bold"),
             bg="#ecf0f1").pack(anchor=tk.W)
    info_text = ("ts — время замера\n"
                 "patient_id — ID пациента\n"
                 "hr — пульс уд/мин\n"
                 "spo2 — сатурация %\n"
                 "steps — шагов\n"
                 "sleep — фаза сна\n"
                 "── Новые признаки ──\n"
                 "datetime — дата/время\n"
                 "risk_level — риск\n"
                 "activity — активность\n"
                 "age_group — возраст")
    tk.Label(sidebar, text=info_text, font=("Arial", 14),
             bg="#ecf0f1", fg="#555", justify=tk.LEFT).pack(anchor=tk.W, pady=4)
    status_bar = tk.Frame(root, bg="#bdc3c7", pady=3)
    status_bar.pack(fill=tk.X, side=tk.BOTTOM)
    status_var = tk.StringVar(value="Загрузка данных...")
    tk.Label(status_bar, textvariable=status_var,
             font=("Arial", 9), bg="#bdc3c7", fg="#2c3e50").pack(side=tk.LEFT, padx=8)

    return root, canvas_widget

if __name__ == "__main__":

    print("Загрузка данных...")
    CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_variant_3.csv')
    df_raw = load_and_extend_data(CSV_PATH, nrows=200_000)
    rng_noise = np.random.default_rng(seed=7)
    print(f"Загружено строк: {len(df_raw):,}")
    print(f"Колонки: {list(df_raw.columns)}")

    risk_var = act_var = age_var = status_var = None
    root, canvas = build_gui()

    df_work = preprocess_data()
    status_var.set(f"Записей после фильтрации: {len(df_work):,}")
    plot_line()

    root.mainloop()
