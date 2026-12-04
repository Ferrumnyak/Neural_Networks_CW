"""Сборка PDF по шаблону преподавателя из готовых результатов."""

import argparse
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


TITLE = "Прореживание нейронной сети и структура сохранившихся связей"
AUTHORS = "Бадертдинов Дильназ, Железняк Николай, Хомякова Ксения"
COVER_HEADERS = (
    "МИНИСТЕРСТВО ТРАНСПОРТА РОССИЙСКОЙ ФЕДЕРАЦИИ",
    "ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ АВТОНОМНОЕ ОБРАЗОВАТЕЛЬНОЕ",
    "УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ",
    "«РОССИЙСКИЙ УНИВЕРСИТЕТ ТРАНСПОРТА», РУТ (МИИТ)",
)
FASHION_SOURCE = "https://github.com/zalandoresearch/fashion-mnist"
FASHION_PAPER = "https://arxiv.org/abs/1708.07747"
PRUNING_PAPER = "https://proceedings.mlr.press/v162/pellegrini22a.html"
WIDTH, HEIGHT = A4


def number(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def percent(value):
    return f"{number(100 * value)}%"


def percentage_ci(row):
    return f"{percent(row['mean'])} [{number(100 * row['low'])}; {number(100 * row['high'])}]"


def pp_ci(row):
    return f"{number(100 * row['mean'])} [{number(100 * row['low'])}; {number(100 * row['high'])}] п. п."


def ci(row, digits=3):
    return f"{number(row['mean'], digits)} [{number(row['low'], digits)}; {number(row['high'], digits)}]"


def scientific(value):
    coefficient, exponent = f"{value:.2e}".split("e")
    return f"{coefficient.replace('.', ',')} × 10<super>{int(exponent)}</super>"


def cover(canvas, _doc):
    canvas.setTitle(TITLE)
    canvas.setAuthor(AUTHORS)
    canvas.setSubject("Курсовая работа по курсу «Нейронные сети»")

    def center(top, text, bold=False):
        canvas.setFont("Times-Bold-Cyr" if bold else "Times-Cyr", 14)
        canvas.drawCentredString(304.5, HEIGHT - top - 12, text)

    for i, text in enumerate(COVER_HEADERS):
        center(74.3 + i * 18.75, text, bold=True)
    center(205.4, "АКАДЕМИЯ «ВЫСШАЯ ИНЖЕНЕРНАЯ ШКОЛА»")
    center(280.1, "КУРСОВАЯ РАБОТА", bold=True)
    center(298.9, "по курсу")
    center(317.6, "«Нейронные сети»")
    center(392.6, "на тему")
    center(411.1, f"«{TITLE}»")

    canvas.setFont("Times-Cyr", 14)
    for top, text in [
        (486.2, "Выполнили:"), (504.9, "студенты 4 курса ВИШ РУТ МИИТ"),
        (523.7, AUTHORS), (560.9, "Руководитель:"), (579.7, "Н. С. Мартыненко"),
    ]:
        canvas.drawRightString(565.5, HEIGHT - top - 12, text)
    for top, text in [(654.7, "Сдана на проверку:"), (692.0, "Дата защиты и оценка:")]:
        canvas.drawString(43.8, HEIGHT - top - 12, text)
        y = HEIGHT - top - 29
        canvas.setLineWidth(0.35)
        canvas.line(43.8, y, 195, y)
    center(792, "Москва, 2026", bold=True)


def page_number(canvas, doc):
    canvas.setFont("Times-Cyr", 14)
    canvas.drawCentredString(304.5, 54, str(doc.page))


class Report:
    """Оформление абзацев, таблиц и подписей в одном месте."""

    def __init__(self, figures):
        self.figures = figures
        self.story = [PageBreak()]
        self.body = ParagraphStyle("Текст", fontName="Times-Cyr", fontSize=14, leading=18.75,
                                   alignment=TA_JUSTIFY, spaceAfter=12)
        self.heading = ParagraphStyle("Заголовок", parent=self.body, fontName="Times-Bold-Cyr",
                                      alignment=TA_LEFT, spaceAfter=6, keepWithNext=True)
        self.caption = ParagraphStyle("Подпись", parent=self.body, fontSize=12, leading=14.5,
                                      alignment=TA_CENTER, spaceBefore=5, spaceAfter=11)
        self.cell = ParagraphStyle("Таблица", parent=self.body, fontSize=10.6, leading=13,
                                   alignment=TA_LEFT, spaceAfter=0)

    def page(self, heading):
        if len(self.story) > 1:
            self.story.append(PageBreak())
        self.section(heading)

    def section(self, heading):
        self.story.append(Paragraph(heading, self.heading))

    def text(self, *paragraphs):
        self.story.extend(Paragraph(paragraph, self.body) for paragraph in paragraphs)

    def table(self, headers, rows, widths, caption):
        content = [[Paragraph(f"<b>{value}</b>", self.cell) for value in headers]]
        content.extend([Paragraph(str(value), self.cell) for value in row] for row in rows)
        table = Table(content, colWidths=widths, hAlign="CENTER")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf1")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#7d8790")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        self.story.append(KeepTogether([table, Paragraph(caption, self.caption)]))

    def figure(self, filename, max_width, caption):
        image = Image(str(self.figures / filename))
        image.drawHeight = image.imageHeight * max_width / image.imageWidth
        image.drawWidth = max_width
        self.story.append(KeepTogether([image, Paragraph(caption, self.caption)]))


def link(url, label):
    return f'<link href="{escape(url)}" color="#204e7a"><u>{escape(label)}</u></link>'


def methods(report, config, selection):
    first, second = config["widths"]
    report.page("Введение")
    report.text(
        "У полносвязного слоя каждый нейрон получает сигнал от всех входов. Для изображений 28×28 это 784 входа на нейрон, даже если для распознавания некоторого признака важна небольшая группа соседних пикселей. Мы исследуем, какие связи остаются, если постепенно убирать слабые веса уже обученной сети.",
        "Цель работы — измерить, как итеративное прореживание меняет точность классификации Fashion-MNIST и расположение входных связей первого скрытого слоя. Начинаем с плотной сети с двумя скрытыми слоями. На каждом шаге убираем пятую часть оставшихся весов с наименьшими модулями и коротко дообучаем сеть при фиксированной маске.",
        "В работе два сравнения. Первое — проверка качества при разных уровнях разреженности и при обучении с нуля на той же подсети. Второе — сравнение пространственной компактности масок со случайным расположением того же числа пикселей и с матрицей, которая точно реализует свёртку.",
        f"Гипотеза состоит в том, что входные связи становятся локальнее по мере прореживания. Похожие явления описали Пеллегрини и Бироли [2]. Их результат послужил мотивацией для нашего эксперимента на Fashion-MNIST с собственной мерой локальности. Все основные сравнения проведены на {len(config['seeds'])} случайных инициализациях.",
    )

    report.page("Данные")
    report.text(
        f"Fashion-MNIST содержит 70 000 изображений предметов одежды и обуви, каждое размером 28×28 пикселей в оттенках серого. Источник данных — {link(FASHION_SOURCE, 'репозиторий Zalando Research')} [1]. В датасете десять классов: футболка, брюки, пуловер, платье, пальто, сандалия, рубашка, кроссовок, сумка и ботинок.",
        "В официальной обучающей части 60 000 изображений. Из каждого класса случайно выделяются 600 примеров на валидацию при seed 2026. Остальные 54 000 образуют выборку для обучения. Исходная тестовая часть из 10 000 изображений используется без изменений. Разбиение одно и то же во всех сериях, поэтому разброс между сериями показывает влияние инициализации и порядка батчей на этих данных.",
    )
    report.table(["Выборка", "Изображений", "На класс", "Как используется"], [
        ["Train", "54 000", "5 400", "Обновление параметров сети"],
        ["Validation", "6 000", "600", "Подбор параметров и выбор чекпойнта"],
        ["Test", "10 000", "1 000", "Итоговое измерение accuracy"],
    ], [92, 82, 65, 265], "Таблица 1. Разбиение Fashion-MNIST")
    mean, std = config["normalization"]["mean"], config["normalization"]["std"]
    report.text(
        f"Исходные значения пикселей от 0 до 255 делятся на 255. Затем из каждого значения вычитается среднее {number(mean, 5)} и результат делится на стандартное отклонение {number(std, 5)}. Обе величины рассчитаны только на train и применяются ко всем трём выборкам. Повороты, сдвиги и другие аугментации не применяются.",
        "Вход модели — вектор из 784 чисел, полученный чтением изображения по строкам. Поэтому вес с индексом 28·r + c соответствует пикселю в строке r и столбце c. Это соответствие позволяет восстановить изображение каждой входной маски без дополнительной обработки или перестановки пикселей.",
    )

    report.page("Модель")
    report.text(
        f"Базовая модель — плотная сеть 784 → {first} → {second} → 10. У неё два скрытых полносвязных слоя с ReLU и линейный выход. Скрытые слои нужны для нелинейных признаков, а полносвязный вход позволяет сравнивать веса по всему изображению. У плотной сети нет заданных локальных окон и общих параметров для соседних позиций.",
        "На выходе получаем 10 логитов, по одному на класс. При обучении минимизируем среднюю кросс-энтропию оптимизатором Adam. Предсказанный класс — индекс максимального логита. Основная метрика — accuracy, доля верных ответов. Она подходит для этой задачи, поскольку в каждой выборке классы представлены поровну, а задание требует сравнивать общую точность.",
        "Для подбора взяли две ширины скрытых слоёв и два значения скорости обучения. Каждый вариант обучался 14 эпох с двумя пилотными seed, 101 и 102. Сравнивали среднюю accuracy по validation на последней эпохе.",
    )
    rows = [[" × ".join(map(str, row["widths"])), number(row["lr"], 3),
             *[percent(score) for score in row["val_scores"]], percent(row["val_mean"])]
            for row in selection["candidates"]]
    report.table(["Скрытые слои", "Скорость", "Seed 101", "Seed 102", "Среднее"], rows,
                 [110, 97, 99, 99, 99], "Таблица 2. Подбор архитектуры и скорости обучения по validation")
    report.text(
        f"Выбрали слои {first} и {second} и скорость {number(config['lr'], 3)}. В основном эксперименте плотная модель обучалась {config['dense_epochs']} эпох батчами по {config['batch_size']} примеров. Инициализацию сети и перестановку объектов в начале эпохи задают фиксированные случайные состояния. Пилотные и итоговые seed различаются.",
    )

    report.page("Модель. Прореживание и обучение с нуля")
    report.text(
        "Маска — булева матрица той же формы, что и матрица весов слоя. Единица разрешает связь, ноль фиксирует её вес равным нулю. В начале все связи разрешены. Смещения в прореживании не участвуют, поскольку они задают сдвиг нейрона и не связывают два нейрона или пиксель с нейроном.",
        "На каждом шаге берём только разрешённые веса трёх слоёв, сортируем их вместе по модулю и помечаем 20% наименьших как удалённые. Если веса равны по модулю, сохраняется порядок в общей последовательности. Удалённые веса сразу обнуляются. Дообучение идёт две эпохи со скоростью 0,3 от исходной. Градиент удалённых связей обнуляется, после каждого шага оптимизатора к весам снова применяется маска.",
        "Глобальную разреженность считаем как долю нулей среди элементов трёх матриц весов. При каждом шаге остаётся около 0,8 от предыдущего числа связей. После 10 шагов остаётся примерно 10,74%, после 11 — 8,59%. Небольшое отличие от формулы возможно из-за округления числа удаляемых связей до целого.",
        "Accuracy на train и test записываем сразу после удаления весов и после дообучения. Так можно увидеть, какой провал вызвало само удаление связей и сколько точности вернулось после обновления оставшихся весов.",
        "Для шагов 3, 7 и 11 дополнительно создаём новую сеть, случайно инициализируем все её параметры и применяем точную копию полученной маски. Она обучается 24 эпохи с исходной скоростью. Сравнение парное: каждая случайно обученная подсеть сравнивается со своей дообученной версией. Дообученная версия унаследовала и параметры, и предыдущий бюджет обучения, поэтому разница описывает два заданных режима в целом.",
    )

    report.page("Модель. Как измеряем локальность")
    report.text(
        "Для каждого нейрона первого слоя раскладываем входные связи в бинарное изображение 28×28. Пусть k — число активных пикселей, c — среднее их координат, а R² — средний квадрат расстояния активных пикселей до c. Для пикселей в одном компактном пятне R² мал, для разбросанных по кадру — больше.",
        "Делить R² на одну константу для всех нейронов было бы неудобно. Даже для случайной маски ожидаемый разброс зависит от k. Поэтому сравниваем с k случайными пикселями, выбранными без возвращения из 784. Если V — сумма дисперсий координат всех пикселей, то ожидаемый R² равен V·(784/783)·(k−1)/k. Мера локальности L = 1 − R² / E(R²). Для случайной маски среднее равно нулю, а компактное расположение даёт положительное L. При k меньше 2 меру не считаем.",
        "В качестве второй характеристики находим окно 5×5, в которое попадает больше всего активных пикселей, и делим их число на k. Эта доля показывает, насколько маска укладывается в один квадрат, а L учитывает расстояния до центра по всему изображению, включая отдельные удалённые связи.",
        "Для эталона записываем один фильтр 5×5 без дополнения краёв в виде обычной матрицы размером 576×784. Каждая строка имеет 25 ненулевых элементов — копию одного и того же ядра на новой позиции. Проверяем на случайных входах, что умножение на эту матрицу совпадает с результатом свёртки.",
        "Сначала усредняем L по нейронам внутри каждого запуска, затем сравниваем запуски. Для каждой серии оцениваем наклон прямой L от глобальной разреженности на 11 шагах после начала удаления. Двусторонний t-тест проверяет, отличается ли средний наклон от нуля. 95%-е t-интервалы строятся по сериям; одни и те же сети на соседних шагах не считаются независимыми наблюдениями.",
    )


def results(report, config, summary):
    stages, comparisons = summary["stages"], summary["comparisons"]
    dense, final = stages[0], stages[-1]
    best_mean = max(stages, key=lambda row: row["test_accuracy"]["mean"])
    local_peak = max(stages, key=lambda row: row["locality"]["mean"])
    total = len(config["seeds"])
    report.page("Результаты. Обучение и точность после прореживания")
    report.figure("01_learning.png", 474,
                  f"Рисунок 1. Обучение плотной модели. Линии показывают среднее по {total} сериям, полосы — 95%-е интервалы для среднего.")
    report.text(
        f"К концу обучения плотная модель получила {percent(dense['train_accuracy']['mean'])} на train, {percent(dense['val_accuracy']['mean'])} на validation и {percent(dense['test_accuracy']['mean'])} на test. На рисунке 1 видно, что основные изменения происходят в начале обучения, после чего рост accuracy на validation замедляется.",
    )
    report.figure("02_accuracy.png", 474,
                  "Рисунок 2. Accuracy сразу после удаления весов (пунктир), после дообучения (синяя линия) и при обучении с нуля (оранжевые точки). Полосы и отрезки — 95%-е интервалы для среднего.")
    report.text(
        f"Максимум средней тестовой accuracy среди показанных шагов приходится на разреженность {percent(best_mean['sparsity'])} и составляет {percent(best_mean['test_accuracy']['mean'])}. Этот максимум описывает полученную кривую. Модель для примеров и сохранения выбрана по validation.",
        f"После последнего удаления дообучение поднимает среднюю тестовую accuracy с {percent(final['test_before']['mean'])} до {percent(final['test_accuracy']['mean'])}. В сравнении с плотной моделью среднее парное изменение составляет {pp_ci(summary['final_test_delta'])} При этом остаётся {number(final['remaining'], 0)} из {number(dense['remaining'], 0)} весов.",
    )

    report.page("Результаты. Обучение на одинаковых масках")
    report.table(["Шаг", "Нулевых весов", "Осталось весов", "Train", "Test"], [
        [row["step"], percent(row["sparsity"]), number(row["remaining"], 0),
         percent(row["train_accuracy"]["mean"]), percent(row["test_accuracy"]["mean"])]
        for row in [dense, *(stages[entry["step"]] for entry in comparisons)]
    ], [52, 110, 110, 110, 122], "Таблица 3. Средняя accuracy плотной модели и дообученных сетей на выбранных шагах")
    report.table(["Нулевых весов", "Test после дообучения", "Test с нуля", "Парная разница и 95%-й интервал"], [
        [percent(stages[row["step"]]["sparsity"]), percent(stages[row["step"]]["test_accuracy"]["mean"]),
         percent(row["test_accuracy"]["mean"]), pp_ci(row["test_delta"])] for row in comparisons
    ], [90, 110, 95, 209], "Таблица 4. Сравнение двух режимов на одних и тех же масках")
    first_delta, last_delta = comparisons[0]["test_delta"], comparisons[-1]["test_delta"]
    layers = ", ".join(percent(rate) for rate in final["layer_sparsity"])
    report.text(
        f"При {percent(stages[comparisons[0]['step']]['sparsity'])} нулей средняя парная разница между режимами составляет {pp_ci(first_delta)} При {percent(final['sparsity'])} нулей она составляет {pp_ci(last_delta)} Разница рассчитана как accuracy дообученной сети минус accuracy сети, обученной с нуля. Парный интервал использует разброс разностей по {total} исходным маскам.",
        "Оба режима используют одни и те же связи. Дообученная сеть получила больше эпох за весь эксперимент, но на каждой конкретной маске она проводит две эпохи, а обучение с нуля — 24. Повышение точности на первых шагах может быть связано и с отбором связей, и с дополнительной оптимизацией. Для отдельных разреженных подсетей гиперпараметры заново не подбирались.",
        f"Уровни разреженности в таблице относятся ко всем трём слоям вместе. По отдельности финальные доли нулей в первом, втором и выходном слоях составляют {layers} соответственно. Квота на удаление была общей, поэтому слой с большим числом малых весов мог потерять большую долю связей. Полные ряды для 12 состояний каждой сети сохранены в приложении.",
    )

    report.page("Результаты. Пространственная структура связей")
    report.figure("03_locality.png", 474,
                  "Рисунок 3. Средняя локальность первого слоя и доля нулевых весов в каждом слое. Полосы показывают 95%-е интервалы для среднего.")
    report.figure("04_structure.png", 455,
                  "Рисунок 4. Слева четыре маски после последнего шага и четыре строки матрицы свёртки. Справа для каждого пикселя показана доля нейронов, с которыми он связан.")
    conv = summary["conv"]
    report.text(
        f"Локальность достигает {number(local_peak['locality']['mean'], 3)} при {percent(local_peak['sparsity'])} нулей и снижается до {number(final['locality']['mean'], 3)} в финале. Средний наклон на 10 п. п. равен {ci(summary['locality_slope_10pp'])} (p = {scientific(summary['locality_trend_p'])}). В финале исключено {summary['locality_excluded_counts'][-1]} нейронов с менее чем двумя связями из {total * config['widths'][0]}.",
        f"В лучшее окно 5×5 в финале попадает в среднем {percent(final['box']['mean'])} связей нейрона. У свёртки в таком окне находятся все 25 связей, а L = {number(conv['locality'], 3)}. Максимальное расхождение между матричным умножением и свёрткой на проверочных входах составляет {scientific(conv['max_error'])}.",
        "Свёртка даёт одинаковые квадратные окна, сдвинутые по сетке. У прореженной сети пятна и отдельные пиксели образуют нерегулярные маски. Структура зависит от положения пикселей, и у модели нет механизма, который заставлял бы соседние нейроны использовать копии одних и тех же весов.",
    )

    report.page("Результаты. Ресурсы и примеры предсказаний")
    resources = summary["resources"]
    parameter_kib = number(resources["dense_parameter_bytes"] / 1024, 1)
    report.table(["Показатель", "Плотная модель", "После прореживания"], [
        ["Разрешённые связи", number(dense["remaining"], 0), number(final["remaining"], 0)],
        ["Память под тензоры параметров, КиБ", parameter_kib, parameter_kib],
        ["Прямой проход 512 примеров, мс", number(resources["dense_forward_ms"]["mean"], 3),
         number(resources["pruned_forward_ms"]["mean"], 3)],
        ["Длительность обучения, с", number(resources["dense_fit_seconds"]["mean"], 1),
         "+ " + number(resources["pruning_fit_seconds"]["mean"], 1)],
    ], [240, 113, 151], "Таблица 5. Средние значения по сериям на CPU. Время под знаком плюс — сумма 11 дообучений.")
    report.text(
        "Нулевые веса хранятся в тех же плотных тензорах float32. Поэтому память параметров одинакова, а обычный полносвязный слой выполняет умножения и для нулевых элементов. Время прямого прохода измерялось после прогрева на батче из 512 изображений и зависит от загрузки компьютера. Плотное обучение засекалось с проверкой на validation после каждой эпохи. В памяти параметров учитываются только веса и смещения.",
    )
    checkpoint = summary["checkpoint"]
    report.figure("05_examples.png", 259,
                  "Рисунок 5. Первые три верных ответа на test сверху и первые три ошибки снизу. Слева от стрелки указана метка, справа — ответ модели.")
    report.text(
        f"Для примеров загружен чекпойнт с seed {checkpoint['seed']}, шаг {checkpoint['step']}. Он выбран по максимальной accuracy на validation ({percent(checkpoint['scores']['val_accuracy'])}). После загрузки accuracy на test составила {percent(checkpoint['test_reloaded'])}. Эти примеры иллюстрируют типы ошибок, а их общая частота оценивается по всему test.",
    )


def conclusion(report, summary, archive_note, code_url):
    dense, final = summary["stages"][0], summary["stages"][-1]
    local_peak = max(summary["stages"], key=lambda row: row["locality"]["mean"])
    last_scratch = summary["comparisons"][-1]["test_accuracy"]["mean"]
    report.page("Заключение")
    report.text(
        f"После 11 шагов доля нулей достигла {percent(final['sparsity'])}. Accuracy на test снизилась с {percent(dense['test_accuracy']['mean'])} у плотной сети до {percent(final['test_accuracy']['mean'])} в финале. При случайной инициализации и обучении на тех же финальных масках средняя accuracy составила {percent(last_scratch)}. Даже с таким малым числом связей полученные подсети решают задачу классификации.",
        f"Связи первого слоя становились компактнее до {percent(local_peak['sparsity'])} нулей, затем эффект ослабевал. Средний наклон за весь диапазон остаётся положительным. Доля связей в лучшем окне 5×5 при этом росла. На L влияют все сохранившиеся связи, в том числе далёкие от центра. Доля связей в окне зависит и от их общего числа. Часть эффекта может объясняться положением объектов в кадре, потому что случайный эталон выбирает и пиксели фона.",
        "В сравнении со свёрткой прореженные веса остаются нерегулярными и чаще выходят за пределы одного окна 5×5. Смысл сходства — пространственная компактность части связей. В свёртке эта компактность задаётся архитектурой, а в MLP проявляется в результате обучения и отбора связей. Для экономии памяти или ускорения потребуется отдельное разреженное представление и соответствующие операции.",
    )
    report.section("Приложение")
    if code_url:
        report.text(f"Код, результаты, описание запуска и чекпойнт доступны в каталоге {link(code_url, 'Материалы курсовой работы')}.")
    if archive_note:
        report.text(archive_note)
    report.text(
        "Эксперимент запускается командой <b>python experiment.py --output reproduced</b>, графики — командой <b>python analysis.py --results reproduced</b>. Инструкции в README.md. Fashion-MNIST загружается из официального репозитория. <b>model.load_checkpoint</b> восстанавливает модель и параметры нормализации из файла <b>results/best_model.pt</b>.",
        f"[1] Xiao H., Rasul K., Vollgraf R. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms, 2017. {link(FASHION_PAPER, 'arXiv:1708.07747')}.",
        f"[2] Pellegrini F., Biroli G. Neural Network Pruning Denoises the Features and Makes Local Connectivity Emerge in Visual Tasks. ICML, PMLR 162, 2022, с. 17601–17626. {link(PRUNING_PAPER, 'Статья в PMLR')}.",
    )


def write_content(report, directory, archive_note, code_url):
    config, selection, summary = [json.loads((directory / name).read_text(encoding="utf-8"))
                                  for name in ("config.json", "selection.json", "summary.json")]
    methods(report, config, selection)
    results(report, config, summary)
    conclusion(report, summary, archive_note, code_url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("output/pdf/coursework.pdf"))
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--code-url")
    args = parser.parse_args()
    pdfmetrics.registerFont(TTFont("Times-Cyr", str(args.fonts / "times.ttf")))
    pdfmetrics.registerFont(TTFont("Times-Bold-Cyr", str(args.fonts / "timesbd.ttf")))
    pdfmetrics.registerFontFamily("Times-Cyr", normal="Times-Cyr", bold="Times-Bold-Cyr")

    report = Report(args.results / "figures")
    note = None
    if args.archive:
        note = (f"Вложение <b>{escape(args.archive.name)}</b> содержит код, инструкцию запуска, чекпойнт, "
                "таблицы и рисунки. ZIP также предоставляется отдельным файлом. Чтобы извлечь его из PDF, "
                "откройте список вложений в программе для чтения PDF.")
    write_content(report, args.results, note, args.code_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=68, bottomMargin=71,
                            leftMargin=38, rightMargin=24, title=TITLE, author=AUTHORS)
    doc.build(report.story, onFirstPage=cover, onLaterPages=page_number)
    if args.archive:
        writer = PdfWriter(clone_from=PdfReader(buffer))
        writer.add_attachment(args.archive.name, args.archive.read_bytes())
        with args.output.open("wb") as stream:
            writer.write(stream)
    else:
        args.output.write_bytes(buffer.getvalue())
    print(args.output)


if __name__ == "__main__":
    main()
