# Прореживание нейронной сети и структура сохранившихся связей

Курсовая работа по нейронным сетям. На Fashion-MNIST сравниваем плотную полносвязную сеть, её прореженные версии и сети с теми же масками, обученные с нуля. Отдельно проверяем, сближаются ли пиксели, с которыми связан нейрон первого слоя.

## Как повторить эксперимент

Проверено на Windows, Python 3.13 и CPU. Установите зависимости в отдельное окружение. В PowerShell из папки проекта выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py --output reproduced
.\.venv\Scripts\python.exe analysis.py --results reproduced
```

При первом запуске четыре архива Fashion-MNIST загружаются из [репозитория Zalando Research](https://github.com/zalandoresearch/fashion-mnist) в `data/FashionMNIST/raw`. Их можно скачать вручную в эту папку или передать свой каталог через `--data`. Подбор использует только validation. Итоговый запуск проводит 20 серий, начиная с `seed=1001`. Повтор той же команды продолжает работу с первой незавершённой серии.

Чтобы проверить весь цикл на двух инициализациях, задайте `--seeds 2 --output quick_run` при обучении и `--results quick_run` при анализе. Для другой конфигурации используйте отдельную папку вывода. При смене устройства, версий библиотек или числа потоков точные значения и время могут различаться.

## Где смотреть результаты

| Файл | Содержимое |
| --- | --- |
| `results/config.json`, `results/selection.json` | Настройки итогового запуска и результаты подбора по validation |
| `results/pruning.csv` | Accuracy на train, validation и test, разреженность, время и другие метрики по каждому шагу |
| `results/scratch.csv`, `results/training.csv` | Обучение с нуля на той же маске и история обучения плотной сети |
| `results/neurons.csv`, `results/first_layer_masks.npz` | Метрики по нейронам и булевы маски 28×28 для всех серий и шагов |
| `results/summary.json`, `results/figures/` | Сводные числа, доверительные интервалы и рисунки |
| `results/best_model.pt` | Чекпойнт с максимальной accuracy на validation среди плотных и дообученных сетей |

В `results/figures/masks/` есть галерея всех нейронов на каждом шаге для первой серии. Для другой серии укажите seed и номер шага, например `python analysis.py --gallery 1005 11`. В архиве масок массив `masks` имеет оси `(серия, шаг, нейрон, строка, столбец)`. Порядок серий записан в массиве `seeds`.

Чекпойнт можно загрузить без переобучения. Файл содержит архитектуру и сохранённые параметры нормализации.

```python
from model import accuracy, load_checkpoint, load_data

model, checkpoint = load_checkpoint("results/best_model.pt")
data, _ = load_data("data", "cpu")
print(checkpoint["seed"], checkpoint["step"], accuracy(model, data["test"]))
```

## Отчёт

Основной отчёт — `output/pdf/coursework.pdf`. В PDF вложен ZIP с материалами. Сценарий `report/build_report.py` собирает отчёт из `results/summary.json`, графиков и таблицы подбора. Для повторной сборки на Windows установите пакеты из `report/requirements.txt` и выполните `python report/build_report.py`. Параметр `--archive submission.zip` добавляет вложение, `--code-url` добавляет ссылку на общий каталог, если он появится.

## Как объяснить основные шаги

1. **Маска.** На первом шаге удаляем 20% от всех весов, на втором — 20% от оставшихся. Сортируем модули весов трёх слоёв вместе. После 11 шагов остаётся примерно `0,8¹¹ ≈ 8,59%` весов. Смещения сохраняем.
2. **Обучение с нуля.** Берём ту же схему соединений, заново инициализируем параметры и учим сеть 24 эпохи. Это сравнивает два способа получить рабочие веса одной и той же подсети. Дообученная сеть уже прошла плотное обучение и предыдущие шаги.
3. **Локальность.** Смотрим, насколько далеко активные пиксели разбросаны от своего центра. Случайные маски с тем же числом пикселей дают среднюю локальность около нуля. У маски из компактного пятна значение положительное.
4. **Свёртка.** Её можно записать большой матрицей. В каждой строке одно и то же ядро, сдвинутое в новую позицию. У прореженной сети сравниваем компактность окон и проверяем, как эти окна отличаются от регулярной структуры свёртки.

## Источники

- Xiao H., Rasul K., Vollgraf R. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017. [Статья о датасете](https://arxiv.org/abs/1708.07747)
- Pellegrini F., Biroli G. *Neural Network Pruning Denoises the Features and Makes Local Connectivity Emerge in Visual Tasks*, ICML 2022. [Статья на сайте PMLR](https://proceedings.mlr.press/v162/pellegrini22a.html)
