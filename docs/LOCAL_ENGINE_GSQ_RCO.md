# Локальный движок для GSQ-RCO (и других неравномерных квантов)

Пакет движка, который Strata ставит из фида, собран без GPU-ядер для IQ2_XXS / IQ2_XS / IQ2_S / IQ1_M в
down-проекции экспертов. Кванты ISTA-DASLab (GSQ + RCO) их используют, поэтому со штатным пакетом модель
не поднимается:

```
strata generate: layer 1's experts are ?/IQ2_XXS (ggml types 29/16), which this engine has no GPU kernels for
```

Ядра в исходниках есть — в `STRATA_D_FMTS` не хватало четырёх типов (этот патч уже в `main`). Значит нужен
движок, собранный из этого репозитория.

## 1. Собрать

```bash
git clone https://github.com/DemiHuman/Strata_for_my_3x3090.git
cd Strata_for_my_3x3090

# только движок формы q4_lite (то, что нужно Qwen4)
cmake -G Ninja -S engine -B build-q4lite \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j "$(nproc)"

./build-q4lite/strata --geometry       # должно напечатать q4_lite
```

`CMAKE_CUDA_ARCHITECTURES` — под свои карты: 86 (RTX 3090), 89 (4090), 120 (5090), у AMD — `STRATA_ENABLE_HIP`
и `tools/packaging/build_hip_linux.sh`, у Apple — сборка не нужна, там другой движок.

## 2. Поставить

```bash
python3 tools/install_local_engine.py --binary build-q4lite/strata --shape q4_lite
```

Скрипт:

- находит установленный пакет формы `q4_lite`, кладёт бинарник на место `<entrypoint>` (старый сохраняет как
  `<entrypoint>.orig`);
- пересчитывает `sha256` и размер в `engine-component.json`, иначе Strata откажется запускать пакет;
- проверяет `--geometry` и предупреждает, если форма не совпала.

## 3. Запустить

Пакет собран не проектом и не подписан. Нужно сказать это явно:

```bash
STRATA_ALLOW_LOCAL_ENGINE=1 strata launch --preset <пресет>
```

Переменная действует **только на подпись компонента движка**, и только на этот запуск; подписи фида
обновлений проверяются всегда. В лог пишется одна строка:

```
strata: local engine build: the signature of <shape> is not checked this run (STRATA_ALLOW_LOCAL_ENGINE is set)
```

Без переменной Strata откажется:

```
The engine package failed its integrity check: the signature does not match the signed content
```

## 4. Проверить

```bash
curl -s http://127.0.0.1:8080/v1/models | head -c 200
```

Установка GSQ-RCO из файлов, которые уже лежат на диске:

```bash
strata install --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --gguf-dir /путь/к/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS --mtp off --vision yes --yes --no-start
```

Установщик соберёт trunk-view, пак и — если `--mtp on` — соберёт драфтер прямо из головы `blk.40`
внутри файла модели (сайдкара в репозитории ISTA-DASLab нет).

## Что важно помнить

- **Обновление Stratы затрёт локальный движок**: `strata update` поставит свой пакет. После обновления
  повторите шаги 2–3.
- **Размер и скорость**: сборка только под свою арку, поэтому `--geometry` и ядра есть лишь для неё.
- **Подпись**: `STRATA_ALLOW_LOCAL_ENGINE=1` — осознанный выбор, не тихий обход. Не выставляйте её в
  постоянных переменных окружения на машине, которой пользуется кто-то ещё.
