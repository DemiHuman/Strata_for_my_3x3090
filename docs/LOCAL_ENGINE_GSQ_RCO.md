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

cmake -G Ninja -S engine -B build-q4lite \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j "$(nproc)"

./build-q4lite/strata --geometry       # должно напечатать q4_lite
```

`CMAKE_CUDA_ARCHITECTURES` — под свои карты: 86 (RTX 3090), 89 (4090), 120 (5090). У AMD — `STRATA_ENABLE_HIP`
и `tools/packaging/build_hip_linux.sh`.

## 2. Зарегистрировать в Stratе

Ничего не подменяйте руками: у Stratы есть штатная команда для собранного на этой машине движка.

```bash
strata components add-build build-q4lite
```

Она добавляет сборку как **локальный неподписанный движок**: он виден в списке, выбирается только явно
(сама за штатный пакет не выдаётся), а подписи фида обновлений при этом продолжают проверяться. Если сборка
не запускается на этой машине (например, собрана под другую арку), команда откажет и ничего не запишет.

Проверить, что компонент появился:

```bash
strata components engines
```

## 3. Запустить

```bash
strata launch --preset <пресет>
```

Если в конфиге движок указан явно, Stratа возьмёт локальную сборку; иначе выберите её в списке движков
(`strata components use`).

## 4. Установить GSQ-RCO

```bash
strata install --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS \
  --gguf-dir /путь/к/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS --mtp off --vision yes --yes --no-start
```

Установщик соберёт trunk-view, пак и — при `--mtp on` — соберёт драфтер прямо из головы `blk.40` внутри
файла модели (сайдкара в репозитории ISTA-DASLab нет).

## Что важно помнить

- **Обновление Stratы** поставит свой пакет движка; локальная сборка останется в списке, но проверьте,
  что запуск всё ещё использует её.
- **Размер и скорость**: сборка только под свою арку, поэтому ядра есть лишь для неё.
- **Подпись**: локальная сборка не подписана проектом — это её свойство, а не обход проверки: Stratа
  показывает её как локальную и не выбирает без явного указания.
