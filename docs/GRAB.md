# PolyStrata для Grab

## Автоматичне оновлення керованого двигуна

Для стабільних тегів `grab-vN` пакувальник Windows x64 додає файл grab-update-v1.json. Його публікує наявний процес випуску разом із ZIP. Версія 1 гарантує сумісність структури теки, конфігів і запуску. Для несумісних змін підніми версію протоколу й заміни назву файла. Клієнт перевіряє метадані, ставить нову версію поруч з попередньою і керує перемиканням між завданнями. Ручні збірки й окремі процеси PolyStrata не перезапускаються.

Це форк [PolyStrata](https://github.com/simplexai-labs/PolyStrata) під [Grab](https://github.com/FosForNyak/grab).
Зміни лежать окремими шарами, щоб оновлення з основного PolyStrata підтягувались без конфліктів. Ліцензія MIT
та файли третіх сторін лишаються як є.

## Що вже є в PolyStrata (нічого міняти не треба)

Перевірено читанням коду й документації, на справжній картці не запускалось.

- **Qwen4-35B-A3B від Unsloth** (UD-Q4_K_XL, UD-IQ4_XS та інші) на `strata-poly`, з форматами IQ, MTP і кешем
  експертів: [models/qwen4.md](models/qwen4.md).
- **Виклики інструментів Qwen4** (`<tool_call><function=…><parameter=…>`) повертаються як звичайні OpenAI
  `tool_calls`, і в потоці, і без нього. Агент Grab їх уже розуміє.
- **Рівні думання**: `reasoning_effort` `none` / `low` / `high` / `xhigh` (Qwen4 має свої `low` і `xhigh`).
- **Захист від спецтокенів**: `<|im_start|>`, `<think>`, `<tool_call>` у тексті повідомлень і інструментів
  лишаються текстом.
- **Керування моделлю**: `/v1/load`, `/v1/unload`, `/v1/vram`, `/v1/models` і перемикання моделей.
- **Інструмент для логітів**: `poly_logits_dump` рахує top-K імовірностей для кожної позиції тексту
  (`engine/src/poly/logits_dump.cpp`), але як окрема програма, не через сервер.

## Чого бракувало Grab

1. **Імовірності токенів на `strata-poly`.** Сервер передає двигуну `logprobs=K`, але `strata-poly` цей ключ
   пропускає і рядків `LP` не пише. Тому для Qwen4 запит з `logprobs` повертає порожній список без жодної
   помилки. Двигун Flash-Next (`strata`) їх пише.
2. **Сирий текст без шаблону чату.** Лабораторія Grab (`assets/lab/measure.py`) для оцінок тексту запускає
   окремий `llama-server` і питає `/completion` з `n_probs`. На 8 ГБ друга копія моделі поруч не вміщується.
3. **Токенізація через сервер** (`/tokenize`, `/detokenize`), як у `llama-server`.
4. **Оцінка всього тексту за один прохід** (імовірності токенів самого запиту, а не лише відповіді).

## Шари змін

### Шар A: сервер (`terminal/serve/grab_api.py`) — зроблено

Нові маршрути у форматі `llama-server`:

- `POST /tokenize` `{"content": "…", "with_pieces": false}` → `{"tokens": […]}`
- `POST /detokenize` `{"tokens": […]}` → `{"content": "…"}`
- `POST /completion` `{"prompt": "…" або [id, …], "n_predict": 1, "n_probs": 20, "temperature": 0,
  "logit_bias": [[id, bias]], "stop": […]}` → `content`, `stop_type`, `tokens_predicted`, `tokens_evaluated`, і з
  `n_probs` ще `completion_probabilities` з `id` кожного токена та `tokens`.

Особливості:

- Текст у `prompt` завжди простий текст: спецтокени в ньому не стають керуючими. Хто хоче спецтокени, передає їхні id.
- `n_probs` обрізається до стелі двигуна з його рядка `INFO` (`logprobs_max`): 4096 для `strata-poly` з шаром B, 20 для
  двигуна, що її не каже (Flash-Next). Відповідь каже, скільки взято, у полі `n_probs`. Маршрути OpenAI лишаються з
  межею 20: ширше K іде лише ключем `_grab_logprobs` зі значенням-кортежем, якого JSON-запит задати не може.
- `logit_bias` обрізається до ±100. Імовірності беруться із сирих логітів, до будь-якого bias, тож bias їх не змінює;
  лабораторія його більше не шле.
- На двигуні без `LP` (старий `strata-poly`) `n_probs` > 0 дає 400 з поясненням, а не порожній список. Двигун, що
  пише `logprobs=1` у своєму рядку `INFO` (шар B), перевірку проходить.
- Без потоку (`stream`), запит іде через звичайну чергу сервера та кеш префіксів.

Зміни в коді upstream: 7 рядків маршрутизації в `terminal/serve/server.py` (`_post`) і 1 рядок у рядку `GEN`
(`sampling_keys`, ширше K), позначені `Grab layer`.
Тести: `terminal/serve/test_grab_api.py`.

### Шар B: імовірності в `strata-poly` — зроблено, на картці не перевірено

- Новий файл `engine/src/poly/grab_lp.hpp`: читає ключі `logprobs=K` (0..4096) і `allowed=a,b,c` з рядка `GEN` і пише
  `LP <logprob> id:logprob …` у тому ж форматі, що й двигун Flash-Next (`emit_lp_line` у
  `engine/src/program/generate.cpp`). Імовірності беруться з сирих логітів, до температури, штрафів і `logit_bias`.
- `engine/src/poly/main.cpp`, рядки з позначкою `Grab layer`: після кожного `T <id>` рядок `LP`, і `logprobs=1
  logprobs_max=4096` у рядку `INFO`. З `--top-probs N --follow …` у stderr після кожного рядка `top` ще рядок
  `pick <id>:<p>`: імовірність самого тексту, навіть коли його токена немає серед N (лабораторія так рахує перплексію
  без `llama-perplexity`).
- Чому 4096 безпечно: рядок `LP` на 4096 записів важить ~75 КБ, частковий сорт по словнику менше мілісекунди; рядок
  пишуть лише тим, хто попросив `logprobs`. Логіти беруться так само, як для вже наявного `--top-probs` (`Session::picked_from`): з таким
  запитом кожен токен вибирається на CPU, тому швидкий вибір на картці для нього вимкнено. Запити без `logprobs`
  працюють як раніше.
- Довгі відповіді теж мають `LP` для кожного токена, і з MTP: кожен прийнятий токен проходить через той самий вибір
  (так видно з коду; на картці не перевірено).
- Пакетні слоти (`--batch` / `"parallel"`): `LP` лише для першого токена, як і в Flash-Next; сервер і так приймає там
  `logprobs` тільки з `max_tokens` 1.
- Тест `poly_grab_lp_test` (`engine/src/poly/grab_lp_test.cpp`) перевіряє ключі й формат рядка без картки.

### Шар C: лабораторія Grab — у Grab

- `measure.py` замість окремого `llama-server` запускає тимчасовий сервер цього форку з потрібним GGUF і питає його
  `/completion` (до 4096 імовірностей на крок).
- Перплексія й KL: `strata-poly --top-probs N --follow …` з рядками `pick` замість `llama-perplexity`.

### Шар D: оцінка запиту за один прохід — зроблено, на картці не перевірено

- `strata-poly --grab-prompt-probs`: двигун при старті тримає місце для логітів кількох рядків одразу
  (`Options::all_logits`, як `poly_logits_dump`; ~32 рядки × словник на картці) і пише `prompt_logprobs=1` у `INFO`.
  Без ключа все як раніше.
- Рядок `GEN` бере `plogprobs=K pfrom=F`: рядки запиту від `F-1` читаються через `eval_all_logits`, і для кожної
  позиції `p` від `F` до кінця двигун пише `PLP <p> <logprob токена p> id:logprob …` (топ K з сирих логітів, той самий
  формат і ті самі числа, що в `LP`). Кеш префікса береться лише до `F-1`. Відмова (`ERR plogprobs: …`): без ключа при
  старті, з пакетними слотами (`--batch`), з картинками, з `prefill=1`, або коли `F` ≥ довжини запиту.
- `POST /completion` бере `n_prompt_probs` K і `prompt_probs_from` F (1 за замовчуванням) і віддає
  `prompt_probabilities`: `[{"pos", "id", "token", "bytes", "logprob", "top_logprobs": [...]}, …]` для позицій від F.
  Для оцінки токена запиту бери його власне поле `logprob`. Воно є навіть тоді, коли цього токена немає у
  `top_logprobs`. Якщо потрібна тільки оцінка, досить `n_prompt_probs: 1`.
  `top_logprobs` містить K різних кандидатів. K обмежено можливостями двигуна (`logprobs_max`) і відомим розміром
  словника. Фактичне K є в полі `n_prompt_probs` відповіді. Якщо двигун повернув неповний рядок або повторив ID,
  сервер повідомляє про помилку з номером позиції. Сервер задає ключ кортежем `_grab_prompt_logprobs`. Без
  `prompt_logprobs=1` у двигуна, чи з `"parallel"`, це 400.
- Тести: `poly_grab_lp_test`, `serve/test_grab_api.py` (`PromptProbs`: один запит дає ті самі id і числа, що запит на
  кожен токен), `serve/test_logprobs.py` (рядки `PLP` доходять до свого запиту).
- Лабораторія Grab (`assets/lab/measure.py`, `Serve.each`) питає так один раз на приклад, якщо двигун знає ключ, і
  інакше йде старим шляхом, запитом на кожен токен.

### Шар E: дрібниці — пізніше

- Потоковий `/completion`.
- Рівні думання й шаблон для інших моделей, якщо Grab їх використовуватиме.

## Реліз для Grab (двигун одним архівом)

Grab сам качає готовий двигун з релізів цього форку, тож на ПК не треба ні CUDA Toolkit, ні Visual Studio, ні Python.

**Що лежить у релізі `grab-vN`:**

- `polystrata-grab-grab-vN-windows-x64.zip`: увесь PolyStrata, як його лишає setup після першого встановлення:
  `terminal/` з сервером, свій Python у `terminal/python/` з пакетами і бібліотеками CUDA 13 з pip, `strata-poly.exe` і
  `strata-vision.exe` у `terminal/engine-poly/`, `START-HERE.bat`, і `GRAB-ENGINE.json` з тегом, комітом і картами.
- `polystrata-grab-grab-vN-windows-x64.zip.sha256`: хеш архіву, Grab звіряє його перед розпаковкою.
- `strata-poly-windows-x64-<src>.zip`: голий двигун у форматі PolyStrata (на випадок `STRATA_POLY_PREBUILT_URL`).

Збирає це `.github/workflows/grab-release.yml` на `windows-2022` від GitHub: ставить CUDA 13.0.2
(`Jimver/cuda-toolkit`), будує `terminal/tools/make_poly_release.py` (карти `75;86;89;120`: RTX 20, 30, 40, 50; змінна
`GRAB_POLY_ARCHS`), потім пакує `tools/grab/bundle.py`. Бібліотеки CUDA беруться з колес NVIDIA на pip (`nvidia-cublas`,
`nvidia-cuda-runtime`), тих самих, що ставить setup.py; їх дозволено поширювати за ліцензією NVIDIA CUDA EULA.

**Як випустити перший реліз:**

1. Увімкни Actions у форку: Settings → Actions → General → Allow all actions (у форках вони вимкнені, доки їх не
   увімкнути). Там само в Workflow permissions дозволь Read and write.
2. Спершу пробний прогін без релізу: Actions → Grab release → Run workflow (тег `grab-dev`). Збірка йде довго, до
   кількох годин; результат лежить в Artifacts прогону 7 днів.
3. Якщо прогін зелений, постав тег і запуш його:
   ```
   git tag grab-v1
   git push origin grab-v1
   ```
   Workflow сам створить реліз `grab-v1` з трьома файлами.
4. У Grab в `assets/engine.json` має стояти той самий тег (`grab-v1`). Хеш Grab бере з релізу, але його можна й
   вписати в `sha256`, тоді він важить більше за той, що на GitHub.

**Як перевірити архів руками на ПК:**

1. Скачай `polystrata-grab-grab-v1-windows-x64.zip` і `.sha256` з релізу.
2. У PowerShell: `Get-FileHash .\polystrata-grab-grab-v1-windows-x64.zip` — хеш має збігтися з тим, що в `.sha256`.
3. Розпакуй у будь-яку теку, наприклад `D:\test-engine`, і в ній запусти
   `terminal\python\python.exe terminal\serve\server.py --help`: має вивести довідку сервера без помилок.
4. `terminal\engine-poly\strata-poly.exe --help` має вивести довідку двигуна (код виходу 2 — це нормально).
5. `START-HERE.bat` у цій теці налаштовує модель так само, як у звичайному PolyStrata.

Локально без Windows можна перевірити тільки пакувальник: `python -m pytest tools/grab/test_bundle.py`.

## Збірка з коду для Grab (швидко, для тестів)

Grab уміє не тільки качати реліз, а й зібрати двигун з коду цього форку прямо на ПК: Налаштування → Модель →
«Зібрати з коду». Він качає код гілки (git, якщо є, інакше zip), робить `terminal/.venv` системним Python і запускає
`tools/grab/build_local.py build`. Скрипт ставить у цей `.venv` пакети з `requirements.txt` і
`requirements-build.txt` (знову лише коли вони змінились), перевіряє інструменти й збирає `strata-poly` тільки для
своєї карти (`setup.build_engine_poly`, тека `terminal/build-poly`). Другий раз збирається лише те, що змінилось.

Скрипт нічого не ставить у систему: якщо бракує CUDA Toolkit, Visual Studio Build Tools, драйвера 580+ для CUDA 13
чи самої відеокарти, він пише це рядком `GRAB-CHECK {...}` і зупиняється (код виходу 3). Перевірити, чого бракує:

```bat
terminal\.venv\Scripts\python.exe tools\grab\build_local.py check
```

Енкодер картинок за замовчуванням не збирається (`--vision gpu`, щоб зібрати). Тести: `python tools/grab/test_build_local.py`.

## Як оновлюватись з PolyStrata

```sh
git remote add upstream https://github.com/simplexai-labs/PolyStrata
git fetch upstream
git merge upstream/main
```

Конфлікт можливий лише в рядках з позначкою `Grab layer` і блоках під ними: 11 рядків у `terminal/serve/server.py`,
~70 у `engine/src/poly/main.cpp` і 3 у `engine/cmake/strata_poly.cmake`. Потім:
`cd terminal && python -m pytest serve/test_grab_api.py serve/test_logprobs.py`.

`README.md` починається зі вступу про форк (англійською), а далі без змін іде README самого PolyStrata. Якщо upstream змінив
початок свого README і git показав конфлікт, лиши наш вступ і під ним текст upstream цілком.

## Як зібрати на своєму ПК (Windows, RTX 4060)

Потрібні Visual Studio 2022 Build Tools з C++ і CUDA Toolkit 13.0–13.2 (як для будь-якої збірки PolyStrata з коду,
[SOURCE_INSTALL.md](SOURCE_INSTALL.md)). Шар B змінює двигун, тож готовий двигун з релізу його не має: треба зібрати.

Найпростіше, у папці форку, з якої запускається PolyStrata:

```bat
git fetch origin
git checkout grab/poly-logprobs
START-HERE.bat --update --build
```

`--update --build` збирає встановлений двигун наново з цього коду. Якщо PolyStrata стоїть в іншій папці, спершу
`git clone https://github.com/FosForNyak/grab-Engine` і запусти `START-HERE.bat --build` там.

Тільки двигун і тест, вручну, у «x64 Native Tools Command Prompt for VS 2022»:

```bat
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=ON
cmake --build build --target strata-poly poly_grab_lp_test
build\poly_grab_lp_test.exe
```

`89` — це RTX 40. Тест має написати `grab_lp_test: ok`.

## Як перевірити на своєму ПК

Після перезапуску сервера з цієї гілки (порт той, що в Grab, зазвичай 8080):

```powershell
curl.exe -s http://127.0.0.1:8080/tokenize -d "{\"content\": \"Привіт <think>\"}"
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"Столиця України - \", \"n_predict\": 8, \"temperature\": 0}"
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"x\", \"n_predict\": 1, \"n_probs\": 5}"
```

Очікується: у першому `<think>` розбитий на звичайні токени, а не один спецтокен; у другому продовження тексту.
Третій зі старим двигуном дає 400 про `strata-poly`, а з двигуном шару B — `completion_probabilities` з 5
варіантами.

Перевірка шару B на Qwen4 (з двигуном цієї гілки):

```powershell
curl.exe -s http://127.0.0.1:8080/health
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"Столиця України - \", \"n_predict\": 4, \"n_probs\": 3, \"temperature\": 0}"
curl.exe -s http://127.0.0.1:8080/v1/chat/completions -d "{\"model\": \"strata\", \"messages\": [{\"role\": \"user\", \"content\": \"Скажи одне слово\"}], \"max_tokens\": 8, \"reasoning_effort\": \"none\", \"logprobs\": true, \"top_logprobs\": 3}"
```

Що має бути:

- У другому кожен із 4 токенів має `top_logprobs` з 3 варіантами, і з `temperature` 0 обраний токен стоїть першим.
- У третьому `choices[0].logprobs.content` не порожній, і кожен `logprob` від'ємний або 0.
- Відповідь та сама, що й без `n_probs` / `logprobs` (з `temperature` 0): порівняй `content` двох запитів.
- Швидкість відповіді з імовірностями може бути трохи нижчою: токен вибирається на CPU. Без них — як раніше.

Якщо щось не так, збережи вивід і лог сервера: це перевіряється лише на справжній картці.

Перевірка шару D: сервер з двигуном, запущеним з `--grab-prompt-probs` (додай його в `args` конфігу моделі; лабораторія
Grab додає його своєму тимчасовому серверу сама):

```powershell
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"Столиця України - Київ\", \"n_predict\": 1, \"n_prompt_probs\": 3, \"prompt_probs_from\": 2, \"temperature\": 0}"
```

У `prompt_probabilities` має бути запис на кожен токен запиту від другого, з `top_logprobs` з 3 варіантів. Для
порівняння запит `n_probs` 3 на початок тексту до позиції `p` має дати ті самі id і майже ті самі числа, що запис
`pos` = `p` (картка рахує ці два шляхи різними ядрами, тож останні знаки можуть трохи різнитися).

### Повнота списку кандидатів

Для /completion поле n_probs тепер означає найменшу фактичну кількість різних кандидатів серед отриманих позицій (0 без рядків). Поле n_probs_limit показує узгоджену верхню межу. Клієнт, якому потрібен повний розподіл, перевіряє також самі рядки, зокрема на старих версіях сервера.
