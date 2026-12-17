# PolyStrata для Grab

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
- `n_probs` обрізається до 20 (стеля двигуна), відповідь каже це в полі `n_probs`.
- `logit_bias` обрізається до ±100 (лабораторія шле 1000).
- На двигуні без `LP` (поки це `strata-poly`) `n_probs` > 0 дає 400 з поясненням, а не порожній список. Коли
  двигун почне писати `logprobs=1` у своєму рядку `INFO`, перевірка сама пропустить запит.
- Без потоку (`stream`), запит іде через звичайну чергу сервера та кеш префіксів.

Єдина зміна в коді upstream: 7 рядків маршрутизації в `terminal/serve/server.py` (`_post`), позначені `Grab layer`.
Тести: `terminal/serve/test_grab_api.py`.

### Шар B: імовірності в `strata-poly` (`engine/src/poly/main.cpp`) — наступне

- Прочитати ключ `logprobs=K` у рядку `GEN` і писати `LP <logprob> id:logprob …` після кожного `T <id>`, у тому ж
  форматі, що й `engine/src/program/generate.cpp`. Top-K є готовий у `sparse_logits.hpp`.
- Почати з відповіді в один токен (`n_predict` 1): саме так лабораторія оцінює текст, і там немає кроків MTP.
- Потім довгі відповіді: логіти кожного прийнятого токена у вікні перевірки MTP.
- Писати `logprobs=1` в `INFO` лише тоді, коли це працює.
- Перевіряти лише на справжній картці (CUDA). Тут немає GPU.

### Шар C: лабораторія Grab — після шару B

- `measure.py`: коли модель лабораторії та сама, що вже працює в PolyStrata, питати `/completion` у PolyStrata
  замість окремого `llama-server`.
- Перплексія й KL для Qwen4: `poly_logits_dump` на вивантаженій моделі (`/v1/unload` → дамп → `/v1/load`).

### Шар D: оцінка запиту за один прохід — пізніше

- Віддавати імовірності токенів самого `prompt` (як `echo` / `prompt_logprobs`) через `eval_all_logits`, яким уже
  користується `poly_logits_dump`. Так оцінка тексту з N токенів займе один прохід замість N запитів.

### Шар E: дрібниці — пізніше

- Потоковий `/completion`.
- Рівні думання й шаблон для інших моделей, якщо Grab їх використовуватиме.

## Як оновлюватись з PolyStrata

```sh
git remote add upstream https://github.com/simplexai-labs/PolyStrata
git fetch upstream
git merge upstream/main
```

Конфлікт можливий лише в 7 позначених рядках `server.py`. Потім:
`cd terminal && python -m pytest serve/test_grab_api.py serve/test_logprobs.py`.

## Як перевірити на своєму ПК

Після перезапуску сервера з цієї гілки (порт той, що в Grab, зазвичай 8080):

```powershell
curl.exe -s http://127.0.0.1:8080/tokenize -d "{\"content\": \"Привіт <think>\"}"
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"Столиця України - \", \"n_predict\": 8, \"temperature\": 0}"
curl.exe -s http://127.0.0.1:8080/completion -d "{\"prompt\": \"x\", \"n_predict\": 1, \"n_probs\": 5}"
```

Очікується: у першому `<think>` розбитий на звичайні токени, а не один спецтокен; у другому продовження тексту;
третій на Qwen4 поки дає 400 про `strata-poly` (до шару B).
