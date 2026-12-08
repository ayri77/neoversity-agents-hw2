# Шпаргалка структур даних

Згенеровано `scripts/data_shapes.py` 2026-12-08 зі справжніх об'єктів прогону на підроблених моделях. **Не редагувати вручну** — після змін у коді перезапустити:

```powershell
uv run python scripts/data_shapes.py
```

Скорочення: довгі рядки обрізано (`… (N символів)`), списки — до двох елементів, списки повідомлень — до восьми (`… ще N`), `<клас>` — тип об'єкта, `id: …` — є, але значення випадкове.

# Карта шляхів: звідки що дістати

Кожен вираз нижче скрипт **виконав** на справжньому об'єкті прогону; у колонці праворуч — що він повернув. Тип у підказці Cursor тут не допоможе: у `messages` лежать повідомлення різних класів, і лише в `AIMessage` є `tool_calls`. Якщо хочеш підказки ключів — анотуй змінну: `message: AIMessage = state["messages"][-1]`.


### Вузол агента (route, review, guard): `state` — AgentState

| вираз | що це | у прогоні |
|---|---|---|
| `state["messages"]` | уся розмова кроку: список повідомлень різних класів | `[{'<клас>': 'HumanMessage', 'content': 'що в автозапуску?', 'id': '…'}, {'<клас>': 'AIMess…` |
| `type(state["messages"][-1]).__name__` | останнє повідомлення — відповідь моделі | `'AIMessage'` |
| `state["messages"][-1].content` | текст відповіді (порожній, коли модель кличе інструменти) | `''` |
| `state["messages"][-1].tool_calls` | виклики інструментів: список словників | `[{'name': 'get_inventory', 'args': {'sections': ['startup']}, 'id': 'call_1', 'type': 'too…` |
| `state["messages"][-1].tool_calls[0]["name"]` | назва інструмента — рядок | `'get_inventory'` |
| `state["messages"][-1].tool_calls[0]["args"]` | аргументи — словник | `{'sections': ['startup']}` |
| `state["messages"][-1].tool_calls[0]["id"]` | id виклику: ToolMessage посилається на нього | `'call_1'` |
| `[c["name"] for c in state["messages"][-1].tool_calls]` | назви всіх викликів повідомлення | `['get_inventory']` |
| `state["messages"][-1].id is not None` | id самого повідомлення: за ним add_messages замінює | `True` |
| `state["steps"]` | скільки разів викликали модель | `1` |
| `state["stop_reason"]` | None — guard не зупиняв | `None` |

### Після кроку: `tool_message` — ToolMessage (відповідь інструмента)

| вираз | що це | у прогоні |
|---|---|---|
| `tool_message.tool_call_id` | на який виклик це відповідь | `'call_1'` |
| `tool_message.name` | який інструмент | `'get_inventory'` |
| `tool_message.content[:60]` | результат інструмента — РЯДОК з JSON, не словник | `'{"at": "2026-11-22T12:00:00+01:00", "snapshot_at": "2026-11-'` |
| `json.loads(tool_message.content)["sections"]["startup"][0]["name"]` | словник — після json.loads | `'OneDrive'` |

### План: `out` — PlanExecuteState після прогону

| вираз | що це | у прогоні |
|---|---|---|
| `out["past_steps"][0]["step"]` | текст виконаного кроку | `'Отримати список автозапуску'` |
| `out["past_steps"][0]["result"]["status"]` | статус відповіді виконавця на цей крок | `'answered'` |
| `out["past_steps"][0]["result"]["sources"][0]["tool"]` | який інструмент викликав виконавець | `'get_inventory'` |
| `out["response"]["answer"]` | фінальна відповідь користувачеві | `'В автозапуску 4 програми: OneDrive, SecurityHealth, Docker Desktop, Steam'` |
| `out["history"][-1]["query"]` | останнє питання в історії потоку | `'що в автозапуску?'` |

### Чекпойнтер: `snapshot = graph.get_state(run_config)`

| вираз | що це | у прогоні |
|---|---|---|
| `snapshot.next` | () — нічого не чекає | `()` |
| `snapshot.values["query"]` | стан — у .values, далі як словник | `'що в автозапуску?'` |

### Пауза HITL: `paused = graph.get_state(run_config)`, поки граф чекає людину

| вираз | що це | у прогоні |
|---|---|---|
| `paused.next` | вузол, що зупинився | `('review',)` |
| `paused.interrupts[0].value` | те, що review передав у interrupt() | `{'tool': 'disable_startup_item', 'args': {'name': 'Steam', 'reason': 'стартує з системою, …` |
| `paused.interrupts[0].value["args"]["name"]` | що саме пропонують вимкнути | `'Steam'` |

# Інструменти: що повертає .invoke(...)

## get_inventory

Записи секцій зі знімка, не пізнішого за `at`; дата, вік і застарілість знімка.

```python
{'at': '2026-11-22T12:00:00+01:00',
 'snapshot_at': '2026-11-22T03:00:00+01:00',
 'age_hours': 9.0,
 'stale': False,
 'sections': {'startup': [{'name': 'OneDrive',
                           'command': 'OneDrive.exe /background',
                           'enabled': True},
                          {'name': 'SecurityHealth',
                           'command': 'SecurityHealthSystray.exe',
                           'enabled': True},
                          '… ще 2']},
 'query': None,
 'messages': []}
```

Як дістати:

```python
for name, records in result["sections"].items():   # секція → список записів
    for record in records:
        record["name"], record["enabled"]
```

## compare_snapshots

По секціях — added / removed / changed; змінений запис — пара before/after.

```python
{'start': {'at': '2026-11-15T12:00:00+01:00',
           'snapshot_at': '2026-11-15T03:00:00+01:00',
           'age_hours': 9.0,
           'stale': False},
 'end': {'at': '2026-11-22T12:00:00+01:00',
         'snapshot_at': '2026-11-22T03:00:00+01:00',
         'age_hours': 9.0,
         'stale': False},
 'sections': {'startup': {'added': [], 'removed': [], 'changed': []},
              'software': {'added': [],
                           'removed': [],
                           'changed': [{'before': {'name': 'Google Chrome',
                                                   'version': '130.0.6723.70',
                                                   'publisher': 'Google'},
                                        'after': {'name': 'Google Chrome',
                                                  'version': '131.0.6778.86',
                                                  'publisher': 'Google'}}]}},
 'messages': []}
```

Як дістати:

```python
for section, diff in result["sections"].items():
    for record in diff["added"]: ...
    for pair in diff["changed"]:
        pair["before"], pair["after"]
```

## get_resource_metrics

Зведення по кожній метриці за період.

```python
{'start': '2026-11-21T00:00:00+01:00',
 'end': '2026-11-21T23:59:00+01:00',
 'metrics_count': 13,
 'messages': [],
 'last_sample_at': '2026-11-21T15:00:00+01:00',
 'cpu': {'usage_percent': {'min': 17.7, 'max': 84.8, 'avg': 73.55}},
 'ram': {'used_percent': {'min': 78.3, 'max': 87.4, 'avg': 83.52},
         'used_bytes': {'min': 26903675142, 'max': 30030411333, 'avg': 28695667650.31},
         'total_bytes': {'min': 34359738368, 'max': 34359738368, 'avg': 34359738368.0}}}
```

## search_knowledge

До KNOWLEDGE_TOP_K чанків від найближчого; distance — косинусна відстань, менше — ближче. (Тут ембединги підроблені: показано форму, не якість пошуку.)

```python
{'query': 'чи можна вимкнути Steam з автозапуску',
 'results': [{'source': '01-startup-basics',
              'title': 'Автозапуск: що це і як він впливає на систему',
              'text': 'Автозапуск: що це і як він впливає на систему\n'
                      '\n'
                      'Автозапуск — це програми, які Windows запускає сама під час вхо… (463 '
                      'символів)',
              'distance': 0.414},
             {'source': '03-high-ram',
              'title': "Високе навантаження на оперативну пам'ять (RAM)",
              'text': "Високе навантаження на оперативну пам'ять (RAM)\n"
                      '\n'
                      "Метрика ram.used_percent — частка зайнятої оперативної пам'ят… (477 "
                      'символів)',
              'distance': 0.488},
             '… ще 1']}
```

Як дістати:

```python
for hit in result["results"]:
    hit["source"], hit["distance"], hit["text"]
```

## disable_startup_item — status disabled

Виклик з name='Steam'.

```python
{'name': 'Steam',
 'status': 'disabled',
 'at': '2026-11-22T12:00:00+01:00',
 'messages': ['Елемент вимкнено: під час наступного входу в систему він не запуститься']}
```

## disable_startup_item — status not_found

Виклик з name='Notion'.

```python
{'name': 'Notion',
 'status': 'not_found',
 'at': '2026-11-22T12:00:00+01:00',
 'messages': ['Такого елемента в автозапуску немає: нічого не змінено'],
 'available': ['OneDrive', 'SecurityHealth', '… ще 2']}
```

## disable_startup_item — status protected

Виклик з name='SecurityHealth'.

```python
{'name': 'SecurityHealth',
 'status': 'protected',
 'at': '2026-11-22T12:00:00+01:00',
 'messages': ['Елемент захищений і не вимикається: нічого не змінено']}
```

# Агент-виконавець ДЗ №1 (підграф одного кроку)

## AgentState у вузлі route (і review)

Саме цей словник приходить параметром `state` у route після guard: модель щойно попросила інструмент.

```python
{'messages': [{'<клас>': 'HumanMessage', 'content': 'що в автозапуску?', 'id': '…'},
              {'<клас>': 'AIMessage',
               'content': '',
               'tool_calls': [{'name': 'get_inventory',
                               'args': {'sections': ['startup']},
                               'id': 'call_1',
                               'type': 'tool_call'}],
               'id': '…'}],
 'started_at': 482131.59,
 'steps': 1,
 'stop_reason': None,
 'response': None}
```

Як дістати:

```python
message = state["messages"][-1]          # останнє — AIMessage від моделі
for c in message.tool_calls:
    c["name"], c["args"], c["id"]
```

## graph.stream(..., stream_mode=["updates", "values"]) — перші порції

Кожна порція — пара (режим, дані). updates: {назва вузла: що він змінив}; values: увесь стан.

```python
[('values',
  {'messages': [{'<клас>': 'HumanMessage', 'content': 'що в автозапуску?', 'id': '…'}],
   'started_at': 482131.59,
   'steps': 0,
   'stop_reason': None,
   'response': None}),
 ('updates',
  {'agent': {'messages': [{'<клас>': 'AIMessage',
                           'content': '',
                           'tool_calls': [{'name': 'get_inventory',
                                           'args': {'sections': ['startup']},
                                           'id': 'call_1',
                                           'type': 'tool_call'}],
                           'id': '…'}],
             'steps': 1}})]
```

Як дістати:

```python
for mode, data in graph.stream(state, stream_mode=["updates", "values"]):
    if mode == "updates":
        [(node, update)] = data.items()   # рівно один вузол на порцію
```

## run_agent(...) — кінцевий стан агента

AgentState + events (вузли з часом) + error. messages — уся розмова кроку.

```python
{'messages': [{'<клас>': 'HumanMessage', 'content': 'що в автозапуску?', 'id': '…'},
              {'<клас>': 'AIMessage',
               'content': '',
               'tool_calls': [{'name': 'get_inventory',
                               'args': {'sections': ['startup']},
                               'id': 'call_1',
                               'type': 'tool_call'}],
               'id': '…'},
              {'<клас>': 'ToolMessage',
               'content': '{"at": "2026-11-22T12:00:00+01:00", "snapshot_at": '
                          '"2026-11-22T03:00:00+01:00", "age_hours": 9.0, "stale": fal… (491 '
                          'символів)',
               'tool_call_id': 'call_1',
               'name': 'get_inventory',
               'status': 'success',
               'id': '…'},
              {'<клас>': 'AIMessage',
               'content': 'В автозапуску 4 програми',
               'tool_calls': [],
               'id': '…'},
              {'<клас>': 'AIMessage',
               'content': 'В автозапуску 4 програми',
               'tool_calls': [],
               'id': '…'}],
 'started_at': 482131.61,
 'steps': 2,
 'stop_reason': None,
 'response': {'status': 'answered',
              'answer': 'В автозапуску 4 програми',
              'confidence': 0.9,
              'clarification_question': None,
              'sources': [{'tool': 'get_inventory',
                           'args': {'sections': ['startup']},
                           'result': '{"at": "2026-11-22T12:00:00+01:00", "snapshot_at": '
                                     '"2026-11-22T03:00:00+01:00", "age_hours": 9.0, "stale": fal… '
                                     '(491 символів)'}]},
 'events': [{'node': 'agent',
             'timestamp': '2026-12-08T21:31:14.892447+01:00',
             'duration_ms': 1,
             'messages': [{'<клас>': 'AIMessage',
                           'content': '',
                           'tool_calls': [{'name': 'get_inventory',
                                           'args': {'sections': ['startup']},
                                           'id': 'call_1',
                                           'type': 'tool_call'}],
                           'id': '…'}]},
            {'node': 'guard',
             'timestamp': '2026-12-08T21:31:14.892447+01:00',
             'duration_ms': 0,
             'messages': []},
            '… ще 4'],
 'error': None}
```

Як дістати:

```python
for m in out["messages"]:
    type(m).__name__          # HumanMessage / AIMessage / ToolMessage
    m.content
for c in out["messages"][1].tool_calls:   # виклики — у AIMessage
    c["name"], c["args"], c["id"]
out["response"]["sources"][0]["tool"]     # джерела відповіді
```

# Plan-and-Execute: стан графа і знімок чекпойнтера

## graph.invoke(new_question(...)) — PlanExecuteState після прогону

past_steps — по запису на виконаний крок; result — response агента-виконавця.

```python
{'query': 'що в автозапуску?',
 'goal': 'Показати автозапуск',
 'plan': [],
 'past_steps': [{'step': 'Отримати список автозапуску',
                 'result': {'status': 'answered',
                            'answer': 'В автозапуску 4 програми',
                            'confidence': 0.9,
                            'clarification_question': None,
                            'sources': [{'tool': 'get_inventory',
                                         'args': {'sections': ['startup']},
                                         'result': '{"at": "2026-11-22T12:00:00+01:00", '
                                                   '"snapshot_at": "2026-11-22T03:00:00+01:00", '
                                                   '"age_hours": 9.0, "stale": fal… (491 '
                                                   'символів)'}]},
                 'duration_s': 0.01}],
 'replans': 0,
 'stop_reason': None,
 'response': {'status': 'answered',
              'answer': 'В автозапуску 4 програми: OneDrive, SecurityHealth, Docker Desktop, Steam',
              'confidence': 0.9,
              'clarification_question': None,
              'sources': [{'tool': 'get_inventory',
                           'args': {'sections': ['startup']},
                           'result': '{"at": "2026-11-22T12:00:00+01:00", "snapshot_at": '
                                     '"2026-11-22T03:00:00+01:00", "age_hours": 9.0, "stale": fal… '
                                     '(491 символів)'}],
              'stop_reason': None},
 'history': [{'query': 'що в автозапуску?',
              'answer': 'В автозапуску 4 програми: OneDrive, SecurityHealth, Docker Desktop, '
                        'Steam'}]}
```

Як дістати:

```python
for ps in out["past_steps"]:
    ps["step"], ps["duration_s"]
    ps["result"]["status"], ps["result"]["answer"]
    for src in ps["result"]["sources"]:
        src["tool"], src["args"]
out["response"]["answer"]
for h in out["history"]:
    h["query"], h["answer"]
```

## graph.get_state(config) — StateSnapshot

Знімок чекпойнтера: стан і що далі. next порожній — прогін завершено.

```python
{'values': '… (стан, як вище)',
 'next': (),
 'config': {'configurable': {'thread_id': 'shapes',
                             'checkpoint_ns': '',
                             'checkpoint_id': '1f1f3465-080b-663a-8004-bb25027de596'}},
 'metadata': {'source': 'loop', 'step': 4, 'parents': {}},
 'created_at': '2026-12-08T20:31:14.906885+00:00',
 'parent_config': {'configurable': {'thread_id': 'shapes',
                                    'checkpoint_ns': '',
                                    'checkpoint_id': '1f1f3465-080a-6148-8003-79a59410b1d9'}},
 'tasks': (),
 'interrupts': ()}
```

Як дістати:

```python
snapshot = graph.get_state(run_config)
snapshot.values["query"]    # стан — атрибут .values, далі як словник
snapshot.next               # кортеж назв вузлів, () — нічого не чекає
snapshot.interrupts         # кортеж Interrupt, якщо граф на паузі
```

# HITL: пауза і рішення людини

## Порція stream у момент паузи

Пауза приходить як updates з ключем "__interrupt__" — це не вузол, і замість словника оновлення там кортеж Interrupt. Розбір update його має пропускати.

```python
[('updates',
  {'__interrupt__': ({'<клас>': 'Interrupt',
                      'value': {'tool': 'disable_startup_item',
                                'args': {'name': 'Steam',
                                         'reason': 'стартує з системою, а грають рідко'},
                                'id': 'call_1'},
                      'id': '…'},)})]
```

Як дістати:

```python
for mode, data in graph.stream(...):
    if mode == "updates" and "__interrupt__" in data:
        continue          # пауза, а не вузол
```

## StateSnapshot на паузі

next — вузол, що зупинився; interrupts — що показати людині (значення, передане в interrupt()).

```python
{'next': ('review',),
 'interrupts': ({'<клас>': 'Interrupt',
                 'value': {'tool': 'disable_startup_item',
                           'args': {'name': 'Steam',
                                    'reason': 'стартує з системою, а грають рідко'},
                           'id': 'call_1'},
                 'id': '…'},)}
```

Як дістати:

```python
for i in snapshot.interrupts:
    i.value["tool"], i.value["args"]["name"], i.value["args"]["reason"]
```

## Рішення людини — значення Command(resume=...)

Те, що поверне interrupt() у вузлі review після відновлення.

```python
{'approve': {'action': 'approve'},
 'edit': {'action': 'edit', 'args': {'name': 'Docker Desktop'}},
 'reject': {'action': 'reject', 'comment': 'Steam потрібен'}}
```

Як дістати:

```python
graph.invoke(Command(resume={"action": "approve"}), run_config)
```

## Повідомлення після edit

AIMessage замінено (той самий id): args виправлено, reason збережено; далі ToolMessage від tools.

```python
[{'<клас>': 'HumanMessage', 'content': 'вимкни Steam', 'id': '…'},
 {'<клас>': 'AIMessage',
  'content': '',
  'tool_calls': [{'name': 'disable_startup_item',
                  'args': {'name': 'Docker Desktop',
                           'reason': 'стартує з системою, а грають рідко'},
                  'id': 'call_1',
                  'type': 'tool_call'}],
  'id': '…'},
 {'<клас>': 'ToolMessage',
  'content': '{"name": "Docker Desktop", "status": "disabled", "at": "2026-11-22T12:00:00+01:00", '
             '"messages": ["Елемент вимк… (172 символів)',
  'tool_call_id': 'call_1',
  'name': 'disable_startup_item',
  'status': 'success',
  'id': '…'},
 {'<клас>': 'AIMessage', 'content': 'Steam вимкнено', 'tool_calls': [], 'id': '…'},
 {'<клас>': 'AIMessage', 'content': 'Готово', 'tool_calls': [], 'id': '…'}]
```

## Повідомлення після reject

Інструмент не виконувався: ToolMessage створив review, з коментарем людини; далі модель відповіла сама.

```python
[{'<клас>': 'HumanMessage', 'content': 'вимкни Steam', 'id': '…'},
 {'<клас>': 'AIMessage',
  'content': '',
  'tool_calls': [{'name': 'disable_startup_item',
                  'args': {'name': 'Steam', 'reason': 'стартує з системою, а грають рідко'},
                  'id': 'call_1',
                  'type': 'tool_call'}],
  'id': '…'},
 {'<клас>': 'ToolMessage',
  'content': 'Користувач відхилив дію. Steam потрібен',
  'tool_call_id': 'call_1',
  'name': 'disable_startup_item',
  'status': 'success',
  'id': '…'},
 {'<клас>': 'AIMessage', 'content': 'Добре, Steam не чіпаю', 'tool_calls': [], 'id': '…'},
 {'<клас>': 'AIMessage', 'content': 'Готово', 'tool_calls': [], 'id': '…'}]
```
