from transformers import AutoTokenizer

# Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Читаем наш текст
with open("cat_story.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Токенизируем
encoder_text = tokenizer.encode(raw_text)

print(f"Всего токенов: {len(encoder_text)}")
print(f"Первые 20 токенов: {encoder_text[:20]}")


# Декодируем первые 5 токенов обратно в текст
first_tokens = encoder_text[:5]
decoded_tokens = tokenizer.decode(first_tokens)
print(f"Токены: {first_tokens}")
print(f"Текст: {decoded_tokens}")


# Определяем размер окна
window_context = 3


print("=" * 60)
print("Пары 'Вход → Цель' для обучения модели")
print("=" * 60)

# Генерируем пары "вход → цель" для обучения модели
for i in range(1, window_context + 1):
    # Определяем контекст и желаемый токен
    context = encoder_text[:i]
    # Показываем контекст
    desired = encoder_text[i]

    # Показываем и числа, и текст
    context_text = tokenizer.decode(context)
    # Показываем текст
    desired_text = tokenizer.decode([desired])

    # Показываем пары
    print(f"{context_text:40} → {desired_text}")
    # Показываем пары в числовом формате
    print(f"{str(context):40} → {desired}")