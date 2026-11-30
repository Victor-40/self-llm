from collections import Counter

corpus = ["Привет", "мир", "Приветик", "мирный"]
# Разобьём каждое слово на символы и добавим специальный символ конца слова (</w>)
word_freqs = Counter(corpus)

print(f"{word_freqs=}")

vocab = {}
for word in word_freqs:
    # начальное разбиение на символы + символ конца слова
    vocab[word] = list(word) + ['</w>']

print("Начальный словарь подслов (каждое слово как список символов):")
for word, chars in vocab.items():
    print(f"{word}: {chars}")

def get_stats(vocab):
    pairs = Counter()
    for word, symbols in vocab.items():
        freq = word_freqs[word]
        for i in range(len(symbols)-1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    new_vocab = {}
    replacement = ''.join(pair)  # склеенная пара - новый символ
    for word, symbols in vocab.items():
        merged = []
        i = 0
        while i < len(symbols):
            # склеиваем только два соседних символа, которые точно совпадают с парой
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                merged.append(replacement)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        new_vocab[word] = merged
    return new_vocab

# Обучим несколько итераций BPE
num_merges = 10
for i in range(num_merges):
    stats = get_stats(vocab)
    if not stats:
        break
    most_frequent = max(stats, key=stats.get)
    print(f"Шаг {i+1}: объединяем пару {most_frequent}")
    vocab = merge_vocab(most_frequent, vocab)

print("\nИтоговое разбиение:")
for word, chars in vocab.items():
    print(f"{word}: {chars}")