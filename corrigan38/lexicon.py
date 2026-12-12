"""Phonemes to words (docs/MODEL.md, Speech to text). A trie of the task's word pronunciations
and a word bigram from its inputs steer a CTC beam search, so only the task's words come out."""

import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

BEAM = 32
# set by a sweep on held-out Piper sentences and real words: a lighter bigram lets short and
# rarely-alone words through
LM_WEIGHT = 0.5
WORD_BONUS = 0.5
# A word said alone is often rare at both sentence boundaries.
SINGLE_WEIGHT = 0.05
# Recover phones lost to blank. Require independent evidence before accepting a guess.
BLANK_PENALTY = 1.0
PHONE_WINDOW = 7.0
MIN_PEAK = 1.5
SINGLE_MARGIN = 0.1
# marks that change between speakers more than words do: stress, length, linking, punctuation
DROPPED = set("ˈˌːʲ.,!?;:-'\"()")


@dataclass
class Lexicon:
    classes: list[str]
    words: list[str]
    children: list[dict[int, int]]
    ends: list[list[int]]
    labels: list[int]
    bigram: dict
    unigram: np.ndarray


def phoneme_words(raw: str) -> list[list[str]]:
    """Piper's phoneme string as one list of phonemes per word, marks dropped."""
    kept = [c for c in unicodedata.normalize("NFD", raw) if unicodedata.category(c) != "Mn"]
    words = "".join(c for c in kept if c not in DROPPED).split()
    return [list(word) for word in words]


def targets(raw: str, classes: list[str]) -> list[int]:
    """CTC classes for a line: its phonemes run together, as espeak runs "on the" together.
    Empty when a phoneme is not a class, as one heard only in held-out lines is not."""
    index = {name: n for n, name in enumerate(classes)}
    phonemes = [phoneme for word in phoneme_words(raw) for phoneme in word]
    return [index[p] for p in phonemes] if all(p in index for p in phonemes) else []


def edits(expected: list, got: list) -> int:
    """Items substituted, dropped or added (the edit distance)."""
    row = list(range(len(got) + 1))
    for n, item in enumerate(expected, 1):
        previous, row[0] = row[0], n
        for m, other in enumerate(got, 1):
            change = previous + (item != other)
            previous, row[m] = row[m], min(row[m] + 1, row[m - 1] + 1, change)
    return row[-1]


def counts(sentences: list[list[str]], words: list[str]) -> dict:
    """Bigram counts with start (id V) and end (id V + 1) marks, as JSON lists."""
    index = {word: n for n, word in enumerate(words)}
    pairs: Counter = Counter()
    for sentence in sentences:
        if all(word in index for word in sentence):
            ids = [len(words), *(index[word] for word in sentence), len(words) + 1]
            pairs.update(zip(ids, ids[1:], strict=False))
    return {"bigrams": [[a, b, n] for (a, b), n in sorted(pairs.items())]}


def make(alone: dict[str, list[str]], lines: list[tuple[list[str], str]], sentences: list) -> dict:
    """lexicon.json. A word's pronunciations are each voice's for the word on its own and each
    one Piper used at least twice for it inside a line, within a third of the length of one of
    those in edits, as "to" is tə; `lines` pairs spoken words with phonemes."""
    variants: dict[str, Counter] = {word: Counter() for word in alone}
    for spoken, raw in lines:
        chunks = phoneme_words(raw)
        for word, chunk in zip(spoken, chunks, strict=False) if len(chunks) == len(spoken) else []:
            variants[word][tuple(chunk)] += 1
    pronunciations = {}
    for word, forms in alone.items():
        owns = [tuple(p for chunk in phoneme_words(raw) for p in chunk) for raw in forms]
        seen = [v for v, n in variants[word].most_common() if n >= 2 and near(owns, v)]
        found = [list(p) for p in dict.fromkeys([*owns, *seen]) if p]
        pronunciations.update({word: found} if found else {})
    heard = {p for _, raw in lines for chunk in phoneme_words(raw) for p in chunk}
    phonemes = heard | {p for found in pronunciations.values() for each in found for p in each}
    words = sorted(pronunciations)
    lexicon = {"classes": ["", *sorted(phonemes)], "words": words}
    return {**lexicon, "pronunciations": pronunciations, **counts(sentences, words)}


def near(owns: list[tuple], variant: tuple) -> bool:
    return any(edits(own, variant) <= max(1, len(own) // 3) for own in owns)


def build(saved: dict) -> Lexicon:
    """The trie and the Witten-Bell smoothed bigram from lexicon.json."""
    classes, words = saved["classes"], saved["words"]
    if classes[0] != "":
        raise ValueError("lexicon class 0 must be the CTC blank")
    index = {name: n for n, name in enumerate(classes)}
    children, ends, labels = [{}], [[]], [0]
    for word_id, word in enumerate(words):
        for pronunciation in saved["pronunciations"][word]:
            node = 0
            for phoneme in pronunciation:
                label = index[phoneme]
                if label not in children[node]:
                    children[node][label] = len(children)
                    children.append({})
                    ends.append([])
                    labels.append(label)
                node = children[node][label]
            if word_id not in ends[node]:
                ends[node].append(word_id)
    return Lexicon(classes, words, children, ends, labels, *language_model(saved, len(words)))


def language_model(saved: dict, V: int) -> tuple[dict, np.ndarray]:
    seen, followers, totals = Counter(), Counter(), Counter()
    for a, b, n in saved["bigrams"]:
        seen[b] += n
        followers[a] += 1
        totals[a] += n
    unigram = (np.array([seen[w] for w in range(V + 2)], float) + 1) / (sum(seen.values()) + V + 2)
    bigram = {}
    for a, b, n in saved["bigrams"]:
        bigram[a, b] = np.log((n + followers[a] * unigram[b]) / (totals[a] + followers[a]))
    backoff = {a: np.log(followers[a] / (totals[a] + followers[a])) for a in totals}
    return {"pairs": bigram, "backoff": backoff}, np.log(unigram)


def word_score(lexicon: Lexicon, previous: int, word: int) -> float:
    pairs, backoff = lexicon.bigram["pairs"], lexicon.bigram["backoff"]
    if (previous, word) in pairs:
        return pairs[previous, word]
    return backoff.get(previous, 0.0) + lexicon.unigram[word]


def merge(beams: dict, key: tuple, blank: float, voiced: float, lm: float) -> None:
    if key in beams:
        old_blank, old_voiced, _ = beams[key]
        blank = old_blank if blank == -np.inf else np.logaddexp(blank, old_blank)
        voiced = old_voiced if voiced == -np.inf else np.logaddexp(voiced, old_voiced)
    beams[key] = (blank, voiced, lm)


def committed(lexicon: Lexicon, words: tuple, node: int, lm: float) -> list[tuple]:
    """The hypothesis with each word that ends at this trie node added, scored by the bigram."""
    previous = words[-1] if words else len(lexicon.words)
    out = []
    for word in lexicon.ends[node] if node else []:
        score = LM_WEIGHT * word_score(lexicon, previous, word) + WORD_BONUS
        out.append(((*words, word), lm + score))
    return out


def extend(lexicon: Lexicon, beams: dict, frame: np.ndarray) -> dict:
    """One CTC step for every hypothesis (words, trie node). A phoneme goes on down the trie, or,
    where a word ends, starts the next word from the root."""
    silence = frame[0] - BLANK_PENALTY
    cutoff = max(silence, frame[1:].max()) - PHONE_WINDOW
    likely = [int(c) for c in np.flatnonzero(frame > cutoff) if c]
    roots = lexicon.children[0]
    grown: dict = {}
    for (words, node), (blank, voiced, lm) in beams.items():
        total = np.logaddexp(blank, voiced)
        last = lexicon.labels[node]
        repeat = voiced + frame[last] if last else -np.inf
        merge(grown, (words, node), total + silence, repeat, lm)
        endings = committed(lexicon, words, node, lm) if likely else []
        for c in likely:
            spoken = (blank if c == last else total) + frame[c]
            if c in lexicon.children[node]:
                merge(grown, (words, lexicon.children[node][c]), -np.inf, spoken, lm)
            for done, score in endings if c in roots else []:
                merge(grown, (done, roots[c]), -np.inf, spoken, score)
    ranked = sorted(grown.items(), key=lambda item: -np.logaddexp(*item[1][:2]) - item[1][2])
    return dict(ranked[:BEAM])


def decode(lexicon: Lexicon, log_probs: np.ndarray) -> list[str]:
    """Decode [steps][classes] without changing stored probabilities or boosting noise."""
    if not len(log_probs) or log_probs.shape[1] < 2:
        return []
    if (log_probs[:, 1:].max(1) - log_probs[:, 0]).max() < MIN_PEAK:
        return []
    beams: dict = {((), 0): (0.0, -np.inf, 0.0)}
    for frame in log_probs:
        beams = extend(lexicon, beams, frame)
    end = len(lexicon.words) + 1
    finished = []
    for (words, node), (blank, voiced, lm) in beams.items():
        for done, score in committed(lexicon, words, node, lm) or (
            [(words, lm)] if not node else []
        ):
            last = done[-1] if done else end - 1
            closing = LM_WEIGHT * word_score(lexicon, last, end)
            finished.append((np.logaddexp(blank, voiced) + score + closing, done))
    if not max(finished, default=(0.0, ()))[1]:
        return []
    ranked = [rescore(lexicon, score, words) for score, words in finished]
    score, best = max(ranked)
    # Multiple pronunciations of the same word are not competitors.
    if len(best) == 1 and any(w != best and s > score - SINGLE_MARGIN for s, w in ranked):
        return []
    return [lexicon.words[word] for word in best]


def rescore(lexicon: Lexicon, score: float, words: tuple) -> tuple:
    if len(words) == 1:
        start = len(lexicon.words)
        prior = word_score(lexicon, start, words[0]) + word_score(lexicon, words[0], start + 1)
        score += (SINGLE_WEIGHT - 1) * LM_WEIGHT * prior
    return score, words
