"""Step 2, tokens -> vocabulary: byte-pair encoding.

Repeatedly replace the most frequent pair of neighbouring tokens by a new token. Every token stands
for a sequence of k-means codes, so the merged tokens are frequent action sequences of the
demonstrations.
"""
import heapq
from collections import defaultdict

SEPARATOR = -1  # stands between two pieces; no token crosses it


def learn_vocabulary(stream, codes, merges, max_length, min_count):
    """Return the code sequence of every token; tokens from `codes` on are in merge order.

    stream: k-means codes of all pieces with a SEPARATOR after each piece. Pairs longer than
    max_length are not merged. Ties go to the smallest pair. Only pairs next to a merge are counted
    again, so the cost grows with the number of replaced pairs and not with merges * len(stream).
    """
    tokens = [int(code) for code in stream]
    before = list(range(-1, len(tokens) - 1))
    after = [*range(1, len(tokens)), -1]
    words = [(code,) for code in range(codes)]
    counts = defaultdict(int)
    places = defaultdict(list)  # positions at which a pair was seen; some may be outdated

    def pair_at(i):
        """The pair that starts at position i, or None if it cannot be merged."""
        j = after[i]
        if j < 0 or tokens[i] < 0 or tokens[j] < 0:
            return None
        pair = tokens[i], tokens[j]
        return pair if len(words[pair[0]]) + len(words[pair[1]]) <= max_length else None

    def count(i, change):
        pair = pair_at(i)
        if pair is not None:
            counts[pair] += change
            if change > 0:
                places[pair].append(i)
            heapq.heappush(queue, (-counts[pair], pair))

    for i in range(len(tokens)):
        pair = pair_at(i)
        if pair is not None:
            counts[pair] += 1
            places[pair].append(i)
    queue = [(-number, pair) for pair, number in counts.items()]
    heapq.heapify(queue)

    while queue and len(words) < codes + merges:
        negative, pair = heapq.heappop(queue)
        if counts[pair] != -negative:
            continue  # outdated entry; the current count has its own entry
        if -negative < min_count:
            break
        merged = len(words)
        words.append(words[pair[0]] + words[pair[1]])
        for i in sorted(set(places.pop(pair))):
            j = after[i]
            if j < 0 or (tokens[i], tokens[j]) != pair:
                continue
            left, right = before[i], after[j]
            if left >= 0:
                count(left, -1)
            counts[pair] -= 1
            if right >= 0:
                count(j, -1)
            tokens[i], tokens[j], after[i] = merged, SEPARATOR, right
            if right >= 0:
                before[right] = i
                count(i, 1)
            if left >= 0:
                count(left, 1)
    return words
