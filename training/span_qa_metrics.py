"""Score extractive QA and tune the abstention threshold on validation only."""
from collections import Counter
import re

from training.dataset import normalized


def answer_tokens(text):
    return re.findall(r'\w+(?:[,.]\d+)*|[^\s\w]', normalized(text))


def similarity(answer, gold):
    exact = normalized(answer) == normalized(gold)
    predicted, expected = answer_tokens(answer), answer_tokens(gold)
    shared = sum((Counter(predicted) & Counter(expected)).values())
    return int(exact), 2 * shared / (len(predicted) + len(expected)) if shared else 0.0


def calibrate(rows, predictions):
    if not rows or any(row['split'] != 'validation' for row in rows):
        raise ValueError('Calibration requires only validation rows.')
    positive_count = sum(row['answerable'] for row in rows)
    negative_count = len(rows) - positive_count
    if not positive_count or not negative_count:
        raise ValueError('Calibration requires both classes.')
    best = (0.5, 0, 0.0, float('inf'))
    exact_and_f1, wrong, true_negative = 0.0, 0, negative_count
    ordered = sorted(zip(rows, predictions), key=lambda item: -item[1]['score'])
    for i, (row, prediction) in enumerate(ordered):
        if row['answerable']:
            exact, f1 = similarity(prediction['span']['text'], row['answer_span']['text'])
            exact_and_f1 += (exact + f1) / 2
        else:
            true_negative -= 1
        wrong += int(prediction['span'] != row['answer_span'])
        threshold = prediction['score']
        if i + 1 < len(ordered) and ordered[i + 1][1]['score'] == threshold:
            continue
        result = ((exact_and_f1 / positive_count + true_negative / negative_count) / 2,
                  -wrong, exact_and_f1, threshold)
        best = max(best, result)
    return (best[-1] if best[-1] != float('inf') else max(item['score'] for item in predictions) + 1), best[0]


def summarize(cases):
    positives = sum(case['gold'] is not None for case in cases)
    missing = len(cases) - positives
    exact = all_exact = abstentions = unsupported = asserted = source_exact = 0
    f1 = all_f1 = 0.
    for case in cases:
        gold, answer = case['gold'], case['answer']
        if answer is not None:
            asserted += 1
            unsupported += int(not case['supported'])
        if gold is None:
            abstentions += int(answer is None)
            all_exact += int(answer is None)
            all_f1 += int(answer is None)
        elif answer is not None:
            em, token_f1 = similarity(answer, gold)
            exact += em
            all_exact += em
            f1 += token_f1
            all_f1 += token_f1
            source_exact += int(case.get('source_exact', False))
    return dict(cases=len(cases), answerable=positives, unanswerable=missing,
                exact_match_count=exact, exact_match=exact / max(1, positives),
                token_f1=f1 / max(1, positives), all_example_exact_match=all_exact / max(1, len(cases)),
                all_example_token_f1=all_f1 / max(1, len(cases)),
                correct_abstentions=abstentions, abstention_accuracy=abstentions / max(1, missing),
                assertions=asserted, unsupported_answers=unsupported, exact_source_spans=source_exact)
