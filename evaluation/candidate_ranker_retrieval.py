"""Measure ranker candidate recall after BM25 on frozen human validation passages."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from backend.app.review import lexical_question
from backend.app.search.bm25 import rank_passages
from evaluation.lexical_span_probe import lexical
from evaluation.span_rank_diagnosis import collect, comparison
from training.candidate_ranker import CandidateRanker, encode, evaluate, predict
from training.span_learning_probe import development
from training.train_bpe_qa import load_bpe_model
from training.train_span_qa import get_device


def validation_retrieval(rows, idf):
    passages = defaultdict(dict)
    for row in rows:
        group = passages[row['document_group']]
        group.setdefault(row['passage'], len(group) + 1)
    prepared = []
    for row in rows:
        chunks = [(index, text) for text, index in passages[row['document_group']].items()]
        ranked = rank_passages(lexical_question(row['question']), chunks)
        pieces = []
        for _, _, text in ranked[:3]:
            original = text == row['passage']
            pieces.append(dict(row, passage=text, answer_span=row['answer_span'] if original else None,
                               alternatives=row['alternatives'] if original else [],
                               answerable=row['answerable'] and original))
        prepared.append(encode(pieces, idf))
    return prepared


def select_retrieved(groups, guesses, origins):
    results = []
    index = 0
    for group, original in zip(groups, origins):
        if group:
            winner = max(range(len(group)), key=lambda offset: guesses[index + offset]['score'])
            prediction = guesses[index + winner]
            if group[winner].row['passage'] != original['passage']:
                # A matching string in another passage has no annotated source offsets for this case.
                prediction = dict(prediction, span=dict(prediction['span'], start=-1, end=-1))
            results.append(prediction)
        else:
            empty = dict(score=-1e6, span=dict(text='', start=-1, end=-1))
            if guesses and 'answerability_logit' in guesses[0]:
                empty['answerability_logit'] = -1e6
            results.append(empty)
        index += len(group)
    return results


def run(args):
    device = get_device(args.device, 4)
    _, calibration, held, hashes = development(args.dataset)
    phase = json.loads((args.ranker.parent / 'report.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(args.ranker, weights_only=True, map_location=device)
    transformer, bpe, original = load_bpe_model(args.transformer, device)
    if any(state['split_sha256'] != hashes for state in (checkpoint, original)) or phase['split_sha256'] != hashes:
        raise ValueError('Frozen human QA data differs from a checkpoint.')
    if checkpoint['epoch'] != phase['selected_epoch']:
        raise ValueError('The selected ranker checkpoint and training report disagree.')
    state = checkpoint['model']
    model = CandidateRanker(state['mean'], state['scale']).to(device)
    model.load_state_dict(state)
    held_groups = validation_retrieval(held, checkpoint['idf'])
    cal_groups = validation_retrieval(calibration, checkpoint['idf'])

    def score(groups, rows):
        flattened = [chunk for group in groups for chunk in group]
        learned, _, _ = predict(model, flattened, device)
        corrupt = [example.row for example in flattened]
        return {'learned': select_retrieved(groups, learned, rows),
                'lexical': select_retrieved(groups, [lexical(row) for row in corrupt], rows),
                'transformer': select_retrieved(groups, collect(transformer, bpe, corrupt, device), rows)}

    cal_guesses, held_guesses = score(cal_groups, calibration), score(held_groups, held)
    # All systems see identical BM25 passages. Passage numbers here identify pool entries, not PDF pages.
    report = dict(protocol='BM25 top 3 in the same article among frozen human validation passages. No PDFs.',
        cases=len(held), with_retrieval=sum(bool(group) for group in held_groups),
        answerable=sum(row['answerable'] for row in held),
        original_passage_retrieved=sum(any(piece.row['answerable'] for piece in group) for group in held_groups),
        gold_candidate_retrieved=sum(any(bool(piece.gold.any()) for piece in group) for group in held_groups),
        results={name: evaluate(calibration, cal_guesses[name], held, predictions)
                 for name, predictions in held_guesses.items()})
    supplied_threshold = phase['results']['learned']['threshold']
    report['supplied_threshold_applied_to_retrieval'] = comparison(held, held_guesses['learned'], supplied_threshold)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('ranker', type=Path)
    parser.add_argument('transformer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    run(parser.parse_args())
