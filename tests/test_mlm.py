from array import array
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch is an optional local training dependency')
class MaskedLanguageModelTest(unittest.TestCase):
    def test_mask_labels_and_qa_transfer(self):
        from training.bpe_span import CONFIG
        from training.byte_bpe import FIRST_BYTE
        from training.mlm_qa_comparison import transfer
        from training.span_qa import SpanEncoder
        from training.train_mlm import MaskedEncoder, generator, mask_tokens

        ids = torch.arange(32).view(2, 16) + FIRST_BYTE
        inputs, labels = mask_tokens(ids, 300, generator(1))
        selected = labels != -100
        self.assertTrue(selected.any(dim=1).all())
        self.assertTrue(torch.equal(labels[selected], ids[selected]))
        self.assertTrue(torch.equal(inputs[~selected], ids[~selected]))

        mlm = MaskedEncoder(300, CONFIG)
        logits = mlm(inputs, selected)
        self.assertEqual(logits.shape, (int(selected.sum()), 300))
        torch.nn.functional.cross_entropy(logits, labels[selected]).backward()
        self.assertIsNotNone(mlm.backbone.words.weight.grad)

        qa = SpanEncoder(300, CONFIG)
        independent_head = qa.span.weight.detach().clone()
        transfer(qa, {'model': mlm.state_dict()})
        self.assertTrue(torch.equal(qa.span.weight, independent_head))
        self.assertTrue(torch.equal(qa.words.weight, mlm.backbone.words.weight))

    def test_interrupted_training_reproduces_weights(self):
        from training.extractive_dataset import digest
        from training.train_mlm import train_model

        with TemporaryDirectory() as directory:
            root = Path(directory)
            splits = {}
            for split, shift in (('train', 0), ('validation', 13)):
                path = root / f'{split}.u16'
                path.write_bytes(array('H', range(20 + shift, 148 + shift)).tobytes())
                splits[split] = {'blocks': 8, 'sha256': digest(path)}
            (root / 'manifest.json').write_text(json.dumps(dict(splits=splits, block_length=16, merges=[])), encoding='utf-8')
            settings = dict(corpus=root, batch=2, validation_blocks=4, save_every=2,
                            width=64, threads=1, device='cpu', rate=.001)
            train_model(SimpleNamespace(**settings, output=root / 'direct', steps=4, resume=False))
            train_model(SimpleNamespace(**settings, output=root / 'resumed', steps=2, resume=False))
            train_model(SimpleNamespace(**settings, output=root / 'resumed', steps=4, resume=True))
            direct, resumed = (torch.load(root / name / 'latest.pt', weights_only=True)
                               for name in ('direct', 'resumed'))
            self.assertEqual(resumed['tokens'], direct['tokens'])
            self.assertEqual(resumed['masked'], direct['masked'])
            self.assertEqual(resumed['curve'][-1]['validation'], direct['curve'][-1]['validation'])
            for name, value in direct['model'].items():
                self.assertTrue(torch.equal(value, resumed['model'][name]), name)
