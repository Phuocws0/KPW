"""CPU checks; no pretrained downloads, GPU, or assignment test data required."""
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

import absa_pipeline as base
import absa_advanced as advanced


def frame(n, prefix):
    rng = np.random.default_rng(17)
    y = (rng.random((n, 21)) > 0.6).astype(int).reshape(n, 7, 3)
    y[:, :, 0] |= y[:, :, 1] | y[:, :, 2]
    result = pd.DataFrame(y.reshape(n, 21), columns=base.LABELS)
    result.insert(0, 'clean', [f'{prefix} synthetic {i}' for i in range(n)])
    result.insert(0, 'text', result['clean'])
    result.insert(0, 'id', [f'{prefix}{i}' for i in range(n)])
    return result


def copy_scorer(directory):
    source = Path(__file__).resolve().parents[1] / 'Data_ABSA_forStudent/Data/score_absa.py'
    shutil.copy2(source, directory / 'score_absa.py')


def test_macro_f1_matches_instructor_and_preserves_mixed_polarity(tmp_path):
    copy_scorer(tmp_path)
    truth = frame(60, 'a')
    probabilities = np.random.default_rng(8).random((60, 21))
    prediction = base.binary_predictions(probabilities, np.linspace(.2, .8, 21))
    submitted = pd.DataFrame(prediction, columns=base.LABELS)
    submitted.insert(0, 'id', truth['id'])
    scorer = base.load_scorer(tmp_path / 'score_absa.py')
    expected = scorer.core_score(scorer.to_arrays(truth)[1], scorer.to_arrays(submitted)[1])
    assert base.main_f1(truth[base.LABELS], prediction) == pytest.approx(expected)
    assert base.binary_predictions(np.ones((1, 21))).sum() == 21
    p = np.zeros((1, 21)); p[0, 1:3] = .9
    assert base.binary_predictions(p)[0, :3].tolist() == [1, 1, 1]


def test_calibration_improves_low_confidence_label_and_leaves_rare_labels():
    truth = np.zeros((200, 21), dtype=int)
    truth[:80, 1] = 1
    truth[:3, 2] = 1
    p = np.full((200, 21), .1)
    p[:80, 1] = .4
    p[:3, 2] = .4
    thresholds, details = advanced.calibrate(truth, p)
    assert thresholds[1] == pytest.approx(.4)
    assert thresholds[2] == .5
    assert np.all(thresholds[::3] == .5)
    assert len(details) == 14
    assert base.main_f1(truth, base.binary_predictions(p, thresholds)) > base.main_f1(truth, base.binary_predictions(p))
    with pytest.raises(ValueError):
        advanced.calibrate(truth, p * np.nan)


def test_locks_detect_modified_data_or_config(tmp_path):
    a = frame(20, 'x')
    b = a.copy(); b.loc[0, 'clean'] += ' changed'
    assert advanced.signature(a) != advanced.signature(b)
    advanced.lock_json(tmp_path / 'run.json', {'seed': 42})
    advanced.lock_json(tmp_path / 'run.json', {'seed': 42})
    with pytest.raises(ValueError):
        advanced.lock_json(tmp_path / 'run.json', {'seed': 43})


def test_early_stopping_uses_only_an_internal_disjoint_split():
    outer_train = frame(200, 'train')
    fit, stop = advanced.split_for_stopping(outer_train, seed=42, patience=2)
    assert not set(fit['id']) & set(stop['id'])
    assert set(fit['id']) | set(stop['id']) == set(outer_train['id'])
    assert len(stop) == pytest.approx(30, abs=4)
    fit2, stop2 = advanced.split_for_stopping(outer_train, seed=42, patience=2)
    assert fit['id'].tolist() == fit2['id'].tolist()
    assert stop['id'].tolist() == stop2['id'].tolist()
    assert advanced.split_for_stopping(outer_train, 42, 0)[1] is None


class ConstantClassifier:
    def predict_proba(self, texts):
        return np.tile(np.linspace(.1, .9, 21), (len(texts), 1))


def test_cv_blend_selection_and_reproducible_export(tmp_path, monkeypatch):
    copy_scorer(tmp_path)
    dev, holdout = frame(180, 'dev'), frame(60, 'hold')
    fit_calls, prediction_calls = [], []
    monkeypatch.setattr(advanced, 'Segmenter', lambda config: None)

    def fake_fit(train, directory, config, segmenter):
        assert not set(train['id']) & set(holdout['id'])
        fit_calls.append(set(train['id']))
        base.dump_json(directory / 'fit_complete.json', {'training_seconds_this_session': 1.})

    def fake_predict(path, texts, config, segmenter=None):
        fold = int(path.parent.name.split('_')[1])
        # Every OOF row must be absent from the training rows of this model.
        split = json.loads((path.parent / 'split.json').read_text())
        train_text = set(dev.loc[dev['id'].isin(split['train_ids']), 'clean'])
        assert not train_text & set(texts)
        prediction_calls.append((str(path), len(texts)))
        return np.random.default_rng(fold).uniform(.1, .9, (len(texts), 21))

    monkeypatch.setattr(advanced, 'fit_fold', fake_fit)
    monkeypatch.setattr(advanced, 'predict_model', fake_predict)
    # Bootstrap scorer correctness is tested against the actual instructor code;
    # reduce replicates for this orchestration check only.
    original_load = base.load_scorer
    def fast_load(path):
        scorer = original_load(path)
        original_report = scorer.report
        scorer.report = lambda gt, sb, n_boot=1000: original_report(gt, sb, n_boot=10)
        return scorer
    monkeypatch.setattr(base, 'load_scorer', fast_load)
    config = dict(model_name='fake', seed=42, max_length=256)
    advanced.train_cv(dev, holdout, tmp_path, 'a', config)
    assert len(fit_calls) == 3 and len(prediction_calls) == 6
    advanced.train_cv(dev, holdout, tmp_path, 'a', config)
    assert len(fit_calls) == 3 and len(prediction_calls) == 6
    advanced.train_cv(dev, holdout, tmp_path, 'b', {**config, 'seed': 43})
    advanced.blend(dev, holdout, tmp_path, ['a', 'b'])
    manifest = json.loads((tmp_path / 'blend/manifest.json').read_text())
    assert len(manifest['members']) == 6
    assert sum(m['weight'] for m in manifest['members']) == pytest.approx(1.)
    with pytest.raises(ValueError):
        advanced.blend(dev.iloc[::-1], holdout, tmp_path, ['a', 'b'], name='wrong')
    with pytest.raises(ValueError):
        advanced.train_cv(dev, holdout, tmp_path, 'a', {**config, 'max_length': 128})

    p = ConstantClassifier().predict_proba(holdout['clean'])
    base.evaluate('tfidf', holdout, p, tmp_path, fast_load(tmp_path / 'score_absa.py'), 0., 0.)
    table = advanced.compare_and_select(tmp_path, ['a', 'b', 'blend'])
    assert len(table) == 7
    assert table.iloc[0]['ABSA_F1'] == table['ABSA_F1'].max()

    # Test BOTH inference branches using synthetic, non-assignment test text.
    test = pd.DataFrame({'id': [f'test{i}' for i in range(732)], 'text': ['synthetic'] * 732})
    test.to_csv(tmp_path / 'test_blind.csv', index=False)
    selected = json.loads((tmp_path / 'selected_advanced.json').read_text())
    monkeypatch.setattr(advanced, 'predict_model', lambda path, texts, config, segmenter=None:
                        ConstantClassifier().predict_proba(texts))
    selected.update(kind='transformer_ensemble', members=manifest['members'])
    base.dump_json(tmp_path / 'selected_advanced.json', selected)
    advanced.export_submission(tmp_path, tmp_path)
    first = (tmp_path / 'submission.csv').read_bytes()
    advanced.export_submission(tmp_path, tmp_path)
    assert first == (tmp_path / 'submission.csv').read_bytes()
    joblib.dump(ConstantClassifier(), tmp_path / 'tfidf_logistic.joblib')
    base.dump_json(tmp_path / 'selected_advanced.json', {
        'kind': 'tfidf', 'path': 'tfidf_logistic.joblib', 'thresholds': [.5] * 21})
    advanced.export_submission(tmp_path, tmp_path)
    sb = pd.read_csv(tmp_path / 'submission.csv')
    assert len(sb) == 732 and list(sb.columns) == ['id'] + base.LABELS
