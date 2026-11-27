import json

import pytest

import absa_pipeline as base
import absa_advanced as advanced


def test_warmup_uses_integer_optimizer_updates_with_partial_batches():
    config = {'batch_size': 4, 'gradient_accumulation_steps': 4, 'epochs': 4}
    assert base.training_warmup_steps(2500, config) == 63
    assert base.training_warmup_steps(17, config) == 1
    assert isinstance(base.training_warmup_steps(2500, config), int)


def test_known_failed_run_gets_new_source_lock_and_preserves_other_settings(tmp_path):
    runtime = {'source_sha256': advanced._PRE_WARMUP_FIX, 'packages': {'transformers': '5.22.1'}}
    run = {'code_hash': advanced._PRE_WARMUP_COMBINED, 'config': {'seed': 42}, 'dev_hash': 'unchanged'}
    base.dump_json(tmp_path / 'runtime_lock.json', runtime)
    base.dump_json(tmp_path / 'base256_pyvi/run.json', run)
    advanced.refresh_unstarted_source_locks(tmp_path)
    updated = json.loads((tmp_path / 'base256_pyvi/run.json').read_text())
    assert updated['code_hash'] != run['code_hash']
    assert updated['config'] == run['config'] and updated['dev_hash'] == run['dev_hash']
    assert json.loads((tmp_path / 'before_warmup_fix/runtime_lock.json').read_text()) == runtime
    advanced.refresh_unstarted_source_locks(tmp_path)  # safe to repeat


@pytest.mark.parametrize('artifact', ['base256_pyvi/fold_0/fit_complete.json',
                                    'base256_pyvi/fold_0/checkpoints/checkpoint-20'])
def test_source_fix_cannot_relabel_a_run_that_trained(tmp_path, artifact):
    base.dump_json(tmp_path / 'runtime_lock.json', {'source_sha256': advanced._PRE_WARMUP_FIX})
    path = tmp_path / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    original = (tmp_path / 'runtime_lock.json').read_bytes()
    with pytest.raises(ValueError, match='already has trained'):
        advanced.refresh_unstarted_source_locks(tmp_path)
    assert (tmp_path / 'runtime_lock.json').read_bytes() == original
