"""CPU-only regression tests for retrieval_common refinements.

Run: python -m unittest test_shared_refinements -v
"""
import argparse
import csv
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pipeline_common as pipeline
import retrieval_common as retrieval


def parse(*flags):
    parser = argparse.ArgumentParser()
    retrieval.add_benchmark_arguments(parser)
    args = parser.parse_args(flags)
    retrieval.validate_benchmark_args(parser, args)
    return args


def row(base, condition="a", exact=True, precision=1.0, recall=1.0, status="ok", error=None, artifacts=None,
        latency=None, source=None, tokens=(10, 2), example=None):
    metrics = None if status == "input_error" else {
        "exact_match": exact, "strict_match": exact, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "predicted_count": 1, "gold_count": 1, "duplicate_count": 0, "invalid_ids": []}
    return {"result_key": f"{example or base}::{condition}", "example_id": example or base, "base_id": base,
            "domain": "edgar", "difficulty": 1, "template_id": "t", "context_size": 6, "split": "test",
            "method": "m", "condition": condition, "model": "Qwen/Qwen3.5-4B", "revision": "main",
            "temperature": 0.0, "seed": 42, "status": status, "error": error,
            "output_error_kind": retrieval.classify_output_error(error) if status == "invalid_output" else None,
            "invalid_json": status == "invalid_output" and retrieval.classify_output_error(error) == "invalid_json",
            "llm_output_text": '["e1"]', "raw_model_output_text": 'x</think>["e1"]', "metrics": metrics,
            "artifacts": artifacts or {}, "tokens": {"input": tokens[0], "output": tokens[1]},
            "timing": {"engine_latency_seconds": latency, "latency_source": source, "postprocessing_seconds": 0.0}}


class ModelSelectionTests(unittest.TestCase):
    def test_labels_and_ids_resolve(self):
        for label, model in retrieval.MODEL_NAMES.items():
            with self.subTest(label=label):
                self.assertEqual(parse('--model', label).model, model)
                self.assertEqual(parse('--model', model).model, model)
        self.assertEqual(retrieval.resolve_model_name('qwen3.5 (9b)'), 'Qwen/Qwen3.5-9B')
        self.assertEqual(retrieval.MODEL_NAMES['Gemma 4 (12B)'], 'google/gemma-4-12B-it')
        self.assertTrue(all(m.endswith(('-it', '-instruct')) or m.startswith('Qwen/') or m == 'microsoft/phi-4'
                            for m in retrieval.MODEL_NAMES.values()))
        self.assertEqual(retrieval.MODEL_NAMES['Phi 4 (14B)'], 'microsoft/phi-4')

    def test_pinned_revision_only_for_its_model(self):
        self.assertEqual(parse().revision, retrieval.DEFAULT_REVISION)
        self.assertEqual(parse('--model', 'Qwen3.5 (4B)').revision, retrieval.DEFAULT_REVISION)
        for label in ('Gemma 4 (E4B)', 'Qwen3.5 (27B)', 'Phi 4-mini (3.8B)', 'another/model'):
            self.assertEqual(parse('--model', label).revision, 'main')
        self.assertEqual(parse('--model', 'Phi 4 (14B)', '--revision', 'abc').revision, 'abc')

    def test_split_seed_independent_of_generation_seed(self):
        self.assertEqual((parse().seed, parse().split_seed), (42, 42))
        args = parse('--seed', '7')
        self.assertEqual((args.seed, args.split_seed), (7, 42))
        self.assertEqual(parse('--split-seed', '5').split_seed, 5)
        self.assertFalse(any('Missing engine metrics stay null' in line for line in retrieval.LIMITATIONS))
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'b.parquet'
            rows = retrieval.synthetic_examples('edgar')
            for item in rows:
                item.pop('split')
            pipeline._write_parquet_temporary(path, pipeline.BENCHMARK_CODEC, rows).replace(path)
            target = pipeline.metadata_path_for(path)
            pipeline._stage_metadata(target, {'benchmark': {
                'format_version': pipeline.PARQUET_FORMAT, 'kind': 'benchmark', 'schema': pipeline.BENCHMARK_SCHEMA,
                'domain': 'edgar', 'evidence_schema': pipeline.EVIDENCE_SCHEMAS['edgar'], 'item_count': len(rows),
                'items_sha256': hashlib.sha256(b''.join(pipeline.canonical(r) + b'\n' for r in rows)).hexdigest()}}
            ).replace(target)
            log = logging.getLogger('test')
            first = retrieval.load_benchmark(path, 'all', 1, 42, log)
            again = retrieval.load_benchmark(path, 'all', 1, 42, log)
            self.assertEqual([e['example_id'] for e in first.examples], [e['example_id'] for e in again.examples])
            self.assertEqual(first.selection['split_seed'], 42)
            # run_benchmark selects with split_seed, not the generation seed, and fingerprints both
            seen = {}
            def fake_load(path_, split, per_level, seed, logger):
                seen['seed'] = seed
                raise RuntimeError('stop')
            with mock.patch.object(retrieval, 'load_benchmark', side_effect=fake_load), \
                    mock.patch.object(retrieval, 'setup_logging'):
                args = parse('--input', str(path), '--seed', '7', '--split-seed', '3', '--run-dir', directory)
                with self.assertRaises(RuntimeError):
                    retrieval.run_benchmark(SimpleNamespace(name='m'), args, log)
            self.assertEqual(seen['seed'], 3)

    def test_new_defaults_and_validation(self):
        args = parse()
        self.assertEqual(args.input, pipeline.ARTIFACTS_DIR / 'benchmarks' / 'edgar.filtered10.parquet')
        self.assertEqual((args.confidence_level, args.bootstrap_samples, args.latency_mode), (0.95, 1000, 'auto'))
        self.assertIsNone(args.input_cost_per_million)
        for flags in (('--confidence-level', '1'), ('--bootstrap-samples', '-1'), ('--compute-cost-per-hour', '-2')):
            with self.subTest(flags=flags), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                parse(*flags)

    def test_default_run_dirs_do_not_collide(self):
        dirs = {retrieval.default_run_dir(Path('/x/edgar.parquet'), 'llm', parse(*flags)) for flags in (
            (), ('--temperature', '0.7'), ('--seed', '7'), ('--model', 'Phi 4 (14B)'),
            ('--model', 'Phi 4 (14B)', '--temperature', '0.7'))}
        self.assertEqual(len(dirs), 5)
        leaf = retrieval.default_run_dir(Path('/x/edgar.parquet'), 'llm', parse('--temperature', '0.3')).name
        self.assertEqual(leaf, 'all_Qwen__Qwen3.5-4B_t0.3_s42')


class MetricsTests(unittest.TestCase):
    def test_cluster_bootstrap_bounds_and_failures(self):
        rows = [row(f'b{i}', example=f'b{i}_{v}', exact=(i % 2 == 0)) for i in range(20) for v in range(3)]
        rows += [row('b_fail', status='invalid_output', exact=False, precision=0.0, recall=0.0,
                     error={'type': 'JSONDecodeError', 'message': 'x'})]
        result = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=500, seed=1))
        self.assertAlmostEqual(result['accuracy'], 30 / 61)
        self.assertEqual(result['bootstrap_clusters'], 21)
        for name in retrieval.CI_METRICS:
            self.assertLessEqual(result[f'{name}_lower'], result[name])
            self.assertGreaterEqual(result[f'{name}_upper'], result[name])
            self.assertLess(result[f'{name}_upper'] - result[f'{name}_lower'], 1)
        again = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=500, seed=1))
        self.assertEqual(result['accuracy_lower'], again['accuracy_lower'])

    def test_clustering_widens_interval_for_correlated_variants(self):
        clustered = [row(f'b{i}', example=f'b{i}_{v}', exact=i < 5) for i in range(10) for v in range(10)]
        independent = [row(f'u{i}', exact=i < 50) for i in range(100)]
        options = retrieval.ReportOptions(bootstrap_samples=2000, seed=3)
        wide = retrieval.cluster_bootstrap_ci(clustered, 0.95, 2000, 3)['accuracy']
        narrow = retrieval.cluster_bootstrap_ci(independent, 0.95, 2000, 3)['accuracy']
        self.assertGreater(wide[1] - wide[0], narrow[1] - narrow[0])
        self.assertIsNotNone(retrieval.aggregate(clustered, options)['accuracy_lower'])

    def test_bootstrap_disabled_and_input_errors_excluded(self):
        rows = [row('b0'), row('b1', status='input_error')]
        result = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=0))
        self.assertEqual((result['scored'], result['accuracy'], result['accuracy_lower']), (1, 1.0, None))

    def test_error_kinds_and_rates(self):
        classify = retrieval.classify_output_error
        self.assertEqual(classify({'type': 'JSONDecodeError', 'message': 'Expecting value'}), 'invalid_json')
        self.assertEqual(classify({'type': 'ValueError', 'message': 'Duplicate JSON key: a'}), 'invalid_json')
        self.assertEqual(classify({'type': 'ValueError', 'message': 'Expected a JSON list of evidence_id strings'}),
                         'invalid_shape')
        self.assertEqual(classify({'type': 'ValueError', 'message': 'No completed final answer after reasoning'}),
                         'unfinished_reasoning')
        rows = [row('a'), row('b', status='invalid_output', error={'type': 'JSONDecodeError', 'message': 'x'}),
                row('c', status='invalid_output', error={'type': 'ValueError', 'message': 'Expected a JSON list'}),
                row('d', status='input_error')]
        result = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=0))
        self.assertEqual((result['invalid_json_count'], result['invalid_shape_count']), (1, 1))
        self.assertAlmostEqual(result['invalid_json_rate'], 1 / 3)

    def test_sql_aggregates(self):
        rows = [row('a', artifacts={'sql_outcome': 'valid_correct', 'sql_invalid_code': False, 'sql_executed': True}),
                row('b', artifacts={'sql_outcome': 'invalid_code', 'sql_invalid_code': True, 'sql_executed': False}),
                row('c', artifacts={'sql_outcome': 'execution_error', 'sql_invalid_code': False, 'sql_executed': True}),
                row('d')]
        result = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=0))
        self.assertEqual(result['sql_rows'], 3)
        self.assertEqual(result['sql_invalid_code_count'], 1)
        self.assertAlmostEqual(result['sql_executed_rate'], 2 / 3)
        self.assertEqual(result['sql_policy_rejected_count'], 0)
        self.assertIsNone(retrieval.aggregate([row('x')])['sql_invalid_code_count'])
        # overflow / unattempted rows never enter the SQL denominator
        extra = [row('d', status='context_overflow', artifacts={'sql_outcome': None, 'sql_attempted': False}),
                 row('e', status='generation_error', artifacts={'sql_outcome': 'invalid_code', 'sql_invalid_code': True,
                                                               'sql_attempted': False})]
        again = retrieval._sql_aggregates(rows + extra)
        self.assertEqual((again['sql_rows'], again['sql_invalid_code_count']), (3, 1))
        self.assertAlmostEqual(again['sql_invalid_code_rate'], 1 / 3)

    def test_sql_valid_incorrect_given_executed(self):
        rows = [row('a', artifacts={'sql_outcome': 'valid_correct', 'sql_executed': True, 'sql_attempted': True}),
                row('b', artifacts={'sql_outcome': 'valid_incorrect', 'sql_executed': True, 'sql_attempted': True}),
                row('c', artifacts={'sql_outcome': 'valid_incorrect', 'sql_executed': True, 'sql_attempted': True}),
                row('d', artifacts={'sql_outcome': 'invalid_code', 'sql_invalid_code': True, 'sql_executed': False}),
                row('e', artifacts={'sql_outcome': 'valid_incorrect', 'sql_executed': True, 'sql_attempted': False})]
        out = retrieval._sql_aggregates(rows)
        self.assertEqual(out['sql_rows'], 4)
        self.assertAlmostEqual(out['sql_valid_incorrect_rate'], 2 / 4)  # attempted denominator retained
        self.assertEqual(out['sql_valid_incorrect_given_executed_count'], 2)
        self.assertAlmostEqual(out['sql_valid_incorrect_given_executed_rate'], 2 / 3)
        none_executed = retrieval._sql_aggregates([rows[3]])
        self.assertEqual(none_executed['sql_valid_incorrect_given_executed_count'], 0)
        self.assertIsNone(none_executed['sql_valid_incorrect_given_executed_rate'])
        self.assertIsNone(retrieval._sql_aggregates([row('x')])['sql_valid_incorrect_given_executed_rate'])
        self.assertIn('sql_valid_incorrect_given_executed_rate', retrieval.SUMMARY_COLUMNS)

    def test_costs_unconfigured_are_none(self):
        self.assertEqual(retrieval.token_cost(1000, 10, None),
                         {'input_cost_usd': None, 'output_cost_usd': None, 'token_cost_usd': None})
        cost = retrieval.token_cost(2_000_000, 1_000_000, retrieval.ReportOptions(input_cost_per_million=1.0,
                                                                                 output_cost_per_million=3.0))
        self.assertEqual(cost, {'input_cost_usd': 2.0, 'output_cost_usd': 3.0, 'token_cost_usd': 5.0})
        summary = retrieval.summarize([row('a')], ('a',), [{'stage': 's', 'wall_seconds': 7200, 'returned': 1}],
                                      retrieval.ReportOptions(compute_cost_per_hour=2.5))
        self.assertEqual(summary['cost']['compute_cost_usd'], 5.0)
        self.assertEqual(summary['cost']['compute_cost_basis'], 'generation_only')
        self.assertIsNone(retrieval.summarize([row('a')], ('a',), [])['cost']['compute_cost_usd'])

    def test_paired_comparisons_any_number_of_conditions(self):
        conditions = ('c1', 'c2', 'c3', 'c4')
        rows = [row(f'b{i}', condition=c, exact=(i + n) % 2 == 0) for i in range(4) for n, c in enumerate(conditions)]
        summary = retrieval.summarize(rows, conditions, [], retrieval.ReportOptions(bootstrap_samples=0))
        self.assertEqual(len(summary['paired_comparisons']), 6)
        self.assertEqual(summary['paired_comparison'], summary['paired_comparisons'][0])
        legacy = retrieval.summarize(rows, ('c1', 'c2'), [])['paired_comparison']
        self.assertEqual(set(legacy), {'conditions', 'scored_pairs', 'both_correct', 'only_c1_correct',
                                       'only_c2_correct', 'both_wrong'})
        self.assertEqual(legacy['scored_pairs'], 4)
        self.assertIsNone(retrieval.summarize(rows, ('c1',), [])['paired_comparison'])


class LatencyTests(unittest.TestCase):
    def backend(self, metrics, *flags):
        args = parse('--model', 'another/model', '--revision', 'release', *flags)
        engine = mock.Mock()
        engine.get_tokenizer.return_value.apply_chat_template.return_value = [1, 2]

        def generate(prompts, params, use_tqdm=False):
            return [SimpleNamespace(prompt_token_ids=[1, 2], metrics=metrics,
                                    outputs=[SimpleNamespace(token_ids=[5], text='[]', finish_reason='stop')])
                    for _ in prompts]
        engine.generate.side_effect = generate
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_properties.return_value.total_memory = 2**30
        vllm = mock.Mock()
        vllm.LLM.return_value = engine
        hub = mock.Mock()
        hub.HfApi.return_value.model_info.return_value.sha = 'a' * 40
        with mock.patch.dict(sys.modules, {'torch': torch, 'vllm': vllm, 'huggingface_hub': hub}), \
                mock.patch.object(retrieval, '_version', return_value='test'):
            backend = retrieval.VLLMBackend(args, logging.getLogger('test'))
        return backend, engine, vllm

    def test_missing_metrics_fall_back_to_serial_timing(self):
        backend, engine, vllm = self.backend(None)
        self.assertFalse(vllm.LLM.call_args.kwargs['disable_log_stats'])
        self.assertEqual(backend.latency_mode, 'serial')
        self.assertFalse(backend.info['engine_request_metrics_available'])
        engine.generate.reset_mock()
        stages, info = backend.generate([[{'role': 'user', 'content': 'x'}]] * 3, 8)
        self.assertEqual(info['mode'], 'serial')
        self.assertEqual(engine.generate.call_count, 3)  # one request per call
        for stage in stages:
            self.assertEqual(stage['latency_source'], 'serial_wall_clock')
            self.assertIsInstance(stage['engine_latency_seconds'], float)
            self.assertGreaterEqual(stage['engine_latency_seconds'], 0.0)
            self.assertLess(stage['engine_latency_seconds'], info['wall_seconds'] + 1e-9)

    def test_auto_is_serial_even_when_warmup_has_metrics(self):
        state = {'metrics': SimpleNamespace(arrival_time=1.0, finished_time=3.5)}
        backend, engine, _ = self.backend(None)
        engine.generate.side_effect = lambda prompts, params, use_tqdm=False: [SimpleNamespace(
            prompt_token_ids=[1, 2], metrics=state['metrics'],
            outputs=[SimpleNamespace(token_ids=[5], text='[]', finish_reason='stop')]) for _ in prompts]
        self.assertEqual(backend.latency_mode, 'serial')
        state['metrics'] = None  # metrics disappear mid-run
        engine.generate.reset_mock()
        stages, info = backend.generate([[{'role': 'user', 'content': 'x'}]] * 3, 8)
        self.assertEqual(engine.generate.call_count, 3)  # each question generated exactly once
        for stage in stages:
            self.assertEqual(stage['status'], 'ok')
            self.assertEqual(stage['latency_source'], 'serial_wall_clock')
            self.assertIsNotNone(stage['engine_latency_seconds'])

    def test_engine_mode_batches_with_metrics(self):
        backend, engine, _ = self.backend(SimpleNamespace(arrival_time=1.0, finished_time=3.5), '--latency-mode', 'engine')
        self.assertEqual(backend.latency_mode, 'batched')
        engine.generate.reset_mock()
        stages, info = backend.generate([[{'role': 'user', 'content': 'x'}]] * 3, 8)
        self.assertEqual((info['mode'], engine.generate.call_count), ('batched', 1))
        self.assertEqual([stage['engine_latency_seconds'] for stage in stages], [2.5] * 3)
        self.assertEqual({stage['latency_source'] for stage in stages}, {'vllm_request_metrics'})

    def test_engine_mode_keeps_null_and_serial_mode_forced(self):
        backend, _, _ = self.backend(None, '--latency-mode', 'engine')
        stages, info = backend.generate([[{'role': 'user', 'content': 'x'}]] * 2, 8)
        self.assertEqual(info['mode'], 'batched')
        self.assertEqual([stage['engine_latency_seconds'] for stage in stages], [None, None])
        self.assertEqual({stage['latency_source'] for stage in stages}, {'engine_metrics_missing'})
        self.assertEqual(info['latency_missing'], 2)
        backend, _, _ = self.backend(SimpleNamespace(arrival_time=1.0, finished_time=2.0), '--latency-mode', 'serial')
        stages, info = backend.generate([[{'role': 'user', 'content': 'x'}]], 8)
        self.assertEqual((info['mode'], stages[0]['latency_source'], stages[0]['engine_latency_seconds']),
                         ('serial', 'vllm_request_metrics', 1.0))

    def test_latency_summary_counts_sources(self):
        rows = [row('a', latency=1.0, source='serial_wall_clock'), row('b', latency=3.0, source='serial_wall_clock'),
                row('c')]
        result = retrieval.aggregate(rows, retrieval.ReportOptions(bootstrap_samples=0))
        self.assertEqual(result['engine_latency_seconds_mean'], 2.0)
        self.assertEqual(result['engine_latency_seconds_p95'], 3.0)
        self.assertEqual(result['latency_sources'], {'serial_wall_clock': 2})


class ResultRowAndCsvTests(unittest.TestCase):
    def context(self):
        args = argparse.Namespace(model='microsoft/phi-4', revision='main', temperature=0.7, seed=9, thinking=False)
        benchmark = SimpleNamespace(domain='edgar', schema=pipeline.EVIDENCE_SCHEMAS['edgar'])
        method = SimpleNamespace(name='mcp')
        return SimpleNamespace(args=args, benchmark=benchmark, method=method, schema=benchmark.schema)

    def example(self):
        return retrieval.synthetic_examples('edgar')[0]

    def stage(self, raw):
        stage = retrieval.new_stage()
        stage.update(status='ok', invoked=True, raw_output=raw, input_tokens=5, output_tokens=2,
                     engine_latency_seconds=0.5, latency_source='serial_wall_clock')
        return stage

    def test_row_fields_and_text_overrides(self):
        example, context = self.example(), self.context()
        gold = example['golden_evidence_ids']
        result = retrieval.make_result(context, example, 'x', status='ok', error=None, predicted=gold,
                                       stages={'retriever': self.stage('t</think>' + json.dumps(gold))},
                                       artifacts={}, postprocessing_seconds=0.0)
        self.assertEqual((result['model'], result['temperature'], result['seed']), ('microsoft/phi-4', 0.7, 9))
        self.assertEqual(result['llm_output_text'], json.dumps(gold))
        self.assertEqual(result['raw_model_output_text'], 't</think>' + json.dumps(gold))
        self.assertEqual(result['timing']['latency_source'], 'serial_wall_clock')
        sql = retrieval.make_result(context, example, 'x', status='ok', error=None, predicted=[],
                                    stages={'retriever': self.stage('```sql\nSELECT 1\n```')},
                                    artifacts={'sql': 'SELECT 1'}, postprocessing_seconds=0.0)
        self.assertEqual(sql['llm_output_text'], 'SELECT 1')
        rag = retrieval.make_result(context, example, 'x', status='ok', error=None, predicted=[],
                                    stages={'retriever': self.stage('[]')},
                                    artifacts={'llm_output_text': 'evidence+similarity'}, postprocessing_seconds=0.0)
        self.assertEqual(rag['llm_output_text'], 'evidence+similarity')
        bad = retrieval.make_result(context, example, 'x', status='invalid_output',
                                    error={'stage': 'retriever', 'type': 'JSONDecodeError', 'message': 'x'},
                                    predicted=[], stages={'retriever': self.stage('[')}, artifacts={},
                                    postprocessing_seconds=0.0)
        self.assertTrue(bad['invalid_json'])
        self.assertEqual(bad['output_error_kind'], 'invalid_json')

    def test_csv_export(self):
        rows = [row('a', artifacts={'sql_outcome': 'valid_incorrect', 'sql_invalid_code': False, 'sql_executed': True}),
                row('b', status='input_error')]
        options = retrieval.ReportOptions(input_cost_per_million=1.0, output_cost_per_million=2.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            retrieval.write_csv(path, retrieval.CSV_COLUMNS, [retrieval.flat_result(r, options) for r in rows])
            with path.open(newline='', encoding='utf-8') as handle:
                records = list(csv.DictReader(handle))
            summary = retrieval.summarize(rows, ('a',), [], retrieval.ReportOptions(bootstrap_samples=50))
            spath = Path(directory) / 'summary.csv'
            retrieval.write_csv(spath, retrieval.SUMMARY_COLUMNS, summary['table'])
            with spath.open(newline='', encoding='utf-8') as handle:
                summary_records = list(csv.DictReader(handle))
        self.assertEqual(list(records[0]), retrieval.CSV_COLUMNS)
        self.assertEqual(records[0]['llm_output_text'], '["e1"]')
        self.assertEqual(records[0]['raw_model_output_text'], 'x</think>["e1"]')
        self.assertEqual((records[0]['model'], records[0]['temperature'], records[0]['seed']),
                         ('Qwen/Qwen3.5-4B', '0.0', '42'))
        self.assertEqual(records[0]['sql_outcome'], 'valid_incorrect')
        self.assertIn('sql_attempted', retrieval.CSV_COLUMNS)
        self.assertEqual(records[0]['sql_attempted'], '')
        flagged = retrieval.flat_result(row('c', artifacts={'sql_outcome': 'valid_correct', 'sql_attempted': True}))
        self.assertIs(flagged['sql_attempted'], True)
        self.assertEqual(float(records[0]['token_cost_usd']), 10 / 1e6 + 4 / 1e6)
        for name in retrieval.CI_METRICS:
            self.assertIn(f'{name}_lower', summary_records[0])
            self.assertIn(f'{name}_upper', summary_records[0])
        self.assertNotEqual(summary_records[0]['accuracy_lower'], '')
        self.assertEqual(list(summary_records[0])[:5], list(retrieval.RUN_IDENTITY))
        for record in summary_records:
            self.assertEqual((record['model'], record['temperature'], record['seed']), ('Qwen/Qwen3.5-4B', '0.0', '42'))
        explicit = retrieval.summarize(rows, ('a',), [], retrieval.ReportOptions(bootstrap_samples=0),
                                       {'model': 'm', 'revision': 'r', 'temperature': 0.5, 'seed': 7, 'split_seed': 3})
        self.assertTrue(all((r['model'], r['temperature'], r['seed'], r['split_seed']) == ('m', 0.5, 7, 3)
                            for r in explicit['table']))

    def test_fake_end_to_end_self_test(self):
        import run_llm_benchmark as llm
        with mock.patch.object(sys, 'argv', ['run_llm_benchmark.py', '--self-test']):
            self.assertEqual(llm.main(), 0)


class SessionTimingTests(unittest.TestCase):
    def test_totals_dedupe_and_split_noop(self):
        events = [{'session_id': 'a', 'wall_seconds': 10.0, 'pending_tasks': 4},
                  {'session_id': 'a', 'wall_seconds': 10.0, 'pending_tasks': 4},
                  {'session_id': 'b', 'wall_seconds': 5.0, 'pending_tasks': 1},
                  {'session_id': 'c', 'wall_seconds': 2.0, 'pending_tasks': 0},
                  {'session_id': 'd', 'wall_seconds': -1.0, 'pending_tasks': 2}]
        totals = retrieval.session_timing_totals(events)
        self.assertEqual(totals['session_wall_seconds'], 15.0)
        self.assertEqual(totals['noop_session_wall_seconds'], 2.0)
        self.assertEqual((totals['work_sessions'], totals['noop_sessions']), (3, 1))
        self.assertEqual(retrieval.session_timing_totals([])['session_wall_seconds'], 0.0)

    def test_fake_backend_run_and_resume_totals(self):
        import run_llm_benchmark as llm
        method = llm.METHOD
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'edgar.json'
            examples = retrieval.synthetic_examples('edgar')
            pipeline.write_envelope(path, 'benchmark', {'domain': 'edgar', 'complete': True,
                                                        'evidence_schema': pipeline.EVIDENCE_SCHEMAS['edgar']}, examples)
            parser = argparse.ArgumentParser()
            retrieval.add_benchmark_arguments(parser)
            method.add_arguments(parser)
            args = parser.parse_args(['--input', str(path), '--run-dir', str(root / 'run'), '--backend', 'fake',
                                      '--split', 'test', '--batch-size', '3', '--compute-cost-per-hour', '3600'])
            log = logging.getLogger('timing')
            with mock.patch.object(retrieval, 'setup_logging'):
                self.assertEqual(retrieval.run_benchmark(method, args, log), 0)
                first = json.loads((root / 'run' / 'run_metadata.json').read_text())
                args.resume = True
                self.assertEqual(retrieval.run_benchmark(method, args, log), 0)
                second = json.loads((root / 'run' / 'run_metadata.json').read_text())
            journal = [json.loads(line) for line in (root / 'run' / 'journal.jsonl').read_text().splitlines()]
            timings = [event['data'] for event in journal if event['type'] == 'session_timing']
            self.assertEqual(len(timings), 2)  # exactly one per session, no double counting
            self.assertEqual(len({t['session_id'] for t in timings}), 2)
            self.assertGreater(timings[0]['pending_tasks'], 0)
            self.assertEqual(timings[1]['pending_tasks'], 0)
            self.assertTrue(all(t['wall_seconds'] >= 0 for t in timings))
            self.assertGreaterEqual(first['session_wall_seconds'], 0.0)
            self.assertEqual(second['session_wall_seconds'], first['session_wall_seconds'])  # no-op resume excluded
            self.assertAlmostEqual(second['noop_session_wall_seconds'], timings[1]['wall_seconds'])
            self.assertGreaterEqual(first['session_wall_seconds'], first['cost']['generation_wall_seconds'])
            self.assertAlmostEqual(second['cost']['total_runtime_compute_cost_usd'], second['session_wall_seconds'])
            self.assertEqual(second['cost']['compute_cost_basis'], 'generation_only')
            self.assertIsNotNone(second['cost']['compute_cost_usd'])
            summary = json.loads((root / 'run' / 'summary.json').read_text())
            self.assertEqual(summary['cost']['session_wall_seconds'], second['session_wall_seconds'])
            import run_benchmark_matrix as matrix
            timing = matrix.run_timing(root / 'run')
            self.assertEqual(timing['source'], 'session_wall')
            self.assertEqual(timing['session_wall'], second['session_wall_seconds'])


class ThinkingPolicyTests(unittest.TestCase):
    def test_thinking_only_for_supported_models(self):
        self.assertTrue(parse('--thinking').thinking)
        self.assertTrue(parse('--model', 'Qwen3.5 (27B)', '--thinking').thinking)
        self.assertEqual(retrieval.thinking_policy('Qwen/Qwen3.5-9B'), 'qwen-think-tags')
        for label in ('Gemma 4 (12B)', 'Gemma 4 (E4B)', 'Phi 4 (14B)', 'other/model'):
            with self.subTest(label=label):
                self.assertIsNone(retrieval.thinking_policy(retrieval.resolve_model_name(label)))
                with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
                    parse('--model', label, '--thinking')
                self.assertFalse(parse('--model', label).thinking)


class RevisionAndRetryTests(unittest.TestCase):
    def journal(self, directory, runtime=None):
        journal = retrieval.Journal(Path(directory) / 'journal.jsonl', False)
        journal.append('header', {'fingerprint': 'f'})
        if runtime:
            journal.append('runtime', runtime)
        return journal

    def test_resume_rejects_moved_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = self.journal(directory, {'resolved_revision': 'a' * 40, 'requested_revision': 'main'})
            retrieval.check_resumed_revision(journal, {'resolved_revision': 'a' * 40})
            with self.assertRaisesRegex(retrieval.PipelineError, 'Resume rejected'):
                retrieval.check_resumed_revision(journal, {'resolved_revision': 'b' * 40, 'requested_revision': 'main'})
            # through RunContext.backend with a mocked vLLM backend (no network/GPU)
            fake = SimpleNamespace(info={'resolved_revision': 'b' * 40, 'requested_revision': 'main'})
            context = retrieval.RunContext(args=SimpleNamespace(backend='vllm', revision='main'), method=None,
                                           benchmark=None, journal=journal, logger=logging.getLogger('t'))
            self.assertEqual(context.resolved_revision(), 'a' * 40)
            with mock.patch.object(retrieval, 'VLLMBackend', return_value=fake):
                with self.assertRaisesRegex(retrieval.PipelineError, 'Resume rejected'):
                    context.backend()
            journal.close()

    def test_rows_record_resolved_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = self.journal(directory)
            fake = SimpleNamespace(info={'resolved_revision': 'c' * 40})
            args = SimpleNamespace(backend='vllm', revision='main', model='m', temperature=0.0, seed=1)
            context = retrieval.RunContext(args=args, method=SimpleNamespace(name='m'),
                                           benchmark=SimpleNamespace(schema={'id_field': 'id'}, domain='edgar'),
                                           journal=journal, logger=logging.getLogger('t'))
            with mock.patch.object(retrieval, 'VLLMBackend', return_value=fake):
                context.backend()
            result = retrieval.make_result(context, {'example_id': 'e', 'golden_evidence_ids': []}, 'a', status='ok',
                                           error=None, predicted=[], stages={}, artifacts={}, postprocessing_seconds=0.0)
            self.assertEqual((result['revision'], result['requested_revision']), ('c' * 40, 'main'))
            flat = retrieval.flat_result(result)
            self.assertEqual((flat['revision'], flat['requested_revision']), ('c' * 40, 'main'))
            journal.close()

    def test_generation_errors_final_unless_opt_in(self):
        self.assertFalse(parse().retry_generation_errors)
        with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
            parse('--retry-generation-errors')
        self.assertTrue(parse('--resume', '--retry-generation-errors').retry_generation_errors)
        with tempfile.TemporaryDirectory() as directory:
            journal = self.journal(directory)
            journal.append('stage', {'key': 'k', 'stage': 's', 'status': 'generation_error'})
            journal.append('stage', {'key': 'ok', 'stage': 's', 'status': 'ok'})
            backend = mock.Mock()
            backend.generate.return_value = ([{'status': 'ok'}], {})
            for retry, calls in ((False, 0), (True, 1)):
                context = retrieval.RunContext(args=SimpleNamespace(retry_generation_errors=retry), method=None,
                                               benchmark=None, journal=journal, logger=logging.getLogger('t'),
                                               _backend=backend)
                out = retrieval.run_stage(context, [('k', []), ('ok', [])], 's', 8)
                self.assertEqual(backend.generate.call_count, calls)
                self.assertTrue(out['ok']['cached'])
            journal.close()

    def test_summary_ci_scope_documented(self):
        summary = retrieval.summarize([row('a')], ('a',), [], retrieval.ReportOptions(confidence_level=0.9, bootstrap_samples=10))
        self.assertEqual(summary['confidence_interval']['level'], 0.9)
        self.assertIn('run_benchmark_matrix', summary['confidence_interval']['scope'])
        self.assertEqual(summary['table'][0]['confidence_level'], 0.9)


if __name__ == '__main__':
    unittest.main()
