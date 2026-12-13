"""Offline checks for persistent dental retrieval and report presentation."""
import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import main
from evaluation import evaluation_data, REPORT


class VectorKnowledgeTest(unittest.TestCase):
    def test_persistence_ranking_and_reindex(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'knowledge.json'
            dental = Path(tmp) / 'dental.json'
            path.write_text(json.dumps([{'id': 'uni', 'text': 'University'}]))
            dental.write_text(json.dumps([
                {'id': 'cavity', 'class': 'Cavity', 'text': 'Cavity', 'source': 'https://example.org/cavity'},
                {'id': 'implant', 'class': 'Implant', 'text': 'Implant'}]))
            def embed(texts):
                return [[1., 0.] if 'cavity' in t.lower() else [0., 1.] for t in texts]
            with patch.dict(os.environ, KNOWLEDGE_DB_PATH=str(Path(tmp) / 'kb.sqlite3')), patch.object(main, 'embed', side_effect=embed) as embeddings:
                source = main.knowledge_source(path, dental)
                self.assertEqual(len(source['chunks']), 3)
                embeddings.reset_mock()
                reloaded = main.knowledge_source(path, dental)
                embeddings.assert_not_called()
                found = main.retrieve_knowledge(reloaded, 'cavity?', top_k=1)
                self.assertEqual(found[0]['loc'], 'Knowledge base, entry cavity')
                self.assertEqual(found[0]['href'], 'https://example.org/cavity')
                self.assertEqual(len(main.retrieve_knowledge(source, 'University', dental_only=True)), 2)
                with closing(sqlite3.connect(source['vector_db'])) as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM kb_chunks WHERE embedding IS NOT NULL').fetchone()[0], 3)
                dental.write_text('[{"id":"new","class":"Cavity","text":"New cavity"}]')
                updated = main.knowledge_source(path, dental)
                self.assertEqual(len(updated['chunks']), 2)
                dental.write_text('[{"text":"Changed cavity"}]')
                with patch.object(main, 'embed', side_effect=RuntimeError('offline')):
                    with self.assertRaises(RuntimeError):
                        main.knowledge_source(path, dental)
                self.assertEqual(main.retrieve_knowledge(updated, 'cavity')[0]['text'], 'New cavity')

    def test_xray_still_answers_when_dental_retrieval_fails(self):
        source = {'kind': 'xray', 'chunks': [
            {'loc': main.MODEL_LOC, 'href': None, 'text': 'Cavity: none detected'}]}
        for failing_step in ('knowledge_source', 'retrieve_knowledge'):
            with self.subTest(failing_step=failing_step), \
                    patch.object(main, 'knowledge_source', return_value={'vector_db': 'unused'}), \
                    patch.object(main, failing_step, side_effect=RuntimeError('offline')), \
                    patch.object(main, 'llm', return_value='No cavities detected.\nSOURCES: 1'), \
                    self.assertLogs('main', level='WARNING'):
                result = main.answer(source, 'What did the model find?')
            self.assertEqual(result['origin'], 'model')
            self.assertEqual(result['sources'][0]['label'], main.MODEL_LOC)

    def test_repeated_xray_questions_do_not_mutate_loaded_source(self):
        source = {'kind': 'xray', 'chunks': [
            {'loc': main.MODEL_LOC, 'href': None, 'text': 'Implant: 1 detected'}]}
        dental = {'loc': 'Knowledge base, entry dental-implant', 'href': None, 'text': 'Implant information.'}
        with patch.object(main, 'knowledge_source', return_value={'vector_db': 'unused'}), \
                patch.object(main, 'retrieve_knowledge', return_value=[dental]), \
                patch.object(main, 'llm', return_value='One implant.\nSOURCES: 1'):
            for _ in range(6):
                self.assertEqual(main.answer(source, 'What did the model find?')['origin'], 'model')
                self.assertEqual(len(source['chunks']), 1)

    def test_xray_uses_findings_and_dental_context(self):
        source = {'kind': 'xray', 'chunks': [{'loc': main.MODEL_LOC, 'href': None, 'text': 'Cavity: none detected'}]}
        dental = {'loc': 'Knowledge base, entry dental-cavity', 'href': 'https://example.org', 'text': 'A cavity is tooth decay.'}
        with patch.object(main, 'knowledge_source', return_value={'vector_db': 'unused'}), patch.object(main, 'retrieve_knowledge', return_value=[dental]) as retrieve, patch.object(main, 'llm', return_value='A cavity is tooth decay.\nSOURCES: 2') as llm:
            result = main.answer(source, 'What is a cavity?')
        self.assertIn('Cavity: none detected', llm.call_args.args[1])
        self.assertIn(dental['text'], llm.call_args.args[1])
        self.assertEqual(result['sources'][0]['href'], dental['href'])
        self.assertEqual(result['origin'], 'knowledge')
        retrieve.assert_called_once_with({'vector_db': 'unused'}, 'What is a cavity?', dental_only=True)


class EvaluationTest(unittest.TestCase):
    def test_values_match_predictions(self):
        data = evaluation_data()
        saved = json.loads(REPORT.read_text())
        for model, raw in zip(data['models'], saved['models'].values()):
            for cls, scores in model['classes'].items():
                rows = raw['predictions']
                tp = sum(cls in r['truth'] and cls in r['predicted'] for r in rows)
                fp = sum(cls not in r['truth'] and cls in r['predicted'] for r in rows)
                fn = sum(cls in r['truth'] and cls not in r['predicted'] for r in rows)
                self.assertAlmostEqual(scores['precision'], tp / (tp + fp) if tp + fp else 0)
                self.assertAlmostEqual(scores['recall'], tp / (tp + fn) if tp + fn else 0)
                self.assertAlmostEqual(scores['f1'], 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
                self.assertAlmostEqual(scores['accuracy'], 1-(fp+fn)/len(rows))
            self.assertAlmostEqual(model['overall']['f1'], raw['mean_f1'])
        self.assertEqual(data['images'], 73)

    def test_page_and_local_scripts(self):
        from app import app
        with app.test_client() as client:
            page = client.get('/evaluation')
            self.assertEqual(page.status_code, 200)
            self.assertIn(b'All metrics in one graph', page.data)
            self.assertIn(b'97.39', page.data)
            for url in ['/static/vendor/chart.umd.js', '/static/js/evaluation.js', '/static/css/evaluation.css']:
                response = client.get(url)
                self.assertEqual(response.status_code, 200)
                response.close()


if __name__ == '__main__':
    unittest.main()
