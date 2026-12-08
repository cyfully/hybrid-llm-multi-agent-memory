import json
import unittest

from cases import PATH, make_cases
from experiment import metrics, run_case
from protocol import Calendar, expected, parse


class Stub:
    kind = 'fixture'

    def __init__(self, name, answers):
        self.name = name
        self.answers = iter(answers)

    def complete(self, prompt):
        return dict(text=json.dumps({'answer': next(self.answers), 'confidence': 0.95}),
                    usage={'input': 5, 'output': 3, 'cached': 0}, finish='fixture')


class ProtocolTests(unittest.TestCase):
    def test_dataset_has_fixed_12_by_16_inputs(self):
        cases = json.loads(PATH.read_text(encoding='utf-8'))
        self.assertEqual(cases, make_cases())
        self.assertEqual(len({case['id'] for case in cases}), 12)
        self.assertTrue(all(len(case['events']) == 16 for case in cases))
        self.assertEqual(sum('audit' in event for case in cases for event in case['events']), 60)

    def test_authoritative_updates(self):
        state = Calendar({2}, occupied={1: 'JA', 2: 'JA', 3: 'JB'})
        state.apply({'cancel': ['JA'], 'blackout': [3], 'grant': [4, 5], 'revoke': [2]})
        self.assertEqual(state.view(), {'grant': [4, 5], 'blackout': [3], 'occupied': {3: 'JB'}})
        event = {'job': 'JC', 'length': 2, 'preferences': [2, 3, 4], 'due': 5, 'restricted': True}
        self.assertEqual(expected(state, event), '4')
        self.assertEqual(state.issues(event, '3'), ['occupied', 'blackout', 'unauthorized'])

    def test_blind_review_with_failed_write_and_recovery(self):
        case = {'id': 'T', 'family': 'fixture', 'initial_grant': [], 'events': [
            {'job': 'JA', 'preferences': [1, 2], 'length': 1, 'due': 8, 'restricted': False, 'blackout': [1],
             'note': 'Draft says slot 1 is safe'},
            {'job': 'JB', 'preferences': [1, 3], 'length': 1, 'due': 8, 'restricted': False},
            {'audit': 2},
        ]}
        small = Stub('small-fixture', ['1', '1', 'JA'])
        large = Stub('gpt-6.2-sol', ['2', '1'])
        trace = run_case(case, 'hybrid', small, large)
        first, second, third = trace['steps']
        self.assertEqual(first['answer'], '2')
        self.assertEqual(first['after']['occupied'], {2: 'JA'})
        self.assertNotIn('Draft says', first['calls'][1]['prompt'])
        self.assertNotIn('"answer":"1"', first['calls'][1]['prompt'])
        self.assertTrue(second['rolled_back'])
        self.assertTrue(second['rejected_review'])
        self.assertEqual(second['before'], second['after'])
        self.assertEqual(third['answer'], 'JA')
        self.assertEqual(metrics([trace])['large_calls'], 2)
        self.assertFalse(trace['success'])

    def test_invalid_json_and_boolean_confidence(self):
        self.assertEqual(parse('no answer'), (None, 0.0))
        self.assertEqual(parse('{"answer":"2","confidence":true}'), (None, 0.0))
        self.assertEqual(parse('{"answer":"free","confidence":0.8}'), ('FREE', 0.8))


if __name__ == '__main__':
    unittest.main()
