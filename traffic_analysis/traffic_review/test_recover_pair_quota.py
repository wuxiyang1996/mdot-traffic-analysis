"""Guard against silent missing answers and discarded failed-request costs."""
import copy
import unittest

from .recover_pair_quota import pending_ids, merge_records, audit_journal


def row(key, attempt, error=None):
    result = {'pair_id': key, 'event_a': 'a'+key, 'event_b': 'b'+key,
              'prediction': None if error else 'same_unit', 'model_calls': 1, 'tool_calls': 2,
              'http_requests': 1, 'http_attempts': [{'attempt_id': attempt}], 'latency_s': 3.,
              'calls': [{'stage': 'proposal'}], 'evidence': []}
    if error:
        result['error'] = error
    return result


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [{'pair_id': k, 'event_a': 'a'+k, 'event_b': 'b'+k} for k in ('1', '2', '3')]
        self.original = [row('1', 'old-success'), row('2', 'old-failure', 'quota')]
        self.retry = [row('2', 'retry-success'), row('3', 'new-success')]

    def test_only_failed_and_missing_are_requested(self):
        self.assertEqual(pending_ids(['1', '2', '3'], self.original), ['2', '3'])

    def test_completed_rows_and_failed_execution_cost_are_preserved(self):
        before = copy.deepcopy(self.original)
        merged = merge_records(self.pairs, self.original, self.retry)
        self.assertEqual(self.original, before)
        self.assertEqual(merged[0], before[0])
        self.assertEqual(merged[1]['recovery_prior_failed_executions'], [before[1]])
        self.assertEqual(sum(r['http_requests'] for r in merged), 4)
        self.assertEqual(merged[1]['latency_s'], 6.)
        self.assertNotIn('error', merged[1])
        journal = [{'event': event, **attempt} for r in self.original+self.retry
                   for attempt in r['http_attempts'] for event in ('started', 'finished')]
        self.assertEqual(audit_journal(merged, journal), 4)

    def test_missing_or_failed_recovery_cannot_form_graph(self):
        for recovered in (self.retry[:1], [row('2', 'bad', 'quota'), self.retry[1]]):
            with self.assertRaises(AssertionError):
                merge_records(self.pairs, self.original, recovered)

    def test_repeated_successful_pair_is_rejected(self):
        with self.assertRaises(AssertionError):
            merge_records(self.pairs, self.original, [row('1', 'extra')]+self.retry)

    def test_identity_cannot_change_during_retry(self):
        changed = copy.deepcopy(self.retry)
        changed[0]['event_b'] = 'another-vehicle'
        with self.assertRaises(AssertionError):
            merge_records(self.pairs, self.original, changed)

    def test_lost_or_duplicated_http_attempt_is_rejected(self):
        completed = [row('1', 'only')]
        for journal in ([{'event': 'started', 'attempt_id': 'only'}],
                        [{'event': 'started', 'attempt_id': 'only'}]*2 + [{'event': 'finished', 'attempt_id': 'only'}]*2):
            with self.assertRaises(AssertionError):
                audit_journal(completed, journal)


if __name__ == '__main__':
    unittest.main()
