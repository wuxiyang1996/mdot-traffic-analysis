import unittest

from .export import CLASS_MAP, aggregate
from .type_taxonomy import EXTENDED_OPTIONS, reference_label
from .region_type_review import region_box
from .protocol import final_choices


class TypeTaxonomyTests(unittest.TestCase):
    def test_extended_reference_does_not_retroactively_expand_original_benchmark(self):
        self.assertIsNone(reference_label('bus'))
        self.assertEqual(reference_label('bus', EXTENDED_OPTIONS), 'bus')
        self.assertEqual(reference_label('motorcycle', EXTENDED_OPTIONS), 'motorcycle')
        self.assertEqual(reference_label('uncertain'), 'unknown')

    def test_special_classes_and_unknown_keep_separate_counted_units(self):
        rows = [{'lane': 'L3', 'vehicle_class': CLASS_MAP[label]}
                for label in ('bus', 'motorcycle', 'unknown')]
        result = aggregate(rows, 60, ['L3'])
        self.assertEqual(result['vehicles'], 3)
        self.assertEqual(result['classes'], {'bus': 1, 'motorcycle': 1, 'uncertain': 1})
        self.assertEqual(result['all_lanes_flow_veh_h'], 180)

    def test_invalid_schema_cannot_silently_change_reference_coverage(self):
        with self.assertRaises(ValueError): reference_label('car', ['car', 'other'])

    def test_fixed_region_stays_inside_source_and_contains_target(self):
        for x, y in [(0, 0), (639, 479), (336, 300)]:
            left, top, right, bottom = region_box((x, y))
            self.assertTrue(0 <= left <= x < right <= 640)
            self.assertTrue(0 <= top <= y < bottom <= 480)
        with self.assertRaises(ValueError): region_box((640, 300))

    def test_agent_choices_honor_explicit_extended_schema_and_keep_legacy_default(self):
        old={r['code'] for r in final_choices(None,'vehicle_class')}
        new={r['code'] for r in final_choices(None,'vehicle_class',EXTENDED_OPTIONS)}
        self.assertEqual(old,{'passenger_car','truck','unknown'})
        self.assertEqual(new,old|{'bus','motorcycle'})


if __name__ == '__main__': unittest.main()
