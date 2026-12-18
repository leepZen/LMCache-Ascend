# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for request-level Ascend retrieval measurements."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

# Third Party
from _gdn_source import selected_class


class TestRetrievalStats(unittest.TestCase):
    def setUp(self):
        self.record = Mock()
        self.start = Mock(return_value=10)
        self.stats = SimpleNamespace(token_ranges=[], mooncake_reads=[])
        adapter = selected_class(
            "lmcache_ascend/integration/vllm/vllm_v1_adapter.py",
            "LMCacheAscendConnectorV1Impl",
            {"_retrieve_with_stats"},
            {
                "record_kv_retrieval": self.record,
                "start_request_kv_load": self.start,
                "RetrievalStats": lambda: self.stats,
                "capture_retrieval_stats": nullcontext,
                "nullcontext": nullcontext,
                "_RECORD_LOAD_FAILURE": True,
            },
        )
        self.adapter = adapter()
        self.adapter.lmcache_engine = Mock()
        self.retrieve = self.adapter.lmcache_engine.retrieve
        self.args = ([1, 2], Mock(), 2, {"req_id": "ssd"})

    def test_full_and_short_reads_use_the_returned_mask(self):
        for count in (2, 1, 0):
            with self.subTest(count=count):
                mask = Mock()
                mask.sum.return_value.item.return_value = count
                self.retrieve.return_value = mask
                result = self.adapter._retrieve_with_stats(*self.args)
                self.assertEqual(result, (mask, count))
                mask.sum.assert_called_once()
                self.record.assert_called_once_with("ssd", 10, [], [], failed=count < 2)
                self.record.reset_mock()

    def test_exception_keeps_read_times_without_claiming_token_hits(self):
        self.stats.token_ranges.append((0, 2, "mooncake"))
        self.stats.mooncake_reads.append((11, 15, 1, 3))
        self.retrieve.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            self.adapter._retrieve_with_stats(*self.args)
        self.record.assert_called_once_with(
            "ssd", 10, (), self.stats.mooncake_reads, failed=True
        )

    def test_untracked_request_does_not_emit_a_load(self):
        self.start.return_value = None
        self.retrieve.return_value.sum.return_value.item.return_value = 2
        self.adapter._retrieve_with_stats(*self.args)
        self.retrieve.assert_called_once()
        self.record.assert_not_called()
