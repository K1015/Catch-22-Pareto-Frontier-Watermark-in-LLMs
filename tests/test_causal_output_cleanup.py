from __future__ import annotations

import unittest

from common.attacks import (
    CAUSAL_OUTPUT_CLEANUP_VERSION,
    clean_causal_paraphrase_output,
)


class CausalOutputCleanupTests(unittest.TestCase):
    def test_truncates_prompt_echo_and_records_marker(self) -> None:
        text, metadata = clean_causal_paraphrase_output(
            "A concise rewrite.\n\nRewritten passage:\nRepeated scaffold",
            "fallback",
            mode=CAUSAL_OUTPUT_CLEANUP_VERSION,
        )
        self.assertEqual(text, "A concise rewrite.")
        self.assertEqual(metadata["output_cleanup_action"], "truncated_prompt_echo")
        self.assertEqual(metadata["output_cleanup_marker"], "Rewritten passage:")

    def test_prompt_echo_only_uses_selected_source_as_fallback(self) -> None:
        text, metadata = clean_causal_paraphrase_output(
            "[INST] repeated scaffold",
            "selected source sentence",
            mode=CAUSAL_OUTPUT_CLEANUP_VERSION,
        )
        self.assertEqual(text, "selected source sentence")
        self.assertEqual(metadata["output_cleanup_action"], "fallback_prompt_echo_only")


if __name__ == "__main__":
    unittest.main()
