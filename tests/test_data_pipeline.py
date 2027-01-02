import unittest

from clean_pretrain import (MorphBPEv6, load_existing_doc_hashes, load_existing_paragraph_hashes, normalize_text,
                            quality_reason, render_row, rust_delimiters_balanced)
from build_sft import adapt, load_feedback_stream, normalize_messages, trim_context


class CharTokenizer:
    """Deterministic stand-in for context-window unit tests."""
    @staticmethod
    def count(text: str) -> int:
        return len(text)


class DataPipelineTests(unittest.TestCase):
    def test_morphbpe_encode_returns_exact_concatenated_ids(self):
        class TinyEncoder(MorphBPEv6):
            @staticmethod
            def split_words(text):
                return text.split()

            def encode_word(self, word):
                return tuple(ord(char) for char in word)

        encoder = TinyEncoder.__new__(TinyEncoder)
        self.assertEqual(encoder.encode("ab cd"), [97, 98, 99, 100])
        self.assertEqual(encoder.count("ab cd"), 4)

    def test_existing_manifest_hashes_load_for_incremental_dedup(self):
        import json
        import tempfile
        from pathlib import Path

        digest = "0123456789abcdef0123456789abcdef01234567"
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "rus_corpus.manifest.jsonl"
            manifest.write_text(json.dumps({"blake2b": digest}) + "\n", encoding="utf-8")
            self.assertEqual(load_existing_doc_hashes(Path(temp)), {bytes.fromhex(digest)})
            self.assertEqual(
                load_existing_doc_hashes(Path(temp), exclude_domains={"rus"}),
                set(),
            )

    def test_legacy_corpus_paragraph_hashes_are_loaded_streamingly(self):
        import hashlib
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / "rus_corpus.txt"
            first_text = ("Здесь достаточно длинный русский абзац для проверки точной дедупликации, " * 2).strip()
            corpus.write_text(
                first_text + "\n\n"
                "Второй достаточно длинный абзац содержит другие слова и формулировки для проверки.\n",
                encoding="utf-8",
            )
            hashes = load_existing_paragraph_hashes(Path(temp))
            first = hashlib.blake2b(first_text.encode("utf-8"), digest_size=16).digest()
            self.assertIn(first, hashes)

    def test_oasst_adapter_filters_deleted_unreviewed_and_other_languages(self):
        base = {
            "lang": "ru", "role": "assistant", "text": "Это достаточно длинный проверенный ответ.",
            "deleted": False, "review_result": True, "review_count": 2,
        }
        self.assertIn("### assistant", render_row("agent", "oasst_message", base))
        self.assertEqual(render_row("agent", "oasst_message", dict(base, deleted=True)), "")
        self.assertEqual(render_row("agent", "oasst_message", dict(base, review_result=False)), "")
        self.assertEqual(render_row("agent", "oasst_message", dict(base, lang="zh")), "")

    def test_normalize_text_preserves_rust_indentation(self):
        raw = "fn main() {\r\n    let value = 1;\r\n\r\n\r\n    println!(\"{}\", value);\r\n}\r\n"
        cleaned = normalize_text(raw, preserve_indent=True)
        self.assertIn("\n    let value = 1;", cleaned)
        self.assertIn("\n    println!", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_rust_delimiter_scanner_ignores_char_literals(self):
        source = "fn main() { let close = '}'; let open = '{'; println!(\"{}\", close); }"
        self.assertTrue(rust_delimiters_balanced(source))
        self.assertFalse(rust_delimiters_balanced("fn main() { let x = 1;"))
        escaped = r"""fn main() { let open = '\\u{7b}'; let close = '\\x7d'; }"""
        self.assertTrue(rust_delimiters_balanced(escaped))

    def test_rust_delimiter_scanner_ignores_hash_delimited_raw_strings(self):
        source = r'''fn main() {
    let json = r#"{"brace": "}"}"#;
    let bytes = br##"raw bytes with } ] {"##;
}'''
        self.assertTrue(rust_delimiters_balanced(source))
        self.assertFalse(rust_delimiters_balanced('fn main() { let broken = r###"missing terminator }'))

    def test_rust_quality_filter_accepts_small_valid_example(self):
        source = (
            "pub fn add(left: i32, right: i32) -> i32 {\n"
            "    let result = left + right;\n"
            "    result\n"
            "}\n"
            "// Adds two signed integers and returns their sum.\n"
        )
        self.assertIsNone(quality_reason(source, "rust", 20, 2000))

    def test_candy_feedback_jsonl_is_read_as_sft_messages(self):
        import json
        import tempfile
        from pathlib import Path

        payload = {
            "messages": [
                {"role": "user", "content": "Проверь ответ."},
                {"role": "assistant", "content": "Ответ подтверждён пользователем."},
            ]
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "quality_feedback_sft.jsonl"
            path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            rows = list(load_feedback_stream(path))
        self.assertEqual(adapt("agent", "messages", rows[0]), payload["messages"])

    def test_conversation_roles_are_normalized(self):
        messages = normalize_messages([
            {"from": "human", "value": "Напиши функцию."},
            {"from": "gpt", "value": "Вот реализация."},
        ])
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")

    def test_rust_adapter_keeps_code_and_explanation(self):
        messages = adapt("rust", "rust_coder", {
            "instruction": "Реализуй сумму двух чисел.",
            "code": "fn sum(a: i32, b: i32) -> i32 { a + b }",
            "explanation": "Функция возвращает сумму аргументов.",
        })
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertIn("Решение на Rust", messages[-1]["content"])
        self.assertIn("Объяснение", messages[-1]["content"])

    def test_context_trimming_keeps_final_assistant_target(self):
        original = [
            {"role": "system", "content": "Работай точно."},
            {"role": "user", "content": "Старый запрос " * 8},
            {"role": "assistant", "content": "Старый ответ " * 8},
            {"role": "user", "content": "Текущий вопрос"},
            {"role": "assistant", "content": "Итоговый ответ"},
        ]
        trimmed = trim_context(original, CharTokenizer(), 100)
        self.assertIsNotNone(trimmed)
        self.assertEqual(trimmed[-1]["content"], "Итоговый ответ")
        self.assertEqual(trimmed[-2]["content"], "Текущий вопрос")
        self.assertLessEqual(
            sum(len(m["content"]) + len(m["role"]) + 4 for m in trimmed), 100
        )

    def test_final_assistant_is_never_truncated(self):
        messages = [
            {"role": "user", "content": "Ответь."},
            {"role": "assistant", "content": "очень длинный ответ " * 100},
        ]
        self.assertIsNone(trim_context(messages, CharTokenizer(), 40))


if __name__ == "__main__":
    unittest.main()
