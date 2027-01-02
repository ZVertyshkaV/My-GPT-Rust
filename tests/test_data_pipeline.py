import unittest

from clean_pretrain import normalize_text, quality_reason, rust_delimiters_balanced
from build_sft import adapt, normalize_messages, trim_context


class CharTokenizer:
    """Deterministic stand-in for context-window unit tests."""
    @staticmethod
    def count(text: str) -> int:
        return len(text)


class DataPipelineTests(unittest.TestCase):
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
