import socket
import unittest
import urllib.request
from unittest.mock import patch

import learn_links


def dns_result(*addresses):
    return [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))
        for address in addresses
    ]


class PublicUrlValidationTests(unittest.TestCase):
    def test_only_https_is_allowed(self):
        with self.assertRaises(ValueError):
            learn_links.validate_public_https("http://8.8.8.8/")
        with self.assertRaises(ValueError):
            learn_links.validate_public_https("ftp://8.8.8.8/")

    def test_local_names_and_private_ip_literals_are_blocked(self):
        for url in (
            "https://localhost/",
            "https://printer.local/",
            "https://service.internal/",
            "https://127.0.0.1/",
            "https://10.2.3.4/",
            "https://[::1]/",
            "https://[fe80::1]/",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                learn_links.validate_public_https(url)

    def test_dns_answer_with_private_address_is_blocked(self):
        with patch.object(learn_links.socket, "getaddrinfo", return_value=dns_result("10.0.0.7")):
            with self.assertRaises(ValueError):
                learn_links.validate_public_https("https://example.test/")

    def test_mixed_public_and_private_dns_answers_are_blocked(self):
        with patch.object(
            learn_links.socket, "getaddrinfo",
            return_value=dns_result("8.8.8.8", "192.168.1.10"),
        ):
            with self.assertRaises(ValueError):
                learn_links.validate_public_https("https://example.test/")

    def test_public_dns_answer_is_allowed(self):
        with patch.object(learn_links.socket, "getaddrinfo", return_value=dns_result("8.8.8.8")):
            parsed = learn_links.validate_public_https("https://example.test/path")
        self.assertEqual(parsed.hostname, "example.test")

    def test_nonstandard_https_port_and_userinfo_are_blocked(self):
        with self.assertRaises(ValueError):
            learn_links.validate_public_https("https://8.8.8.8:8443/")
        with self.assertRaises(ValueError):
            learn_links.validate_public_https("https://user:pass@8.8.8.8/")

    def test_github_repo_parser_only_accepts_owner_repo(self):
        with patch.object(learn_links.socket, "getaddrinfo", return_value=dns_result("140.82.112.3")):
            self.assertEqual(
                learn_links.github_repo_path("https://github.com/rust-lang/rust"),
                ["rust-lang", "rust"],
            )
            self.assertEqual(
                learn_links.github_repo_path("https://github.com/rust-lang/rust.git"),
                ["rust-lang", "rust"],
            )
            self.assertIsNone(
                learn_links.github_repo_path("https://github.com/rust-lang/rust/tree/main")
            )

    def test_redirect_to_private_address_is_rejected(self):
        request = urllib.request.Request("https://example.com/")
        handler = learn_links.SafeRedirectHandler()
        with self.assertRaises(ValueError):
            handler.redirect_request(
                request, None, 302, "Found", {}, "https://127.0.0.1/admin"
            )


if __name__ == "__main__":
    unittest.main()
