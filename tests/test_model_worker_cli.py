import unittest

from fastchat.serve.model_worker import build_model_worker_parser


class TestModelWorkerCLI(unittest.TestCase):
    def test_debug_flag_parses_explicit_boolean_values(self):
        parser = build_model_worker_parser()
        self.assertFalse(parser.parse_args([]).debug)
        self.assertTrue(parser.parse_args(["--debug"]).debug)
        self.assertTrue(parser.parse_args(["--debug", "true"]).debug)
        self.assertFalse(parser.parse_args(["--debug", "false"]).debug)
        self.assertFalse(parser.parse_args(["--debug", "0"]).debug)

    def test_debug_flag_rejects_invalid_value(self):
        parser = build_model_worker_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--debug", "invalid"])


if __name__ == "__main__":
    unittest.main()
