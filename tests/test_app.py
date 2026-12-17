import unittest

from deploy import app


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_and_styles(self):
        self.assertIn(b"Ask Zain", self.client.get("/").data)
        response = self.client.get("/static/main.css")
        self.assertEqual(response.status_code, 200)
        response.close()

    def test_model_via_form_and_api(self):
        home = self.client.post("/", data={"user": "Is there a library?"})
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Detected intent: library", home.data)
        for phrase, tag in [("Hello", "greeting"), ("Is there a library?", "library"),
                            ("Do you have sports facilities?", "sports")]:
            with self.subTest(phrase=phrase):
                response = self.client.post("/predict", json={"message": phrase})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["intent"], tag)
                self.assertTrue(response.json["reply"])

    def test_invalid_messages(self):
        for payload in [{"message": 4}, {"message": " "}, {}, [], {"message": "a" * 301}]:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/predict", json=payload).status_code, 400)
        self.assertEqual(self.client.post("/", data={}).status_code, 400)
        fallback = self.client.post("/predict", data={"message": "??"})
        self.assertIsNone(fallback.json["intent"])

    def test_request_size_limit(self):
        self.assertEqual(self.client.post("/predict", json={"message": "a" * 17000}).status_code, 413)
