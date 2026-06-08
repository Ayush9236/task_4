import unittest
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
)

from model_interference import predict_price


class TestInference(unittest.TestCase):

    def test_prediction(self):

        result = predict_price(
            area=2500,
            bedrooms=3,
            bathrooms=2,
            age=10,
            location="City Center",
            property_type="House"
        )

        self.assertGreater(result, 0)


if __name__ == "__main__":
    unittest.main()