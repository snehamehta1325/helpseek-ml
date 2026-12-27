import unittest
from app import app,validate
from ml_engine import OPTIONS

class AppTests(unittest.TestCase):
    def setUp(self):self.client=app.test_client()
    def test_home(self):self.assertEqual(self.client.get('/').status_code,200)
    def test_analytics(self):self.assertEqual(self.client.get('/analytics').status_code,200)
    def test_about(self):self.assertEqual(self.client.get('/about').status_code,200)
    def test_guide(self):self.assertEqual(self.client.get('/guide').status_code,200)
    def test_health(self):self.assertEqual(self.client.get('/health').status_code,200)
    def test_lab(self):self.assertEqual(self.client.get('/lab').status_code,200)
    def test_what_if(self):
        values={k:v[0] for k,v in OPTIONS.items()};values['Age']='25'
        r=self.client.post('/predict',data=values)
        self.assertIn(b'What changes the score?',r.data)
    def test_insights(self):self.assertEqual(self.client.get('/insights').status_code,200)
    def test_selfcheck(self):self.assertEqual(self.client.get('/selfcheck').status_code,200)
    def test_invalid_age(self):
        values={k:v[0] for k,v in OPTIONS.items()};values['Age']='15'
        self.assertIn('Age',validate(values)[1])
    def test_valid_input(self):
        values={k:v[0] for k,v in OPTIONS.items()};values['Age']='25'
        self.assertFalse(validate(values)[1])
    def test_invalid_submission(self):self.assertEqual(self.client.post('/predict',data={'Age':'bad'}).status_code,400)

if __name__=='__main__':unittest.main()
