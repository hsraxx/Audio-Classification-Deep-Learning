import requests
import sys

url = 'http://127.0.0.1:5000/result'
file_path = 'media/9031-3-1-0.wav'

print('Posting', file_path, 'to', url)
try:
    with open(file_path, 'rb') as f:
        files = {'wavfile': (file_path, f, 'audio/wav')}
        r = requests.post(url, files=files, timeout=60)
        print('Status code:', r.status_code)
        print('Response length:', len(r.text))
        print('Response snippet:\n', r.text[:1000])
except Exception as e:
    print('Request failed:', type(e), e)
    sys.exit(1)
