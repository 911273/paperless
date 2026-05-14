import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'paperless.settings')
django.setup()

from django.test import Client
from django.contrib.auth import get_user_model

User = get_user_model()
user = User.objects.filter(is_superuser=True).first()
if not user:
    user = User.objects.create_superuser('testadmin', 'test@example.com', 'admin')

client = Client()
client.force_login(user)

with open('test_doc.pdf', 'wb') as f:
    f.write(b'%PDF-1.4\n1 0 obj\n<<\n/Title (Test)\n>>\nendobj\n%%EOF')

with open('test_doc.pdf', 'rb') as f:
    response = client.post('/api/documents/post_document/', {'document': f})

print("Status:", response.status_code)
try:
    print("JSON:", response.json())
except:
    print("Content:", response.content.decode('utf-8'))
