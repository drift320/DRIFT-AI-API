import os
import time
import random
import requests
from flask import Flask, request, jsonify
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

app = Flask(__name__)

# ==================== CONFIGURATION ====================
SAMBA_API_KEY = os.environ.get('SAMBA_API_KEY', 'e4502644-72e1-41bb-96df-e13aa741a6f9')
SAMBA_URL = "https://api.sambanova.ai/v1/chat/completions"

LOCAL_API_KEY = os.environ.get('LOCAL_API_KEY', 'drift')

AVAILABLE_MODELS = {
    'minimax': 'MiniMax-M2.7',
    'deepseek': 'DeepSeek-V3.1',
    'llama': 'Meta-Llama-3.3-70B-Instruct',
    'gpt-oss': 'gpt-oss-120b'
}
# =======================================================

def create_retry_session(retries=3, backoff_factor=1):
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def call_sambanova_with_retry(headers, payload, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.post(SAMBA_URL, headers=headers, json=payload, timeout=30)
            if response.status_code == 429:
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)
                continue
            return response
        except requests.exceptions.RequestException:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None

@app.route('/ask', methods=['GET'])
def ask():
    message = request.args.get('q', '')
    key = request.args.get('key', '')
    model_choice = request.args.get('type', 'llama')
    
    if key != LOCAL_API_KEY:
        return jsonify({'error': 'Invalid API key', 'success': False}), 401
    
    if not message:
        return jsonify({'error': 'Message required (use ?q=...)', 'success': False}), 400
    
    model_name = AVAILABLE_MODELS.get(model_choice, AVAILABLE_MODELS['llama'])
    
    headers = {
        'Authorization': f'Bearer {SAMBA_API_KEY}',
        'Content-Type': 'application/json'
    }
    
    payload = {
        'model': model_name,
        'messages': [
            {'role': 'system', 'content': 'You are a helpful AI assistant.'},
            {'role': 'user', 'content': message}
        ],
        'temperature': 0.7,
        'max_tokens': 500,
        'top_p': 0.95
    }
    
    try:
        response = call_sambanova_with_retry(headers, payload)
        
        if response and response.status_code == 200:
            data = response.json()
            reply = data['choices'][0]['message']['content']
            return jsonify({
                'success': True,
                'message': message,
                'reply': reply,
                'model': model_name
            })
        else:
            status = response.status_code if response else 500
            error_text = response.text if response else "No response"
            return jsonify({
                'success': False,
                'error': f'API Error: {status}',
                'details': error_text
            }), status
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/models', methods=['GET'])
def show_models():
    key = request.args.get('key', '')
    if key != LOCAL_API_KEY:
        return jsonify({'error': 'Invalid API key'}), 401
    return jsonify({
        'models': AVAILABLE_MODELS,
        'local_api_key': LOCAL_API_KEY,
        'usage_examples': {
            'llama': f'/ask?q=hello&key={LOCAL_API_KEY}&type=llama',
            'deepseek': f'/ask?q=hi&key={LOCAL_API_KEY}&type=deepseek',
            'minimax': f'/ask?q=namaste&key={LOCAL_API_KEY}&type=minimax',
            'gpt-oss': f'/ask?q=how are you&key={LOCAL_API_KEY}&type=gpt-oss'
        }
    })

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'api': 'SambaNova AI API',
        'endpoints': {
            '/ask': 'Send message (GET) – requires ?q=...&key=...&type=...',
            '/models': 'List available models – requires ?key=...'
        },
        'example': f'https://your-app.vercel.app/ask?q=hello&key={LOCAL_API_KEY}&type=llama'
    })

# Vercel serverless environment mein yeh block ignore ho jayega
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)