import os
import tempfile
import shutil
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import story_generator

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = tempfile.mkdtemp()
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load models on startup
print("Loading models...")
story_generator.load_models()
print("Models loaded.")

@app.route('/generate', methods=['POST'])
def generate_story():
    if 'images' not in request.files:
        return jsonify({'error': 'No images part'}), 400
    
    files = request.files.getlist('images')
    if not files or files[0].filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Create a temporary directory for this request
    req_temp_dir = tempfile.mkdtemp(dir=app.config['UPLOAD_FOLDER'])
    
    try:
        image_paths = []
        for file in files:
            if file:
                filename = secure_filename(file.filename)
                filepath = os.path.join(req_temp_dir, filename)
                file.save(filepath)
                image_paths.append(filepath)
        
        # Get parameters from form data
        genre = request.form.get('genre', 'fairy_tale')
        tone = request.form.get('tone', 'warm')
        desired_words = int(request.form.get('desired_words', 800))
        
        # Generate story
        result = story_generator.generate_story_for_images(
            image_paths,
            genre=genre,
            tone=tone,
            desired_words=desired_words
        )
        
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    finally:
        # Cleanup temporary directory
        shutil.rmtree(req_temp_dir)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
