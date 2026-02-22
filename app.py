import os
import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from urllib.parse import quote, unquote
import uuid
import logging
from preprocess import process_single_image_logic

# Configure logging
logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

def _read_image_robust(image_path, filename):
    """
    Robustly read image from path, supporting multiple formats.
    Tries cv2 first (fast), then PIL, then ffmpeg for AVIF.
    """
    import subprocess
    import tempfile
    
    # Try cv2 first (fastest, supports most common formats)
    try:
        img = cv2.imread(image_path)
        if img is not None:
            return img
    except Exception as e:
        logging.debug(f"cv2.imread failed for {filename}: {e}")
    
    # Try PIL for formats cv2 doesn't handle well
    try:
        from PIL import Image
        img_pil = Image.open(image_path)
        
        # Ensure RGB format
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')
        
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        logging.info(f"Read {filename} using PIL")
        return img
    except Exception as e:
        logging.debug(f"PIL failed for {filename}: {e}")
    
    # Special handling for AVIF - use ffmpeg to convert
    if filename.lower().endswith('.avif'):
        try:
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                tmp_path = tmp.name
            
            # Use ffmpeg to convert AVIF to JPG
            result = subprocess.run(
                ['ffmpeg', '-i', image_path, '-q:v', '1', tmp_path],
                capture_output=True,
                timeout=30
            )
            
            if result.returncode == 0:
                img = cv2.imread(tmp_path)
                os.unlink(tmp_path)
                if img is not None:
                    logging.info(f"Read {filename} using ffmpeg conversion")
                    return img
            
            os.unlink(tmp_path) if os.path.exists(tmp_path) else None
        except Exception as e:
            logging.debug(f"ffmpeg conversion failed for {filename}: {e}")
    
    # Last resort: try imageio if available
    try:
        import imageio
        img_io = imageio.imread(image_path)
        
        # Convert to BGR if needed
        if len(img_io.shape) == 2:
            img = cv2.cvtColor(img_io, cv2.COLOR_GRAY2BGR)
        elif img_io.shape[2] == 4:
            img = cv2.cvtColor(img_io, cv2.COLOR_RGBA2BGR)
        elif img_io.shape[2] == 3:
            img = cv2.cvtColor(img_io, cv2.COLOR_RGB2BGR)
        else:
            img = img_io
        
        logging.info(f"Read {filename} using imageio")
        return img
    except ImportError:
        logging.debug("imageio not installed")
    except Exception as e:
        logging.debug(f"imageio failed for {filename}: {e}")
    
    return None

# Configuration
UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'
INPUT_DATASET_FOLDER = 'input_images'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'avif', 'jfif'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['INPUT_DATASET_FOLDER'] = os.path.join(app.root_path, INPUT_DATASET_FOLDER)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/dataset-images', methods=['GET'])
def dataset_images():
    dataset_dir = app.config['INPUT_DATASET_FOLDER']
    if not os.path.exists(dataset_dir):
        return jsonify({'images': []})

    images = []
    for name in os.listdir(dataset_dir):
        file_path = os.path.join(dataset_dir, name)
        if os.path.isfile(file_path) and allowed_file(name):
            images.append(name)

    images.sort(key=lambda value: value.lower())
    return jsonify({'images': images})

@app.route('/input-image/<path:filename>')
def input_image(filename):
    # URL decode the filename
    # Flask's 'path' converter already handles URL decoding
    if not allowed_file(filename):
        return jsonify({'error': 'Invalid file type'}), 400
    try:
        return send_from_directory(app.config['INPUT_DATASET_FOLDER'], filename)
    except Exception as e:
        logging.error(f"Error serving image {filename}: {str(e)}")
        return jsonify({'error': f'Image not found: {str(e)}'}), 404

@app.route('/process', methods=['POST'])
def process_image():
    # Check for processing mode
    fast_mode = request.form.get('fast_mode', '').lower() in ['true', 'on', '1', 'yes']
    quick_mode = request.form.get('quick_mode', '').lower() in ['true', 'on', '1', 'yes']
    ultra_mode = request.form.get('ultra_mode', '').lower() in ['true', 'on', '1', 'yes']
    
    if 'image' in request.files:
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        img = _read_image_robust(input_path, filename)
        if img is None:
            return jsonify({'error': 'Failed to read image'}), 500

        processed_img = process_single_image_logic(
            img,
            max_size=1024,
            fast_mode=fast_mode,
            quick_mode=quick_mode,
            ultra_mode=ultra_mode,
        )

        output_filename = 'processed_' + os.path.splitext(filename)[0] + '.jpg'
        output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)
        cv2.imwrite(output_path, processed_img)

        return jsonify({
            'original': '/' + input_path,
            'processed': '/' + output_path
        })

    dataset_image = request.form.get('dataset_image', '').strip()
    if dataset_image:
        # Flask handles form data decoding automatically
        if not allowed_file(dataset_image):
            logging.error(f"Invalid file type: {dataset_image}")
            return jsonify({'error': 'Invalid file type'}), 400

        source_path = os.path.join(app.config['INPUT_DATASET_FOLDER'], dataset_image)
        
        if not os.path.isfile(source_path):
            logging.error(f"File not found: {source_path}")
            return jsonify({'error': 'Selected dataset image not found'}), 404

        # Try to read with cv2 - handle potential encoding issues
        img = _read_image_robust(source_path, dataset_image)
        if img is None:
            logging.error(f"Could not load image: {source_path}")
            return jsonify({'error': 'Could not load image'}), 500

        processed_img = process_single_image_logic(
            img,
            max_size=1024,
            fast_mode=fast_mode,
            quick_mode=quick_mode,
            ultra_mode=ultra_mode,
        )
        output_filename = f"processed_dataset_{uuid.uuid4().hex}.jpg"
        output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)
        cv2.imwrite(output_path, processed_img)

        return jsonify({
            'original': f"/input-image/{quote(dataset_image, safe='')}",
            'processed': '/' + output_path
        })

    return jsonify({'error': 'No image uploaded or selected'}), 400

if __name__ == '__main__':
    # Ensure directories exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)
    app.run(debug=True, port=5050)
